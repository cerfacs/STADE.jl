include(joinpath(@__DIR__, "sabotage_run.jl"))
#=
    validate_nested_names(; sabotage=true)

Nested differentiation: the output of stade_tangent goes back into STADE. This is the shape that exposed the temporary-name clash: the tangent of a tangent
gave u_xx equal to zero, with no message, because both passes named their temporaries `__cse_0`, `__cse_1`, ... .

  1. The tangent of a small network holds `__cse_` temporaries and shadow names. Fed back as it is, it is refused, with a message that names the fix.
  2. After stade_freeze_names, the second tangent gives u_x and u_xx that agree with finite differences of the network.
  3. The frozen first tangent and the frozen second tangent pass the four oracles (tangent, adjoint, HVP, exact dot-product identity) with both flag
     settings, for integer draws of 3 to 5 and for zero-trip draws of 0 to 3.
  4. SABOTAGE: a freeze that leaves the `__` names, together with a guard that does not look, brings back the zero u_xx. The check of u_xx fails.
=#
STADE_SRC = get(ENV, "STADE_SRC", joinpath(@__DIR__, "..", "src", "STADE.jl"))
include(STADE_SRC)
using Random

nd_src = """
# nn
# two-layer network with a repeated subexpression
function nn(x, w, b, u, n)
    for i1 = 1:n
        h = tanh(w[1] * x[i1] + b[1])
        g = tanh(w[2] * h + b[2])
        u[i1] = w[3] * g + b[3] + h * g + tanh(w[2] * h + b[2]) * h
    end
    return nothing
end
"""

function nd_primal()
    path = tempname() * ".jl"
    write(path, nd_src)
    try
        return STADE.io_read_corpus_entry(path)
    finally
        rm(path; force = true)
    end
end

# runs a function Expr as plain Julia. `vals` gives arrays by name, every other array is zero. Returns the Dict of all arguments after the call.
function nd_run(e::Expr, vals::Dict{Symbol,Vector{Float64}}, nc::Int)
    name, args = STADE.parse_signature(e.args[1])
    kinds = STADE.shape_infer((name = name, args = args), STADE.parse_statements(STADE.parse_strip_lines(e.args[2])))
    data = Dict{Symbol,Any}()
    for a in args
        data[a] = kinds[a] == :scalar_int ? nc : (haskey(vals, a) ? copy(vals[a]) : zeros(8))
    end
    m = Module()
    Core.eval(m, e)
    Base.invokelatest(getfield(m, name), [data[a] for a in args]...)
    return data
end

function validate_nested_names(; sabotage::Bool = true, strict_refusal::Bool = true)
    bad = 0
    check(c, label) = (c || (bad += 1); println(c ? "ok   " : "FAIL ", label))

    primal = nd_primal()
    t1 = STADE.stade_tangent(primal)
    msg = try STADE.stade_tangent(t1); "" catch ex; sprint(showerror, ex) end
    strict_refusal && check(occursin("stade_freeze_names", msg), "the tangent kernel is refused when it goes back in, and the message names the fix")
    check(any(s -> startswith(string(s), "__cse_"), STADE.inl_symbols!(Set{Symbol}(), t1)), "the first tangent holds `__cse_` temporaries (the clash can occur)")

    fr1 = STADE.stade_freeze_names(t1, "p1")
    t1f = fr1.expr
    t2 = STADE.stade_tangent(t1f)
    # the second tangent numbers its own temporaries from zero again: the clash that the freeze removes
    t2_syms = STADE.inl_symbols!(Set{Symbol}(), t2)
    check(any(s -> startswith(string(s), "__cse_"), t2_syms), "the second tangent holds `__cse_` temporaries of its own")

    # 2. u_x and u_xx against finite differences of the primal
    Random.seed!(11)
    nc = 5
    x = vcat(2 .* rand(nc) .- 1, zeros(3)); w = STADE.val_randn(8); b = STADE.val_randn(8) .* 0.3
    prim(xv) = nd_run(primal, Dict(:x => xv, :w => w, :b => b), nc)[:u][1:nc]
    h = 1e-4
    xp = copy(x); xp[1:nc] .+= h; xm = copy(x); xm[1:nc] .-= h
    u0 = prim(x); up = prim(xp); um = prim(xm)
    ux_fd = (up .- um) ./ (2h)
    uxx_fd = (up .- 2 .* u0 .+ um) ./ h^2
    ones8 = ones(8)
    xd1 = fr1.renames[:xd]; ud1 = fr1.renames[:ud]
    r1 = nd_run(t1f, Dict(:x => x, :w => w, :b => b, xd1 => ones8), nc)
    err1 = maximum(abs.(r1[ud1][1:nc] .- ux_fd)) / maximum(abs.(ux_fd))
    check(err1 < 1e-6, "u_x from the first tangent agrees with finite differences ($(err1))")
    ud1d = Symbol(string(ud1), "d")
    r2 = nd_run(t2, Dict(:x => x, :w => w, :b => b, xd1 => ones8, :xd => ones8), nc)
    err2 = maximum(abs.(r2[ud1d][1:nc] .- uxx_fd)) / maximum(abs.(uxx_fd))
    check(err2 < 1e-5, "u_xx from the second tangent agrees with finite differences ($(err2))")
    check(maximum(abs.(r2[ud1d][1:nc])) > 1e-3, "u_xx is not zero")

    # 3. the oracles, on both frozen kernels
    if sabotage
        dir = mktempdir()
        fr2 = STADE.stade_freeze_names(t2, "p2")
        for (name, e) in (("nn_dx", t1f), ("nn_dxx", fr2.expr))
            e.args[1].args[1] = Symbol(name)
            path = joinpath(dir, name * ".jl"); write(path, STADE.io_expr_to_source(e) * "\n")
            for (lo, hi) in ((3, 5), (0, 3)), (kpp, fil) in ((true, false), (false, true))
                for fy in readdir(dir); endswith(fy, ".yaml") && rm(joinpath(dir, fy)); end
                Random.seed!(STADE.val_stable_seed(name))
                for (mode, f) in (("tangent", STADE.stade_validate_tangent_file), ("adjoint", STADE.stade_validate_adjoint_file),
                                  ("hvp", STADE.stade_validate_hvp_file), ("dotprod", STADE.stade_validate_dotprod_file))
                    r = try f(path; trials = 4, keep_push_pop = kpp, fuse_ii_loops = fil, int_lo = lo, int_hi = hi) catch ex; (ok = false, err = sprint(showerror, ex)) end
                    check(r.ok === true, "$name $mode, keep_push_pop=$kpp fuse_ii_loops=$fil, integers $lo to $hi")
                end
            end
        end
    end

    # 4. sabotage: the old silent failure must be caught by the check of u_xx
    if sabotage
        src = read(STADE_SRC, String)
        a = "clash = Set{Symbol}(v for v in used if startswith(string(v), \"__\"))"
        c = "    bad = sort!(collect(parse_reserved_names!(Set{Symbol}(), expr)); by = string)"
        if count(a, src) == 1 && count(c, src) == 1
            copy_path = joinpath(mktempdir(), "STADE_sab.jl")
            write(copy_path, replace(replace(src, a => "clash = Set{Symbol}()"), c => "    bad = Symbol[]"))
            script = """
                ENV["STADE_SRC"] = $(repr(copy_path))
                include($(repr(joinpath(@__DIR__, "validate_nested_names.jl"))))
                println("RESULT ", try validate_nested_names(sabotage = false, strict_refusal = false) catch; 1 end)
            """
            o = sab_read(script)
            m = match(r"RESULT (\d+)", o)
            check(m !== nothing && parse(Int, m.captures[1]) > 0, "sabotage \"the freeze leaves the `__` names and the guard does not look\": a check fails")
        else
            check(false, "sabotage anchors are found once")
        end
    end
    println("\n", bad == 0 ? "all nested-name checks passed" : "*** $bad nested-name check(s) failed ***")
    return bad
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(validate_nested_names() == 0 ? 0 : 1)
end
