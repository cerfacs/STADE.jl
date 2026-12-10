include(joinpath(@__DIR__, "sabotage_run.jl"))
#=
    validate_freeze_names(; sabotage=true)

Checks of stade_freeze_names and stade_freeze_names_file.

  1. A tangent kernel is refused by the reserved guard and by the shadow guard when it goes back into STADE. After the freeze both guards accept it.
  2. The renamed kernel computes what the original computes, argument by argument.
  3. Only clashing names are renamed. A kernel without a clash comes back as it was. A second freeze changes nothing.
  4. A renamed name that is already used gets one more `_`. A bad tag is refused.
  5. The file form keeps the order and the names of the functions.
  6. SABOTAGE: a freeze that leaves the `__` names, one that leaves the shadow names, and one that skips the tag check each make a check fail.
=#
STADE_SRC = get(ENV, "STADE_SRC", joinpath(@__DIR__, "..", "src", "STADE.jl"))
include(STADE_SRC)
using Random

fz_src = """
# fz_net
# small network with a repeated subexpression
function fz_net(x, w, b, u, n)
    for i1 = 1:n
        s = w[1] * x[i1] + b[1]
        h = tanh(s)
        u[i1] = h * h + tanh(w[2] * h + b[2]) * tanh(w[2] * h + b[2])
    end
    return nothing
end
"""

function fz_primal()
    path = tempname() * ".jl"
    write(path, fz_src)
    try
        return STADE.io_read_corpus_entry(path)
    finally
        rm(path; force = true)
    end
end

fz_symbols(e) = STADE.inl_symbols!(Set{Symbol}(), e)

# runs a function Expr as plain Julia on seeded data. Every argument is filled by position, so a renamed argument gets the data of the old one.
function fz_run(e::Expr; seed = 3)
    name, args = STADE.parse_signature(e.args[1])
    kinds = STADE.shape_infer((name = name, args = args), STADE.parse_statements(STADE.parse_strip_lines(e.args[2])))
    Random.seed!(seed)
    vals = Any[kinds[a] == :scalar_int ? 4 : (kinds[a] == :scalar_float ? rand() : rand(8)) for a in args]
    m = Module()
    Core.eval(m, e)
    Base.invokelatest(getfield(m, name), vals...)
    return [v for v in vals if v isa Vector]
end

function validate_freeze_names(; sabotage::Bool = true)
    bad = 0
    check(c, label) = (c || (bad += 1); println(c ? "ok   " : "FAIL ", label))
    guard(f) = try f(); true catch; false end

    primal = fz_primal()
    t1 = STADE.stade_tangent(primal)
    syms = fz_symbols(t1)
    check(any(s -> startswith(string(s), "__cse_"), syms), "the tangent holds `__cse_` temporaries")
    check(!guard(() -> STADE.stade_tangent(t1)), "before the freeze the tangent is refused when it goes back in")
    check(!guard(() -> STADE.parse_check_reserved_names(t1)), "before the freeze the reserved guard refuses it")

    # 1 and 2: the frozen kernel is accepted and means the same
    fr = try STADE.stade_freeze_names(t1, "p1") catch ex; (expr = nothing, renames = Dict(), err = sprint(showerror, ex)) end
    check(fr.expr !== nothing, "the freeze runs on a tangent kernel")
    if fr.expr !== nothing
        t1f = fr.expr
        check(guard(() -> STADE.parse_check_reserved_names(t1f)), "the frozen kernel has no reserved name")
        check(guard(() -> STADE.parse_check_shadow_names(:fz_net_d, STADE.parse_kernel(t1f).sig.kinds)), "the frozen kernel has no shadow clash")
        check(guard(() -> STADE.stade_tangent(t1f)), "the frozen kernel goes back into stade_tangent")
        check(guard(() -> STADE.stade_adjoint(t1f)), "the frozen kernel goes into stade_adjoint")
        check(guard(() -> STADE.stade_hvp(t1f)), "the frozen kernel goes into stade_hvp")
        a = fz_run(t1); b = fz_run(t1f)
        check(length(a) == length(b) && all(a[i] == b[i] for i in eachindex(a)), "the frozen kernel computes what the original computes")
        # 3: only clashing names are renamed
        old_names = Set(keys(fr.renames))
        check(!isempty(old_names) && all(k -> startswith(string(k), "__") || haskey(fr.renames, k), old_names), "the map holds old names")
        check(all(v -> endswith(string(v), "_p1"), values(fr.renames)), "every new name ends with the tag")
        check(all(k -> !(k in fz_symbols(t1f)), old_names), "no old name is left in the frozen kernel")
        untouched = setdiff(syms, old_names)
        check(issubset(untouched, fz_symbols(t1f)), "a name that does not clash is not changed")
        check(:x in untouched && :w in untouched, "the arguments `x` and `w` are not renamed")
        check(STADE.parse_signature(t1f.args[1])[1] == STADE.parse_signature(t1.args[1])[1], "the function name is not renamed")
        again = STADE.stade_freeze_names(t1f, "p2")
        check(again.expr == t1f && isempty(again.renames), "a second freeze changes nothing")
    end
    plain = STADE.stade_freeze_names(primal, "p1")
    check(plain.expr === primal && isempty(plain.renames), "a kernel without a clash comes back as it was")

    # 4: a taken name and a bad tag
    pre = Meta.parse("""
        function fz_taken(x, y, n)
            cse_0_p1 = 1.0
            __cse_0 = x[1] * 2.0
            y[1] = __cse_0 + cse_0_p1
            return nothing
        end""")
    pr = STADE.stade_freeze_names(pre, "p1")
    check(pr.renames[:__cse_0] == :cse_0_p1_, "a new name that is already used gets one more `_`")
    for t in ("", "p", "1p1", "p1b", "p1d", "p 1", "p_1")
        check(!guard(() -> STADE.stade_freeze_names(primal, t)), "the tag `$t` is refused")
    end
    check(guard(() -> STADE.stade_freeze_names(primal, "a9")) && guard(() -> STADE.stade_freeze_names(primal, "tag12")), "tags that end in a digit are accepted")
    # a shadow chain: x, xd and xbd in one kernel
    chain = Meta.parse("""
        function fz_chain(x, xd, xbd, y, n)
            for i1 = 1:n
                y[i1] = x[i1] * xd[i1] + xbd[i1]
            end
            return nothing
        end""")
    cr = STADE.stade_freeze_names(chain, "q1")
    check(Set(keys(cr.renames)) == Set([:xd, :xbd]), "a shadow chain: the two shadows are renamed, the primal is not")
    check(guard(() -> STADE.stade_tangent(cr.expr)), "the renamed chain is accepted by stade_tangent")

    # 5: the file form
    dir = mktempdir()
    inp = joinpath(dir, "fz_net.jl"); write(inp, fz_src)
    tfile = joinpath(dir, "fz_net_t.jl")
    STADE.stade_tangent_file(inp, tfile)
    out = joinpath(dir, "fz_net_f.jl")
    STADE.stade_freeze_names_file(tfile, out, "p1")
    before = [STADE.parse_signature(e.args[1])[1] for e in STADE.io_read_function_exprs(tfile)]
    after = [STADE.parse_signature(e.args[1])[1] for e in STADE.io_read_function_exprs(out)]
    check(before == after && length(before) == 2, "the file form keeps the number, the order and the names of the functions: $(after)")
    check(all(e -> guard(() -> STADE.parse_check_reserved_names(e)), STADE.io_read_function_exprs(out)), "no function of the frozen file has a reserved name")

    # 6: sabotage
    if sabotage
        src = read(STADE_SRC, String)
        sabs = (("the `__` names are not renamed", "clash = Set{Symbol}(v for v in used if startswith(string(v), \"__\"))", "clash = Set{Symbol}()"),
                ("the shadow names are not renamed", "w in floats && push!(clash, w)", "false && push!(clash, w)"),
                ("the tag is not checked", "occursin(r\"^[A-Za-z][A-Za-z0-9]*[0-9]\$\", tag) ||", "true ||"))
        for (label, from, to) in sabs
            count(from, src) == 1 || (check(false, "sabotage \"$label\": the anchor is found once"); continue)
            copy_path = joinpath(dir, "STADE_sab.jl"); write(copy_path, replace(src, from => to))
            script = """
                ENV["STADE_SRC"] = $(repr(copy_path))
                include($(repr(joinpath(@__DIR__, "validate_freeze_names.jl"))))
                println("RESULT ", try validate_freeze_names(sabotage = false) catch; 1 end)
            """
            o = sab_read(script)
            m = match(r"RESULT (\d+)", o)
            check(m !== nothing && parse(Int, m.captures[1]) > 0, "sabotage \"$label\": a check fails")
        end
    end
    println("\n", bad == 0 ? "all freeze-name checks passed" : "*** $bad freeze-name check(s) failed ***")
    return bad
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(validate_freeze_names() == 0 ? 0 : 1)
end
