include(joinpath(@__DIR__, "sabotage_run.jl"))
#=
    validate_reserved_names(; sabotage=true)

Checks of the name guards: the reserved-prefix guard, and the inliner's rename of callee locals.

  1. A source variable that starts with `__` is refused, with a message that names the variable, by stade_tangent, stade_adjoint and stade_hvp, and by
     the validators (which call the generators below the public functions). Before the guard these kernels gave a wrong derivative or an undefined variable.
  2. Names that look alike but are not reserved are accepted: one underscore, `__` inside a name, the inliner's `__inl_<callee>_<site>_<i>`.
  3. No kernel of the three corpora is refused (stored generated files are skipped, as validate_shadow_names.jl skips them).
  4. INLINER: a caller variable named like the rename of a callee local no longer overwrites it. The inlined kernel computes what the source computes.
  5. NESTED INLINING: a kernel that holds an inliner temporary (an expression or a literal as argument of a call) and is itself inlined. The temporary gets the
     rename suffix of the outer call, `__inl_inner_1_3_middle_c1`, and the guard accepts it, with one, two and three levels, with two call sites of the outer
     kernel, and with the underscore that a taken name adds. The file entry points generate code, the inlined kernel computes what the source computes, and
     the adjoint agrees with finite differences. Names that only look like it stay refused.
  6. SABOTAGE: without the guard the kernels are accepted, and without the `taken` set the inlined kernel computes another result. A check fails in both.
     A guard that knows only the form without suffix fails the nested checks. A guard that accepts every `__inl_` name fails the refusals.
=#
include(joinpath(@__DIR__, "..", "src", "STADE.jl"))

function rn_kernel(src::String)
    path = tempname() * ".jl"
    write(path, src)
    try
        return STADE.io_read_corpus_entry(path)
    finally
        rm(path; force = true)
    end
end

rn_hdr(name) = "# $name\n# case\n"
rn_float(name, var) = rn_hdr(name) * "function $name(x, y, n)\n    for i1 = 1:n\n        $var = x[i1] * 2.0\n        y[i1] = sin(x[i1] * x[i1]) + cos(x[i1] * x[i1]) + $var * x[i1]\n    end\n    return nothing\nend\n"
rn_int(name, var) = rn_hdr(name) * "function $name(x, y, n)\n    $var = n - 1\n    for i1 = 1:$var\n        y[i1] = x[i1 + 1] * x[i1 + 1]\n    end\n    return nothing\nend\n"

# the source of a caller that holds `t_h_c1` and a callee that renames its local `t` to the same name
rn_inl_src(name) = rn_hdr(name) * """
function h(x, y, n)
    for i1 = 1:n
        t = x[i1] * 3.0
        y[i1] = y[i1] + t * t
    end
    return nothing
end

function $name(x, y, n)
    t_h_c1 = 2.0
    h(x, y, n)
    t_h_c2 = 5.0
    h(x, y, n)
    y[1] = y[1] + t_h_c1 * x[1] + t_h_c2 * x[2]
    return nothing
end
"""

# runs `entry` of a set of function Exprs as plain Julia, on fixed data
function rn_run(exprs, entry::Symbol)
    m = Module()
    for e in exprs
        Core.eval(m, e)
    end
    x = [1.0, 2.0, 3.0, 4.0]; y = zeros(4)
    Base.invokelatest(getfield(m, entry), x, y, 4)
    return y
end

function validate_reserved_names(; sabotage::Bool = true)
    bad = 0
    check(c, label) = (c || (bad += 1); println(c ? "ok   " : "FAIL ", label))

    # 1. reserved names are refused everywhere
    float_names = ["__cse_0", "__cse_1", "__hcse_0", "__oldb_0", "__bnd_1", "__tid", "__jacc_i", "__anything"]
    int_names = ["__icse_0", "__ihcse_0"]
    cases = vcat([(string("rf", i), rn_float(string("rf", i), v), v) for (i, v) in enumerate(float_names)],
                 [(string("ri", i), rn_int(string("ri", i), v), v) for (i, v) in enumerate(int_names)])
    for (name, src, var) in cases
        e = rn_kernel(src)
        for (mode, f) in (("tangent", STADE.stade_tangent), ("adjoint", STADE.stade_adjoint), ("hvp", STADE.stade_hvp))
            msg = try f(e); "" catch ex; sprint(showerror, ex) end
            check(occursin("`$(var)`", msg) && occursin("reserves", msg), "$mode refuses `$var`")
        end
    end
    # the validators go below the public functions: the same refusal
    dir = mktempdir()
    for (name, src, var) in cases[[1, 3, 9]]
        path = joinpath(dir, name * ".jl"); write(path, src)
        for (mode, f) in (("tangent", STADE.stade_validate_tangent_file), ("adjoint", STADE.stade_validate_adjoint_file), ("hvp", STADE.stade_validate_hvp_file), ("dotprod", STADE.stade_validate_dotprod_file))
            msg = try f(path; trials = 2); "" catch ex; sprint(showerror, ex) end
            check(occursin("`$(var)`", msg), "validate $mode refuses `$var`")
        end
    end
    msg = try STADE.stade_tangent(rn_kernel(rn_float("two", "__cse_0")) |> e -> (e.args[2] = Expr(:block, e.args[2].args..., :(__oldb_3 = 1.0)); e)); "" catch ex; sprint(showerror, ex) end
    check(occursin("`__cse_0`", msg) && occursin("`__oldb_3`", msg) && occursin("them", msg), "the message names every reserved variable")
    check(occursin("stade_freeze_names", msg), "the message names the fix")

    # 2. names that are not reserved
    for ok in ("_cse_0", "a__b", "x__", "cse_0", "__inl_h_1_1", "__inl_my_callee_12_3")
        check(!STADE.parse_is_reserved_name(Symbol(ok)), "`$ok` is not reserved")
    end
    for ok in ("__inl_inner_1_3_middle_c1", "__inl_inner_1_3_middle_c1_", "__inl_inner_1_3_middle_c1__", "__inl_inner_1_3_mid2_c1_middle_c2", "__inl_my_callee_12_3_top_c10")
        check(!STADE.parse_is_reserved_name(Symbol(ok)), "`$ok` (a renamed temporary of the inliner) is not reserved")
    end
    for no in ("__inl_h_1_1_x", "__inl_h_1_1_c1", "__inl_h_1_1_x_c", "__inl_h_1_1_x_cc1", "__cse_0_h_c1", "__x_h_c1", "__inl_h_1_1__c1", "__inl_h_1_1_x_c1x")
        check(STADE.parse_is_reserved_name(Symbol(no)), "`$no` is reserved")
    end
    for no in ("__inl_h", "__inl_h_1", "__inl_h_a_1", "__cse_0", "__x")
        check(STADE.parse_is_reserved_name(Symbol(no)), "`$no` is reserved")
    end
    # an ordinary kernel passes
    check(STADE.parse_check_reserved_names(rn_kernel(rn_float("plain", "t1"))) === nothing, "an ordinary kernel is accepted")

    # 3. the corpora
    for d in ("val-corpus", "battle-corpus", "int-state-corpus")
        cdir = joinpath(@__DIR__, d); refused = String[]
        for f in sort(readdir(cdir)); endswith(f, ".jl") || continue
            any(sfx -> endswith(f, sfx * ".jl") && isfile(joinpath(cdir, f[1:end-length(sfx)-3] * ".jl")), ("_hv", "_b", "_d")) && continue
            try STADE.parse_check_reserved_names(STADE.io_read_corpus_entry(joinpath(cdir, f)))
            catch ex; occursin("reserves", sprint(showerror, ex)) && push!(refused, f); end
        end
        check(isempty(refused), "$d: no kernel is refused by the guard" * (isempty(refused) ? "" : ": " * join(refused, ",")))
    end

    # 4. the inliner keeps the meaning of the source
    path = joinpath(dir, "inl_case.jl"); write(path, rn_inl_src("inl_case"))
    kernels = STADE.io_read_kernel_corpus(path)
    inl = STADE.inl_inline_calls(kernels)
    want = rn_run(collect(values(kernels)), :inl_case)
    got = rn_run([inl[:inl_case]], :inl_case)
    check(want == got, "the inlined kernel computes what the source computes ($(want) against $(got))")
    syms = STADE.inl_symbols!(Set{Symbol}(), inl[:inl_case])
    check(count(s -> startswith(string(s), "t_h_c"), syms) >= 4, "the two renamed locals and the two caller variables are four different names")
    # a kernel without a clash is inlined as before
    plain = replace(rn_inl_src("inl_plain"), "t_h_c1" => "u1", "t_h_c2" => "u2")
    ppath = joinpath(dir, "inl_plain.jl"); write(ppath, plain)
    pinl = STADE.inl_inline_calls(STADE.io_read_kernel_corpus(ppath))
    check(occursin("t_h_c1", STADE.io_expr_to_source(pinl[:inl_plain])) && !occursin("t_h_c1_", STADE.io_expr_to_source(pinl[:inl_plain])), "a name that is not taken is not changed")

    # 5. nested inlining: the temporary of an inlined kernel is renamed by the outer inlining
    rn_nest_inner = "function inner(x, y, s)\n    for i = 1:3\n        y[i] = s * x[i]\n    end\n    return nothing\nend\n"
    rn_nest_cases = [
        ("expression argument", rn_nest_inner * "function middle(x, y, c)\n    inner(x, y, 2.0 * c)\n    return nothing\nend\nfunction root(x, y, c)\n    middle(x, y, c)\n    return nothing\nend\n"),
        ("literal argument", rn_nest_inner * "function middle(x, y, c)\n    inner(x, y, 2.0)\n    return nothing\nend\nfunction root(x, y, c)\n    middle(x, y, c)\n    return nothing\nend\n"),
        ("three levels", rn_nest_inner * "function mid2(x, y, c)\n    inner(x, y, 3.0 * c)\n    return nothing\nend\nfunction middle(x, y, c)\n    mid2(x, y, c + 1.0)\n    return nothing\nend\nfunction root(x, y, c)\n    middle(x, y, c)\n    return nothing\nend\n"),
        ("two call sites of the outer kernel", rn_nest_inner * "function middle(x, y, c)\n    inner(x, y, 2.0 * c)\n    return nothing\nend\nfunction root(x, y, c)\n    middle(x, y, c)\n    middle(x, y, c + 1.0)\n    return nothing\nend\n"),
        ("the outer kernel also calls the inner one directly", rn_nest_inner * "function middle(x, y, c)\n    inner(x, y, 2.0 * c)\n    return nothing\nend\nfunction root(x, y, c)\n    middle(x, y, c)\n    inner(x, y, c * c)\n    return nothing\nend\n"),
        ("a caller variable has the name of the renamed temporary", rn_nest_inner * "function middle(x, y, c)\n    inner(x, y, 2.0 * c)\n    return nothing\nend\nfunction root(x, y, c)\n    __inl_inner_1_3_middle_c1 = 5.0\n    middle(x, y, c)\n    y[4] = y[4] + __inl_inner_1_3_middle_c1 * c\n    return nothing\nend\n"),
    ]
    mktempdir() do ndir
        for (label, src) in rn_nest_cases
            npath = joinpath(ndir, "root.jl"); write(npath, src)
            ks = STADE.io_read_kernel_corpus(npath)
            ninl = STADE.inl_inline_calls(ks)
            refused = try STADE.parse_check_reserved_names(ninl[:root]); false catch; true end
            check(!refused, "nested inlining, $label: the inlined kernel is accepted by the guard")
            check(rn_run(collect(values(ks)), :root) == rn_run([ninl[:root]], :root), "nested inlining, $label: the inlined kernel computes what the source computes")
            for (gen, gname) in ((STADE.stade_adjoint_file, "adjoint"), (STADE.stade_tangent_file, "tangent"))
                outp = joinpath(ndir, "root_out_$(gname).jl")
                ok = try gen(npath, outp); isfile(outp) && filesize(outp) > 0 catch; false end
                check(ok, "nested inlining, $label: stade_$(gname)_file writes the kernel")
            end
            r = try STADE.stade_validate_adjoint_file(npath; trials = 3) catch ex; (ok = false,) end
            check(r.ok === true, "nested inlining, $label: the adjoint agrees with finite differences")
        end
    end

    # 6. sabotage
    if sabotage
        for (label, sab) in (("the reserved guard does nothing", "parse_check_reserved_names(expr::Expr) = nothing"),
                             ("the guard knows the inliner form without a suffix only", "parse_is_reserved_name(s) = s isa Symbol && startswith(string(s), \"__\") && !occursin(r\"^__inl_.+_[0-9]+_[0-9]+\$\", string(s))"),
                             ("the guard accepts every inliner name", "parse_is_reserved_name(s) = s isa Symbol && startswith(string(s), \"__\") && !occursin(r\"^__inl_\", string(s))"),
                             ("the guard accepts every name", "parse_is_reserved_name(s) = false"),
                             ("the inliner ignores the taken names", "function inl_rename_map(k, b::Expr, id::Int, taken::Set{Symbol}); params = Set(k.sig.args); locals = Set{Symbol}(); inl_collect_locals!(b, params, locals); return Dict{Symbol,Symbol}(v => Symbol(String(v) * \"_\" * String(k.sig.name) * \"_c\" * string(id)) for v in locals); end"))
            script = """
                include($(repr(joinpath(@__DIR__, "validate_reserved_names.jl"))))
                Core.eval(STADE, Meta.parse($(repr(sab))))
                println("RESULT ", try validate_reserved_names(sabotage = false) catch; 1 end)
            """
            o = sab_read(script)
            m = match(r"RESULT (\d+)", o)
            check(m !== nothing && parse(Int, m.captures[1]) > 0, "sabotage \"$label\": a check fails")
        end
    end
    println("\n", bad == 0 ? "all reserved-name checks passed" : "*** $bad reserved-name check(s) failed ***")
    return bad
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(validate_reserved_names() == 0 ? 0 : 1)
end
