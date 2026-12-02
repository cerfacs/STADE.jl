include(joinpath(@__DIR__, "sabotage_run.jl"))
# ==================== validate_keep_forward.jl =====================
# Checks the opt-in route STADE_KEEP_FORWARD=1 (v0.6.62): the scratch array of a forward cuBLAS product stays alive until the adjoint stage that computes the same product again,
# and the stage then skips its zero fill and its gemm.
#
#   julia validate_keep_forward.jl           units, sabotage
#   validate_keep_forward(; phases = (:units,))
#
# The kernels are small networks differentiated by `stade_adjoint` (keep_push_pop = false, fuse_ii_loops = true) and run through the CPU shim (ownership_shim.jl, gemm! multiplies on the host).
# The adjoint recomputes the product of a layer whose array a later loop reads, so the plan holds a forward gemm and a stage gemm for each such layer (two layers in the three-layer network).
#   - without the variable the plan text has no `__kp_` name and is the same as with STADE_KEEP_FORWARD=0;
#   - with it, a kept array replaces the stage of each pair: one gemm fewer for each layer, outputs equal to the default run to 1e-12, no conflict;
#   - a threshold above the work (the forward gemm does not run) leaves the variable at nothing, the stage runs and the outputs stay equal;
#   - the pairs match by operands: the layers of different size never exchange their arrays, and a product computed twice in the forward part is not paired;
#   - every kept variable is declared once, assigned once in the forward part and read once in the adjoint part.
# SABOTAGE edits of the pairing and of both halves, each of which one check must catch.

isdefined(Main, :STADE) || include(joinpath(@__DIR__, "..", "src", "STADE.jl"))
isdefined(Main, :cub_run) || include(joinpath(@__DIR__, "validate_cublas.jl"))
using Random

# three layers, h = tanh(x w1 + b1) and g = tanh(h w2) written to arrays that a later loop reads, y = g w3: the adjoint recomputes the sums of the first two layers
const KF_TWO = """function kf_mlp(x, w1, b1, w2, w3, h, g, y, m, n, k, p, q)
    for idx = 1:m * n
        o = mod(idx - 1, n) + 1
        t = div(idx - 1, n) + 1
        s = b1[o]
        for c = 1:k
            s = s + x[(t - 1) * k + c] * w1[(c - 1) * n + o]
        end
        h[idx] = tanh(s)
    end
    for idx = 1:m * p
        o = mod(idx - 1, p) + 1
        t = div(idx - 1, p) + 1
        s = 0.0
        for c = 1:n
            s = s + h[(t - 1) * n + c] * w2[(c - 1) * p + o]
        end
        g[idx] = tanh(s)
    end
    for idx = 1:m * q
        o = mod(idx - 1, q) + 1
        t = div(idx - 1, q) + 1
        s = 0.0
        for c = 1:p
            s = s + g[(t - 1) * p + c] * w3[(c - 1) * q + o]
        end
        y[idx] = s
    end
    return nothing
end"""
# one layer whose product is computed twice in the forward part (the same operands), the second copy read linearly: the adjoint recomputes only the first
const KF_DUP = """function kf_dup(x, w, h, z, y, m, n, k)
    for idx = 1:m * n
        o = mod(idx - 1, n) + 1
        t = div(idx - 1, n) + 1
        s = 0.0
        for c = 1:k
            s = s + x[(t - 1) * k + c] * w[(c - 1) * n + o]
        end
        h[idx] = tanh(s)
    end
    for idx = 1:m * n
        o = mod(idx - 1, n) + 1
        t = div(idx - 1, n) + 1
        s = 0.0
        for c = 1:k
            s = s + x[(t - 1) * k + c] * w[(c - 1) * n + o]
        end
        z[idx] = s
    end
    for idx = 1:m * n
        y[idx] = h[idx] * z[idx]
    end
    return nothing
end"""

# the adjoint text of a kernel and its arguments: random values, zero adjoints except the seed of the output
function kf_case(src::String, lens::Dict{Symbol,Int}, ints::Dict{Symbol,Int}, seed::Symbol, sd::Int)
    gen = STADE.stade_adjoint(Meta.parse(src); keep_push_pop = false, fuse_ii_loops = true)
    names = Symbol[a isa Expr ? a.args[1] : a for a in gen.adjoint.args[1].args[2:end]]
    r = Random.Xoshiro(sd)
    args = Any[]
    for nm in names
        if haskey(ints, nm); push!(args, ints[nm])
        elseif nm == seed; push!(args, STADE.val_randn(r, lens[Symbol(chop(String(nm)))]))
        elseif endswith(String(nm), "b") && haskey(lens, Symbol(chop(String(nm)))) && !haskey(lens, nm); push!(args, zeros(lens[Symbol(chop(String(nm)))]))
        else push!(args, STADE.val_randn(r, lens[nm])); end
    end
    return (src = STADE.io_expr_to_source(gen.adjoint), entry = gen.adjoint.args[1].args[1], args = args)
end
kf_two(sd = 1; m = 67, n = 70, k = 19, p = 66, q = 68) = kf_case(KF_TWO, Dict(:x => m * k, :w1 => k * n, :b1 => n, :w2 => n * p, :w3 => p * q, :h => m * n, :g => m * p, :y => m * q), Dict(:m => m, :n => n, :k => k, :p => p, :q => q), :yb, sd)
kf_dup(sd = 1; m = 67, n = 70, k = 19) = kf_case(KF_DUP, Dict(:x => m * k, :w => k * n, :h => m * n, :z => m * n, :y => m * n), Dict(:m => m, :n => n, :k => k), :yb, sd)

# a plan and a run with the variable on or off
function kf_run(c, cub::Int, keep::Bool)
    withenv("STADE_KEEP_FORWARD" => keep ? "1" : "0") do
        return cub_run(c.src, c.entry, c.args, cub)
    end
end
kf_text(r) = STADE.io_expr_to_source(r.plan.host)
kf_names(t) = sort(unique(m.match for m in eachmatch(r"__kp_[A-Za-z0-9_!]+", t)))

function kf_unit_checks()
    bad = 0
    check(ok, msg) = (println(rpad(ok ? "ok" : "FAIL", 6), msg); ok || (bad += 1))
    c = kf_two(1)
    d = kf_run(c, 1, false); k = kf_run(c, 1, true)
    td = kf_text(d); tk = kf_text(k)
    # the default text carries no kept variable, and the variable set to 0 is the default
    withenv("STADE_KEEP_FORWARD" => nothing) do
        t0 = kf_text(cub_run(c.src, c.entry, c.args, 1))
        check(t0 == td && !occursin("__kp_", t0), "default plan: no kept variable, the same text as STADE_KEEP_FORWARD=0")
    end
    names = kf_names(tk)
    check(length(names) == 2, "two layers: two kept variables ($(length(names)))")
    # each variable: declared once, assigned once in the forward part, tested and cleared in the adjoint part
    for nm in names
        nd = count(strip(l) == "$nm = nothing" for l in split(tk, "\n"))
        ntest = length(collect(eachmatch(Regex("$(nm) !== nothing"), tk)))
        check(nd == 2 && ntest == 1, "$nm: declared once, cleared once after its use, tested once ($nd nothing statements, $ntest tests)")
    end
    # one gemm fewer for each layer, outputs equal, nothing conflicts
    err = con_relerr(k, d)
    check(cub_ngemm(d) - cub_ngemm(k) == 2 && err <= 1e-12 && isempty(k.conflicts), "keep: $(cub_ngemm(k)) gemm against $(cub_ngemm(d)) (two fewer), error $(round(err, sigdigits = 3)), conflicts $(length(k.conflicts))")
    changed = any(x != y for (x, y) in zip(k.outs, c.args) if x isa AbstractArray)
    check(changed, "keep: the adjoint wrote something")
    # a threshold above the work: no gemm runs, the variables stay at nothing, the stages run on the tile twins
    big = typemax(Int) ÷ 2
    d2 = kf_run(c, big, false); k2 = kf_run(c, big, true)
    check(cub_ngemm(k2) == 0 && cub_ngemm(d2) == 0 && con_relerr(k2, d2) == 0.0 && count(adj_is_stage, k2.launched) == count(adj_is_stage, d2.launched) && count(adj_is_stage, k2.launched) > 0,
          "a threshold above the work: no gemm, the stages run as in the default ($(count(adj_is_stage, k2.launched)) stages), outputs identical")
    # the pairs match by operands: the second layer has other sizes and the outputs of every size stay equal
    for (m, n, kk, p, q) in ((67, 70, 19, 66, 68), (33, 40, 17, 25, 30), (70, 66, 31, 70, 64))
        c3 = kf_two(2; m, n, k = kk, p, q)
        a = kf_run(c3, 1, true); b = kf_run(c3, 1, false)
        check(con_relerr(a, b) <= 1e-12 && isempty(a.conflicts) && cub_ngemm(b) - cub_ngemm(a) == 2, "sizes $m x $n x $kk, $p, $q: error $(round(con_relerr(a, b), sigdigits = 3)), $(cub_ngemm(b) - cub_ngemm(a)) gemm fewer")
    end
    # a product computed twice in the forward part: the pair is refused (one adjoint stage, two forward gemm with the same signature)
    cd = kf_dup(3)
    dd = kf_run(cd, 1, false); kd = kf_run(cd, 1, true)
    check(!occursin("__kp_", kf_text(kd)) && cub_ngemm(kd) == cub_ngemm(dd) && con_relerr(kd, dd) == 0.0, "a product computed twice in the forward part: no pair, the same launches ($(cub_ngemm(kd)) gemm)")
    return bad
end

# the launch counts that decide whether a product may be paired: a launch inside a loop or launched twice is never paired
function kf_direct_checks()
    bad = 0
    check(ok, msg) = (println(rpad(ok ? "ok" : "FAIL", 6), msg); ok || (bad += 1))
    host = Meta.parse("""function h(a, n)
        for i = 1:n
            @cuda threads = 32 blocks = 1 cuda_kernel_k_1!(a)
        end
        @cuda threads = 32 blocks = 1 cuda_kernel_k_2!(a)
        @cuda threads = 32 blocks = 1 cuda_kernel_k_2!(a)
        @cuda threads = 32 blocks = 1 cuda_kernel_k_3!(a)
        return nothing
    end""")
    nl, nt = STADE.cgen_launch_counts(host, STADE.cgen_backend_cuda().launch_macro)
    check(get(nl, :cuda_kernel_k_1!, 0) == 1 && get(nt, :cuda_kernel_k_1!, 0) == 0, "a launch inside a loop counts once, and not outside the loops")
    check(get(nl, :cuda_kernel_k_2!, 0) == 2 && get(nt, :cuda_kernel_k_2!, 0) == 2, "two launches of one kernel count twice")
    check(get(nl, :cuda_kernel_k_3!, 0) == 1 && get(nt, :cuda_kernel_k_3!, 0) == 1, "a single launch outside every loop counts once in both")
    once(b) = STADE.cgen_launch_once(nl, nt, b)
    check(!once(:cuda_kernel_k_1!) && !once(:cuda_kernel_k_2!) && once(:cuda_kernel_k_3!) && !once(:cuda_kernel_k_9!), "a kernel is paired only when launched once and outside the loops")
    return bad
end

function validate_keep_forward(; phases = (:units, :sabotage), slice = 1:typemax(Int))
    bad = 0
    if :units in phases
        println("-- units")
        bad += kf_unit_checks()
        bad += kf_direct_checks()
    end
    if :sabotage in phases
        println("-- sabotage")
        check(ok, msg) = (println(rpad(ok ? "ok" : "FAIL", 6), msg); ok || (bad += 1))
        text = read(joinpath(abspath(joinpath(@__DIR__, "..")), "src", "STADE.jl"), String)
        cases = [
            ("the forward part frees the array instead of keeping it", "haskey(keepvar, base) ? Expr(:(=), keepvar[base], fc.scratch) : cgen_free_scratch(fc.scratch)]", "cgen_free_scratch(fc.scratch)]"),
            ("the adjoint stage ignores the kept array", "kept = haskey(adjkeep, base)", "kept = false"),
            ("the adjoint stage reads the variable without testing it", "emit_if(Expr(:call, :!==, kv, :nothing), Any[Expr(:(=), fsc[1], kv)", "emit_if(true, Any[Expr(:(=), fsc[1], kv)"),
            ("the variables are not declared", "isempty(keepvar) || pushfirst!(newhost.args[2].args, Any[Expr(:(=), v, :nothing) for v in sort(collect(values(keepvar)); by = string)]...)", "nothing"),
            ("the kept array stays in its variable after the stage", "Any[Expr(:(=), fsc[1], kv), Expr(:(=), kv, :nothing)]", "Any[Expr(:(=), fsc[1], kv)]"),
            ("the pairs ignore the operands", "ms = [anm for (anm, as_) in asig if as_ == fs_]", "ms = [anm for (anm, as_) in asig]"),
            ("a forward product is paired when another one has the same signature", "(length(ms) == 1 && length(others) == 1) || continue", "length(ms) == 1 || continue"),
            ("a launch inside a loop counts as outside", "dn = e.head in (:for, :while, :function, :let, :try, :do, :->) ? depth + 1 : depth", "dn = depth"),
            ("a kernel launched twice is paired", "b = first(bs); nlaunch[b] = get(nlaunch, b, 0) + 1; depth == 0 && (ntop[b] = get(ntop, b, 0) + 1)", "b = first(bs); nlaunch[b] = 1; depth == 0 && (ntop[b] = 1)"),
            ("a launch inside a loop is paired", "cgen_launch_once(nlaunch, ntop, b::Symbol) = get(nlaunch, b, 0) == 1 && get(ntop, b, 0) == 1", "cgen_launch_once(nlaunch, ntop, b::Symbol) = get(nlaunch, b, 0) == 1"),
        ]
        mktempdir() do tmp
            for (label, old, new) in cases[intersect(eachindex(cases), slice)]
                n = length(findall(old, text))
                if n != 1
                    check(false, "sabotage \"$label\": anchor found $n times")
                    continue
                end
                path = joinpath(tmp, "STADE_sab.jl")
                write(path, replace(text, old => new; count = 1))
                script = """
                    include($(repr(path)))
                    cd($(repr(@__DIR__)))
                    include($(repr(joinpath(@__DIR__, "validate_keep_forward.jl"))))
                    n = sab_phase_sum($(repr("validate_keep_forward.jl")), $(repr(label)), [kf_unit_checks, kf_direct_checks])
                    println("RESULT ", n)
                """
                out = sab_read(script)
                m = match(r"RESULT (\d+)", out)
                caught = out == "ERR" || m === nothing || parse(Int, m.captures[1]) > 0
                check(caught, "sabotage \"$label\": " * (caught ? "a check fails" : "NOT CAUGHT"))
            end
        end
    end
    println("\n", bad == 0 ? "all keep-forward checks passed" : "*** $bad keep-forward check(s) failed ***")
    return bad
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    exit(validate_keep_forward() == 0 ? 0 : 1)
end
