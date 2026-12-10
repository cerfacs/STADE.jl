include(joinpath(@__DIR__, "sabotage_run.jl"))
# ==================== validate_cublas_batched.jl =====================
# Checks the opt-in route STADE_CUBLAS_BATCHED=1 (v0.6.63): a batched forward product (the heads of an attention) runs as one strided-batched cuBLAS call (cublasDgemmStridedBatched, or cublasSgemmStridedBatched under precision = Float32; another precision keeps the tiled kernel) that writes the sums into a scratch
# array, and the plain kernel reads them. With STADE_KEEP_FORWARD=1 the adjoint stage that computes the same product again reads the scratch array of the forward call.
#
#   julia validate_cublas_batched.jl           units, sabotage
#   validate_cublas_batched(; phases = (:units,))
#
# The kernel is a small attention (the index expressions of the transformer block of the benchmark kit): scores sc[h, t, u] = exp(scale * sum_c q[t, h, c] k[u, h, c]), the row sums
# den[h, t], and att[t, h, c] = sum_u sc[h, t, u] v[u, h, c] / den[h, t]. It is differentiated by `stade_adjoint` and run through the CPU shim (ownership_shim.jl, where the batched call
# multiplies on the host and is logged as cublas_gemm_batched!).
#   - the default plan has no batched call, and is the same text with STADE_CUBLAS_BATCHED=0;
#   - with the variable on, the forward products and the adjoint stages run as batched calls, the outputs agree with the default run to 1e-12 and nothing conflicts;
#   - with the keep route too, the adjoint stages read the forward scratch arrays: one batched call fewer for each kept variable, the same outputs;
#   - a threshold above the work keeps every tile twin and the plain kernels, and the outputs agree; a threshold between the work of one head and of all heads runs the batched calls;
#   - the arrays have exactly the length of the kernel (the last head of the value block ends at the last element of qkv): the batched call still runs.
# SABOTAGE edits of the plan, each of which one check must catch. Three guards have no sabotage entry because the kernel cannot reach them: the array length check (a kernel that reads
# past its array fails in its plain version too), the leading dimension check and the row count check of the descriptor.

isdefined(Main, :STADE) || include(joinpath(@__DIR__, "..", "src", "STADE.jl"))
isdefined(Main, :kf_case) || include(joinpath(@__DIR__, "validate_keep_forward.jl"))
using Random

const KB_ATTN = """function kb_attn(qkv, sc, den, att, tt, d, d3, nh, dh)
    for idx = 1:nh * tt * tt
        u = mod(idx - 1, tt) + 1
        t = mod(div(idx - 1, tt), tt) + 1
        h = div(idx - 1, tt * tt) + 1
        ss = 0.0
        for c = 1:dh
            ss = ss + qkv[(t - 1) * d3 + (h - 1) * dh + c] * qkv[(u - 1) * d3 + d + (h - 1) * dh + c]
        end
        sc[idx] = exp(ss * 0.3)
    end
    for idx = 1:nh * tt
        sd = 0.0
        for u = 1:tt
            sd = sd + sc[(idx - 1) * tt + u]
        end
        den[idx] = sd
    end
    for idx = 1:tt * d
        c = mod(idx - 1, d) + 1
        t = div(idx - 1, d) + 1
        h = div(c - 1, dh) + 1
        sa = 0.0
        for u = 1:tt
            sa = sa + sc[((h - 1) * tt + t - 1) * tt + u] * qkv[(u - 1) * d3 + 2 * d + c]
        end
        att[idx] = sa / den[(h - 1) * tt + t]
    end
    return nothing
end"""

function kb_case(sd = 1; tt = 33, nh = 3, dh = 8)
    d = nh * dh; d3 = 3d
    gen = STADE.stade_adjoint(Meta.parse(KB_ATTN); keep_push_pop = false, fuse_ii_loops = true)
    names = Symbol[a isa Expr ? a.args[1] : a for a in gen.adjoint.args[1].args[2:end]]
    r = Random.Xoshiro(sd)
    lens = Dict(:qkv => d3 * tt, :sc => nh * tt * tt, :den => nh * tt, :att => tt * d)
    ints = Dict(:tt => tt, :d => d, :d3 => d3, :nh => nh, :dh => dh)
    args = Any[]
    for nm in names
        if haskey(ints, nm); push!(args, ints[nm])
        elseif nm == :attb; push!(args, STADE.val_randn(r, lens[:att]))
        elseif endswith(String(nm), "b") && haskey(lens, Symbol(chop(String(nm)))); push!(args, zeros(lens[Symbol(chop(String(nm)))]))
        else push!(args, STADE.val_randn(r, lens[nm])); end
    end
    return (src = STADE.io_expr_to_source(gen.adjoint), entry = gen.adjoint.args[1].args[1], args = args)
end

# a run with the batched route and the keep route on or off
function kb_run(c, cub::Int; batched::Bool = true, keep::Bool = false)
    withenv("STADE_CUBLAS_BATCHED" => batched ? "1" : "0", "STADE_KEEP_FORWARD" => keep ? "1" : "0") do
        return cub_run(c.src, c.entry, c.args, cub)
    end
end
kb_nbat(r) = count(==("cublas_gemm_batched!"), r.launched)
kb_text(r) = STADE.io_expr_to_source(r.plan.host)

function kb_unit_checks()
    bad = 0
    check(ok, msg) = (println(rpad(ok ? "ok" : "FAIL", 6), msg); ok || (bad += 1))
    c = kb_case(1)
    d = kb_run(c, 1; batched = false)
    withenv("STADE_CUBLAS_BATCHED" => nothing, "STADE_KEEP_FORWARD" => nothing) do
        t0 = kb_text(cub_run(c.src, c.entry, c.args, 1))
        check(t0 == kb_text(d) && !occursin("cublasDgemmStridedBatched", t0), "default plan: no batched call, the same text as STADE_CUBLAS_BATCHED=0")
    end
    check(kb_nbat(d) == 0, "default run: no batched call launched")
    b = kb_run(c, 1)
    nb = kb_nbat(b)
    err = con_relerr(b, d)
    check(nb >= 2 && err <= 1e-12 && isempty(b.conflicts), "batched: $nb batched calls, error $(round(err, sigdigits = 3)), conflicts $(length(b.conflicts))")
    check(any(x != y for (x, y) in zip(b.outs, c.args) if x isa AbstractArray), "batched: the adjoint wrote something")
    k = kb_run(c, 1; keep = true)
    errk = con_relerr(k, d)
    nkept = length(kf_names(kb_text(k)))
    check(nkept >= 1 && kb_nbat(b) - kb_nbat(k) == nkept && errk <= 1e-12 && isempty(k.conflicts), "batched and keep: $(kb_nbat(k)) batched calls against $(nb), one fewer for each of the $nkept kept variables, error $(round(errk, sigdigits = 3))")
    check(count(occursin("__kp_", l) for l in split(kb_text(k), "\n")) > 0 && !occursin("__kp_", kb_text(b)), "the keep route adds the kept variables, and only with its own variable")
    big = typemax(Int) ÷ 2
    h = kb_run(c, big)
    check(kb_nbat(h) == 0 && con_relerr(h, d) <= 1e-12, "a threshold above the work: no batched call, the tile twins run, outputs agree")
    # a threshold between the work of one head and of all heads: the work counts the batch, so the batched calls run
    mid = 15000
    check(33 * 33 * 8 < mid < 3 * 33 * 33 * 8, "the test sizes put the threshold $mid between the work of one head and of all heads")
    m = kb_run(c, mid)
    check(kb_nbat(m) >= 2 && con_relerr(m, d) <= 1e-12, "a threshold between one head and all heads: $(kb_nbat(m)) batched calls")
    # the keywords of stade_gpu give the same plans as the variables, and a keyword wins over a variable
    kwrun(; batched, keep) = withenv("STADE_CUBLAS_BATCHED" => nothing, "STADE_KEEP_FORWARD" => nothing) do
        cub_run(c.src, c.entry, c.args, 1; extra = (cublas_batched = batched, keep_forward = keep))
    end
    kb_ = kwrun(batched = true, keep = false); kk = kwrun(batched = true, keep = true); kf_only = kwrun(batched = false, keep = true)
    check(kb_text(kb_) == kb_text(b) && kb_nbat(kb_) == nb, "keyword cublas_batched = true (no variable): the plan of STADE_CUBLAS_BATCHED=1")
    check(kb_text(kk) == kb_text(k) && kb_nbat(kk) == kb_nbat(k), "keywords cublas_batched and keep_forward (no variable): the plan of both variables")
    kfv = kb_run(c, 1; batched = false, keep = true)
    check(kb_text(kf_only) == kb_text(kfv), "keyword keep_forward = true (no variable): the plan of STADE_KEEP_FORWARD=1")
    off = withenv("STADE_CUBLAS_BATCHED" => "1", "STADE_KEEP_FORWARD" => "1") do
        cub_run(c.src, c.entry, c.args, 1; extra = (cublas_batched = false, keep_forward = false))
    end
    check(kb_text(off) == kb_text(d), "keywords false win over both variables set to 1: the default plan")
    plan_cuda = STADE.stade_cuda(Meta.parse(c.src); warp_atomics = false, shared_private = false, split_reduce = 0, contraction = 1, cublas = 1, cublas_batched = true, keep_forward = true)
    check(STADE.io_expr_to_source(plan_cuda.host) == kb_text(k), "stade_cuda passes both keywords on")
    # the precision: the routine of the call is the one of the precision of the script. The routine that a run calls is logged by the shim.
    nrun(r, name) = count(==(name), r.launched)
    pre(pr, keep) = withenv("STADE_CUBLAS_BATCHED" => nothing, "STADE_KEEP_FORWARD" => nothing) do
        cub_run(c.src, c.entry, c.args, 1; extra = (cublas_batched = true, keep_forward = keep, precision = pr))
    end
    # Float32: the scratch array holds Float32 values, so the outputs agree with the plan without the batched route to the rounding of Float32 (1e-5), not to 1e-12
    for keep in (false, true)
        r64 = pre(Float64, keep); r32 = pre(Float32, keep)
        t64 = kb_text(r64); t32 = kb_text(r32)
        check(nrun(r64, "cublas_gemm_batched!") >= 2 && nrun(r64, "cublas_sgemm_batched!") == 0 && occursin("cublasDgemmStridedBatched", t64) && !occursin("cublasSgemmStridedBatched", t64),
              "precision Float64, keep = $keep: the Float64 routine only ($(nrun(r64, "cublas_gemm_batched!")) calls)")
        z32 = withenv("STADE_CUBLAS_BATCHED" => nothing, "STADE_KEEP_FORWARD" => nothing) do
            cub_run(c.src, c.entry, c.args, 1; extra = (cublas_batched = false, keep_forward = keep, precision = Float32))
        end
        e32 = con_relerr(r32, z32)
        check(nrun(r32, "cublas_sgemm_batched!") >= 2 && nrun(r32, "cublas_gemm_batched!") == 0 && occursin("cublasSgemmStridedBatched", t32) && !occursin("cublasDgemmStridedBatched", t32) && occursin("1.0f0", t32) && isempty(r32.conflicts) && e32 <= 1e-5 && nrun(z32, "cublas_sgemm_batched!") == 0,
              "precision Float32, keep = $keep: the Float32 routine only ($(nrun(r32, "cublas_sgemm_batched!")) calls), Float32 factors, no conflicts, error against the plan without the batched route $(round(e32, sigdigits = 3))")
    end
    # the Float32 batched plan has the calls of the Float64 plan, one for one
    check(nrun(pre(Float32, true), "cublas_sgemm_batched!") == nrun(pre(Float64, true), "cublas_gemm_batched!") && nrun(pre(Float32, false), "cublas_sgemm_batched!") == nrun(pre(Float64, false), "cublas_gemm_batched!"),
          "Float32 and Float64 plans have the same number of batched calls, with and without the keep route")
    # a precision without a batched routine keeps the tiled kernel: no batched call, the text of the plan without the batched route
    h16 = pre(Float16, false)
    p16 = withenv("STADE_CUBLAS_BATCHED" => nothing, "STADE_KEEP_FORWARD" => nothing) do
        cub_run(c.src, c.entry, c.args, 1; extra = (cublas_batched = false, keep_forward = false, precision = Float16))
    end
    check(nrun(h16, "cublas_gemm_batched!") + nrun(h16, "cublas_sgemm_batched!") == 0 && !occursin("StridedBatched", kb_text(h16)) && kb_text(h16) == kb_text(p16),
          "precision Float16: no batched call, the plan of the run without the batched route")
    # other sizes: the head width, the head count and the length of the sequence
    for (tt, nh, dh) in ((33, 3, 8), (17, 4, 5), (40, 2, 16))
        c2 = kb_case(2; tt, nh, dh)
        a = kb_run(c2, 1; keep = true); z = kb_run(c2, 1; batched = false)
        e = con_relerr(a, z)
        check(kb_nbat(a) >= 2 && e <= 1e-12 && isempty(a.conflicts), "tt = $tt, heads = $nh x $dh: $(kb_nbat(a)) batched calls, error $(round(e, sigdigits = 3))")
    end
    return bad
end

function validate_cublas_batched(; phases = (:units, :sabotage), slice = 1:typemax(Int))
    bad = 0
    if :units in phases
        println("-- units")
        bad += kb_unit_checks()
    end
    if :sabotage in phases
        println("-- sabotage")
        check(ok, msg) = (println(rpad(ok ? "ok" : "FAIL", 6), msg); ok || (bad += 1))
        text = read(joinpath(abspath(joinpath(@__DIR__, "..")), "src", "STADE.jl"), String)
        cases = [
            ("the batched plan runs without its variable", "return batched ? cgen_cublas_batched_plan(d, scratch, minwork; beta, prec) : nothing", "return cgen_cublas_batched_plan(d, scratch, minwork; beta, prec)"),
            ("stade_gpu does not pass cublas_batched on", "keep_forward, cublas_batched, conv_gather = conv_gather && p === Float64, prec = p))", "keep_forward, conv_gather = conv_gather && p === Float64, prec = p))"),
            ("stade_gpu does not pass keep_forward on", "keep_forward, cublas_batched, conv_gather = conv_gather && p === Float64, prec = p))", "cublas_batched, conv_gather = conv_gather && p === Float64, prec = p))"),
            ("the adjoint stage ignores cublas_batched", "cgen_cublas_forward_plan(fst.desc, fst.scratch[1], minwork; batched, prec)", "cgen_cublas_forward_plan(fst.desc, fst.scratch[1], minwork; prec)"),
            ("the forward plan ignores cublas_batched", "cgen_cublas_forward_plan(d, sc, cublas; beta = 0.0, batched = cublas_batched, prec)", "cgen_cublas_forward_plan(d, sc, cublas; beta = 0.0, prec)"),
            ("stade_cuda does not pass the keywords on", r"(stade_gpu\(expr, cgen_backend_cuda\(\); [^\n]*?)keep_forward, cublas_batched, ", s"\\1"),
            ("the Float32 plan calls the Float64 routine", "prec === Float32 ? :cublasSgemmStridedBatched : nothing", "prec === Float32 ? :cublasDgemmStridedBatched : nothing"),
            ("a precision without a batched routine gets the Float64 routine", "prec === Float32 ? :cublasSgemmStridedBatched : nothing", "prec === Float32 ? :cublasSgemmStridedBatched : :cublasDgemmStridedBatched"),
            ("stade_gpu does not pass the precision on", "conv_gather = conv_gather && p === Float64, prec = p))", "conv_gather = conv_gather && p === Float64))"),
            ("the forward plan does not pass the precision on", "cgen_cublas_forward_plan(d, sc, cublas; beta = 0.0, batched = cublas_batched, prec)", "cgen_cublas_forward_plan(d, sc, cublas; beta = 0.0, batched = cublas_batched)"),
            ("the adjoint stage does not pass the precision on", "cgen_cublas_forward_plan(fst.desc, fst.scratch[1], minwork; batched, prec)", "cgen_cublas_forward_plan(fst.desc, fst.scratch[1], minwork; batched)"),
            ("the second adjoint stage does not pass the precision on", "cgen_cublas_stage_plan(A.a.fstage, cublas; batched = cublas_batched, prec) : nothing", "cgen_cublas_stage_plan(A.a.fstage, cublas; batched = cublas_batched) : nothing"),
            ("the stride between two matrices of the second operand is zero", "ob = cgen_cublas_operand_batched(d.B.arr, fb.off, K, N, fb.co[1], fb.co[2], fb.co[3], nb)", "ob = cgen_cublas_operand_batched(d.B.arr, fb.off, K, N, fb.co[1], fb.co[2], 0, nb)"),
            ("the stride between two matrices of the output is zero", "oc = swap ? cgen_cublas_operand_batched(scratch, fc.off, N, M, fc.co[2], fc.co[1], fc.co[3], nb; len = lenC) :", "oc = swap ? cgen_cublas_operand_batched(scratch, fc.off, N, M, fc.co[2], fc.co[1], 0, nb; len = lenC) :"),
            ("the head column of a product over the whole width is not mapped to its head", "idxB = headcol ? subcv(d.B.idx) : d.B.idx", "idxB = d.B.idx"),
            ("the transpose flags are not swapped with the operands", "fl(t) = swap ? !t : t", "fl(t) = t"),
            ("the scratch array does not hold the batch", "Expr(:call, :*, Expr(:call, :*, d.Mh, d.Nh), d.Bh)))", "Expr(:call, :*, d.Mh, d.Nh)))"),
            ("the work of a product does not count the batch", "Expr(:call, :Float64, K)), Expr(:call, :Float64, nb))", "Expr(:call, :Float64, K)), 1.0)"),
            ("the signature keeps beta", "bpos = length(c.args) == 8 ? 7 : 15", "bpos = length(c.args) == 8 ? 7 : 14"),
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
                    include($(repr(joinpath(@__DIR__, "validate_cublas_batched.jl"))))
                    n = sab_phase_sum($(repr("validate_cublas_batched.jl")), $(repr(label)), [kb_unit_checks])
                    println("RESULT ", n)
                """
                out = sab_read(script)
                m = match(r"RESULT (\d+)", out)
                caught = out == "ERR" || m === nothing || parse(Int, m.captures[1]) > 0
                check(caught, "sabotage \"$label\": " * (caught ? "a check fails" : "NOT CAUGHT"))
            end
        end
    end
    println("\n", bad == 0 ? "all batched cuBLAS checks passed" : "*** $bad batched cuBLAS check(s) failed ***")
    return bad
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    exit(validate_cublas_batched() == 0 ? 0 : 1)
end
