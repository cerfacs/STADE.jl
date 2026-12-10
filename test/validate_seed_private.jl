include(joinpath(@__DIR__, "sabotage_run.jl"))
# ==================== validate_seed_private.jl =====================
# Phase 2 of claude/plan-contraction-gate.md. The seed kernel of an adjoint contraction group keeps every atomic add that is not a twin statement (a bias gradient summed over all rows).
# With `shared_private = true` the seed kernel gets a private variant, like the plain kernel does: the small array is accumulated in shared memory by block and added to the global array once.
#
#   julia validate_seed_private.jl
#
# Every case is a small kernel in the house style, run through the CPU shim (ownership_shim.jl) with the twin forced on (`contraction = 1`), once with `shared_private = true` and once with
# `shared_private = false`. The shim reports a conflict when two threads access one address without an atomic add or a barrier.
#   - a case that must privatize: the kernel `_a_p!` exists and ran, the host picked it, the two runs agree to 1e-12, no conflict, and some output changed;
#   - a case that must not: no `_a_p!` kernel is launched (it may exist), the two runs agree.
# The cases are written before the implementation (skill-stade-dev, discipline 1).

isdefined(Main, :STADE) || include(joinpath(@__DIR__, "..", "src", "STADE.jl"))
isdefined(Main, :con_run) || include(joinpath(@__DIR__, "validate_contraction.jl"))
isdefined(Main, :adj_src) || include(joinpath(@__DIR__, "validate_adjoint_contraction.jl"))
using Random

# like con_run, with the keyword shared_private
function sp_run(src::String, entry::Symbol, args, contraction::Int, shared_private::Bool)
    con_init!()
    return Base.invokelatest(sp_run_body, src, entry, args, contraction, shared_private)
end
function sp_run_body(src::String, entry::Symbol, args, contraction::Int, shared_private::Bool)
    Main.CUDA.MAXT[] = name -> 1024
    cuda = STADE.cgen_backend_cuda()
    plan = STADE.stade_gpu(Meta.parse(src), cuda; warp_atomics = false, shared_private = shared_private, split_reduce = 0, contraction = contraction)
    for k in plan.kernels; Core.eval(Main, k); end
    Core.eval(Main, plan.host)
    host = plan.host.args[1].args[1]
    dev = Any[a isa AbstractArray ? Main.CUDA.TArray(copy(a)) : a for a in args]
    empty!(Main.CUDA.LAUNCHED); empty!(Main.CUDA.VIOLATIONS)
    Base.invokelatest(getfield(Main, host), dev...)
    outs = Any[a isa Main.CUDA.TArray ? copy(a.data) : a for a in dev]
    return (outs = outs, launched = copy(Main.CUDA.LAUNCHED), conflicts = copy(Main.CUDA.VIOLATIONS), plan = plan)
end
sp_kernel_names(plan) = [string(k.args[1].args[1]) for k in plan.kernels]
sp_is_seed_private(nm) = occursin("_a_p!", nm)

# arguments with a bias array of n elements (a real bias gradient), n = 48 so that four threads per element fit a block of 256
sp_args(sd; n = 48, m = 67, k = 19, nb = n) = (a = adj_args(sd; n = n, m = m, k = k); a[6] = STADE.val_randn(Random.Xoshiro(sd + 500), nb); a)

# two bias gradients after the loop (two small arrays), a bias gradient with a wide index, a read of the bias array, a bias array too large for shared memory
function sp_cases()
    two = adj_src(params = ", bb2", post = "bb[o] = bb[o] + gs\n bb2[o] = bb2[o] + gs * 3.0")
    wide = adj_src(post = "bb[idx] = bb[idx] + gs")
    readb = adj_src(post = "bb[o] = bb[o] + gs * bb[1]")
    return Any[
        # (name, source, entry, argument maker, must privatize)
        ("a bias term after the loop", adj_src(post = "bb[o] = bb[o] + gs"), :con_adj, sd -> sp_args(sd), true),
        ("two bias terms (two private arrays)", two, :con_adj, sd -> (a = sp_args(sd); r = Random.Xoshiro(98); Any[a..., STADE.val_randn(r, 48)]), true),
        ("the bias index is the thread index (wide, one add per thread)", wide, :con_adj, sd -> (a = sp_args(sd); a[6] = STADE.val_randn(Random.Xoshiro(97), 67 * 48 + 8); a), false),
        ("the bias array is read in the kernel", readb, :con_adj, sd -> sp_args(sd), false),
        ("no bias term (nothing to privatize)", adj_src(), :con_adj, sd -> sp_args(sd), false),
    ]
end

function validate_seed_private()
    bad = 0
    check(ok, msg) = (println(rpad(ok ? "ok" : "FAIL", 6), msg); ok || (bad += 1))
    for (name, src, entry, mk, want) in sp_cases()
        args = mk(1)
        a = sp_run(src, entry, args, 1, true)
        b = sp_run(src, entry, args, 1, false)
        names = sp_kernel_names(a.plan)
        exists = any(sp_is_seed_private, names)
        ran = any(sp_is_seed_private, a.launched)
        err = con_relerr(a, b)
        changed = any(x -> x isa AbstractArray && any(!=(0.0), x), a.outs[4:6])
        if want
            check(exists && ran && err <= 1e-12 && isempty(a.conflicts) && changed, "$name: private seed kernel exists $exists, ran $ran, error $(round(err, sigdigits = 3)), conflicts $(length(a.conflicts)), changed $changed")
        else
            check(!ran && err <= 1e-12 && isempty(a.conflicts), "$name: no private seed kernel launched (ran $ran), error $(round(err, sigdigits = 3)), conflicts $(length(a.conflicts))")
        end
        # without shared_private the plan has no private seed kernel at all
        check(!any(sp_is_seed_private, sp_kernel_names(b.plan)), "$name: shared_private = false builds no private seed kernel")
    end
    # the budget: a bias array of 2000 elements is 16000 bytes, over the shared memory budget, so the host keeps the plain seed kernel
    src = adj_src(post = "bb[o] = bb[o] + gs")
    # 1400 rows of 48 columns give 67200 threads, enough for the ratio, so only the byte budget refuses an array of 2000 elements
    big = sp_args(2; n = 48, m = 1400, k = 5, nb = 2000)
    r = sp_run(src, :con_adj, big, 1, true); rb = sp_run(src, :con_adj, big, 1, false)
    check(!any(sp_is_seed_private, r.launched) && con_relerr(r, rb) <= 1e-12, "a bias array over the shared budget keeps the plain seed kernel")
    # too few threads for the array: 3 rows of 48 columns give 144 threads for a bias array of 48 (ratio below the limit)
    few = sp_args(3; n = 48, m = 3, k = 5)
    r = sp_run(src, :con_adj, few, 1, true); rb = sp_run(src, :con_adj, few, 1, false)
    check(!any(sp_is_seed_private, r.launched) && con_relerr(r, rb) <= 1e-12, "too few threads per element keeps the plain seed kernel")
    # an array of 100 elements fits the budget and the ratio (3216 threads), but four threads per element do not fit a block of 256
    mid = sp_args(5; n = 48, m = 67, k = 5, nb = 100)
    r = sp_run(src, :con_adj, mid, 1, true); rb = sp_run(src, :con_adj, mid, 1, false)
    check(!any(sp_is_seed_private, r.launched) && con_relerr(r, rb) <= 1e-12, "an array of 100 elements in blocks of 256 keeps the plain seed kernel")
    # the same array of 100 elements with a block-wide bias index is not refused when the array is accumulated inside a loop: not tested here (no seed shape has it)
    # the generator keeps at most cgen_private_max_arrays() arrays in shared memory, the rest stay atomic adds on the global array
    cap = STADE.cgen_private_max_arrays()
    for (na, npriv) in ((cap, cap), (cap + 1, cap))
        ps = join((", b$i" for i in 1:na))
        po = join(("bb$(i)[o] = bb$(i)[o] + gs * $(i).0" for i in 1:na), "\n            ")
        msrc = adj_src(params = replace(ps, "b" => "bb"), post = po)
        ma = sp_args(6; n = 64, m = 70, k = 5, nb = 64)
        append!(ma, Any[STADE.val_randn(Random.Xoshiro(600 + i), 64) for i in 1:na])
        r = sp_run(msrc, :con_adj, ma, 1, true); rb = sp_run(msrc, :con_adj, ma, 1, false)
        offs = Set(m.match for m in eachmatch(r"__spo_bb\d+_cuda_kernel_con_adj_1_a\b", string(r.plan.host)))
        check(any(sp_is_seed_private, r.launched) && length(offs) == npriv && con_relerr(r, rb) <= 1e-12 && isempty(r.conflicts), "$na bias arrays of 64 elements: $(length(offs)) kept in shared memory (limit $npriv)")
    end
    # the byte budget of the host test, on a synthetic group (no contraction kernel has a seed array that is both large and accumulated outside a straight line, so the guard is checked on the generated condition itself)
    cuda = STADE.cgen_backend_cuda()
    fake = (parr = [:bb], pstraight = Set{Symbol}(), a = (ka_name = Symbol("kern_a!"), count = :(m * n)))
    launch = Meta.parse("@cuda threads = nthread_per_block blocks = 1 kern_a!(bb, m, n)")
    stmts = STADE.cgen_seed_launch_stmts(launch, launch, Meta.parse("kern_a!(bb, m, n)"), fake, cuda)
    cond = stmts[end].args[1]
    evalcond(lb, mn) = Core.eval(Module(), Expr(:let, Expr(:block, :(bb = zeros($lb)), :(m = $mn), :(n = 1), :(nthread_per_block = 256)), Expr(:block, stmts[1:end-1]..., cond)))
    check(evalcond(1000, 100000) === true, "the host test accepts 1000 elements (8000 bytes) at enough threads")
    check(evalcond(1100, 100000) === false, "the host test refuses 1100 elements (8800 bytes) even at enough threads")
    check(evalcond(1000, 100) === false, "the host test refuses 1000 elements at 100 threads")
    # a zero-trip launch (no rows) must not fail and must change nothing
    z = sp_args(4; n = 48, m = 0, k = 5)
    r = sp_run(src, :con_adj, z, 1, true); rb = sp_run(src, :con_adj, z, 1, false)
    check(con_relerr(r, rb) <= 1e-12 && isempty(r.conflicts), "zero rows: the private variant runs or is skipped without error")
    println(bad == 0 ? "\nall seed-private checks passed" : "\n$bad seed-private checks FAILED")
    return bad
end
if abspath(PROGRAM_FILE) == @__FILE__
    exit(validate_seed_private() == 0 ? 0 : 1)
end
