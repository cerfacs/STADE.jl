include(joinpath(@__DIR__, "sabotage_run.jl"))
# ==================== validate_contraction_gate.jl =====================
# The route gate of an adjoint contraction group (claude/plan-contraction-gate.md, STADE v0.10.0).
# The twin route (tile kernels) runs when the tile count of the group, with the split of the sum counted, reaches a quarter of the block target.
# Before v0.10.0 a group with a bias gradient in its seed kernel did not count the split. Now every group counts it, and STADE_TILE_GATE=0 restores the old rule.
#
#   julia validate_contraction_gate.jl            the cases of both backends, then the sabotage cases
#   julia validate_contraction_gate.jl nosab      the cases only
#   julia validate_contraction_gate.jl cuda       the cases of one backend (cuda or jacc) in this process: the two CPU shims cannot share a process
#
# Every case runs on the CPU shim with the CUDA backend and with the JACC backend (the two call sites of the rule), with the new rule and with STADE_TILE_GATE=0.
# A case checks the route (are the twin kernels launched), the parity with the plain kernels (contraction = 0) and that the run changed some output.

isdefined(Main, :STADE) || include(joinpath(@__DIR__, "..", "src", "STADE.jl"))
# the CUDA shim and the JACC shim define the same module: one backend for each process
const GATE_BACKEND = ("jacc" in ARGS) ? :jacc : :cuda
if GATE_BACKEND === :jacc
    isdefined(Main, :jcn_run) || include(joinpath(@__DIR__, "validate_jacc_contraction.jl"))
else
    isdefined(Main, :con_run) || include(joinpath(@__DIR__, "validate_contraction.jl"))
    isdefined(Main, :adj_src) || include(joinpath(@__DIR__, "validate_adjoint_contraction.jl"))
end
using Random

# a run with the rule `rule` ("1" is the new rule, "0" the rule of v0.9.x), on the backend `be`
function gate_run(be::Symbol, rule::String, src, args, contraction::Int)
    return withenv("STADE_TILE_GATE" => rule) do
        be === :cuda ? con_run(src, :con_adj, args, contraction) : jcn_run(src, :con_adj, args, contraction; backend = :cuda)
    end
end
gate_twins(be::Symbol, r) = be === :cuda ? count(adj_is_twin, r.launched) : count(jcn_is_tile, r.launched)
gate_err(be::Symbol, a, b) = be === :cuda ? con_relerr(a, b) : jcn_relerr(a, b)
gate_changed(r, args) = any(x != y for (x, y) in zip(r.outs, args) if x isa AbstractArray)

# the cases: name, source, arguments, twins with the new rule, twins with the old rule (a group runs two twins or none). The minimum contraction length is 256, the default.
# A weight of 16 tiles with a bias gradient is not a case: its bias index takes the column-block path, which the CPU shim does not run (CuStaticSharedArray).
function gate_cases()
    bias = adj_src(post = "bb[o] = bb[o] + gs")
    two = adj_src(params = ", bb2", post = "bb[o] = bb[o] + gs\n bb2[o] = bb2[o] + gs * 3.0")
    plain = adj_src()
    tall = adj_args(1; m = 4000, n = 16, k = 16)            # one tile, a sum over 4000 rows: 31 split blocks
    return Any[
        ("narrow weight, long sum, a bias gradient (the case of the plan)", bias, tall, 2, 0),
        ("narrow weight, long sum, no bias gradient", plain, tall, 2, 2),
        ("mid-size weight (9 tiles), long sum, no bias gradient", plain, adj_args(2; m = 300, n = 192, k = 192), 2, 2),
        ("mid-size weight (9 tiles), long sum, a bias gradient", bias, adj_args(2; m = 300, n = 192, k = 192), 2, 0),
        ("short sum (one split), a bias gradient", bias, adj_args(3; m = 100, n = 16, k = 16), 0, 0),
        ("sum length not a multiple of the split, a bias gradient", bias, adj_args(4; m = 4001, n = 16, k = 16), 2, 0),
        ("one side smaller than 16, a bias gradient", bias, adj_args(5; m = 4000, n = 8, k = 8), 0, 0),
        ("two bias gradients in one group", two, (a = adj_args(6; m = 4000, n = 16, k = 16); push!(a, STADE.val_randn(Random.Xoshiro(66), 16)); a), 2, 0),
    ]
end

function validate_contraction_gate(; sabotage::Bool = true, backends = (GATE_BACKEND,))
    bad = 0
    check(ok, msg) = (println(rpad(ok ? "ok" : "FAIL", 6), msg); ok || (bad += 1))
    # the rule itself
    withenv("STADE_TILE_GATE" => nothing) do
        check(STADE.cgen_contraction_gate(Any[:resid], false) === true, "default: a group with a residual atomic add counts the split")
        check(STADE.cgen_contraction_gate(Any[], false) === true, "default: a group without one counts it")
    end
    withenv("STADE_TILE_GATE" => "0") do
        check(STADE.cgen_contraction_gate(Any[:resid], false) === false, "STADE_TILE_GATE=0: a group with a residual atomic add does not count the split")
        check(STADE.cgen_contraction_gate(Any[], false) === true, "STADE_TILE_GATE=0: a group without one counts it")
        check(STADE.cgen_contraction_gate(Any[:resid], true) === true, "STADE_TILE_GATE=0: a convolution gather group counts it")
    end
    for (name, src, args, tnew, told) in gate_cases()
        for be in backends
            try
                base = gate_run(be, "1", src, args, 0)
                new = gate_run(be, "1", src, args, 256)
                old = gate_run(be, "0", src, args, 256)
                ok = gate_twins(be, new) == tnew && gate_twins(be, old) == told && gate_err(be, new, base) <= 1e-12 && gate_err(be, old, base) <= 1e-12 &&
                     isempty(new.conflicts) && gate_changed(new, args)
                check(ok, "$name [$be]: twins new rule $(gate_twins(be, new)) (want $tnew), old rule $(gate_twins(be, old)) (want $told), error $(round(max(gate_err(be, new, base), gate_err(be, old, base)), sigdigits = 3)), conflicts $(length(new.conflicts)), changed $(gate_changed(new, args))")
            catch e
                check(false, "$name [$be]: " * first(sprint(showerror, e), 300))
            end
        end
    end
    # a zero-trip group: no rows (the sum is empty) and no columns
    bias = adj_src(post = "bb[o] = bb[o] + gs")
    for be in backends, (nm, a) in (("no rows", adj_args(7; m = 0, n = 16, k = 16)), ("no inner length", adj_args(8; m = 4000, n = 16, k = 0)))
        try
            z = gate_run(be, "1", bias, a, 256); zb = gate_run(be, "1", bias, a, 0)
            check(gate_err(be, z, zb) == 0.0 && gate_twins(be, z) == 0, "zero-trip, $nm [$be]: no twin runs and the result equals the plain kernels")
        catch e
            check(false, "zero-trip, $nm [$be]: " * first(sprint(showerror, e), 300))
        end
    end
    println(bad == 0 ? "\nall contraction-gate cases passed" : "\n$bad contraction-gate checks FAILED")
    sabotage && bad == 0 && (bad += gate_sabotage())
    return bad
end

# Sabotage: each edit of the rule must make a case fail. The edited copy of STADE.jl runs the cases of one backend in a fresh process.
function gate_sabotage()
    here = @__FILE__
    src = read(joinpath(@__DIR__, "..", "src", "STADE.jl"), String)
    cases = Any[
        ("the rule never counts the split for a residual group", "cgen_contraction_gate(resid, conv::Bool) = cgen_tile_gate_all() || isempty(resid) || conv", "cgen_contraction_gate(resid, conv::Bool) = isempty(resid) || conv"),
        ("the rule always counts the split, also under STADE_TILE_GATE=0", "cgen_tile_gate_all() = get(ENV, \"STADE_TILE_GATE\", \"1\") != \"0\"", "cgen_tile_gate_all() = true"),
        ("the rule never counts the split", "cgen_contraction_gate(resid, conv::Bool) = cgen_tile_gate_all() || isempty(resid) || conv", "cgen_contraction_gate(resid, conv::Bool) = false"),
    ]
    bad = 0
    for (name, from, to) in cases, be in (:cuda, :jacc)
        count(from, src) == 1 || (println("FAIL  sabotage \"$name\": anchor found $(count(from, src)) times"); bad += 1; continue)
        tmp = tempname() * ".jl"
        write(tmp, replace(src, from => to))
        script = "include($(repr(tmp))); empty!(ARGS); push!(ARGS, \"$be\"); include($(repr(here))); exit(validate_contraction_gate(sabotage = false) == 0 ? 0 : 1)"
        out = sab_read(script)
        caught = occursin("RESULT 1", out) || occursin("FAIL", out)
        println(rpad(caught ? "ok" : "FAIL", 6), "sabotage \"$name\" [$be] is caught")
        caught || (bad += 1)
        rm(tmp; force = true)
    end
    println(bad == 0 ? "all contraction-gate sabotage cases caught" : "$bad contraction-gate sabotage cases NOT caught")
    return bad
end

if abspath(PROGRAM_FILE) == @__FILE__
    if "cuda" in ARGS || "jacc" in ARGS
        exit(validate_contraction_gate(sabotage = false) == 0 ? 0 : 1)
    end
    bad = 0
    for be in ("cuda", "jacc")
        bad += run(ignorestatus(`$(Base.julia_cmd()) --project=$(Base.active_project()) $(@__FILE__) $be`)).exitcode == 0 ? 0 : 1
    end
    bad == 0 && !("nosab" in ARGS) && (bad += gate_sabotage())
    exit(bad == 0 ? 0 : 1)
end
