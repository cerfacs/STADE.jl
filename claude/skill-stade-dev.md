---
name: skill-stade-dev
description: >
  Use whenever writing, reviewing, or refactoring Julia code that is part
  of STADE itself (the automatic differentiation engine for skill-stade
  kernels) — as opposed to the numerical kernels STADE differentiates,
  which are governed by skill-stade instead. Trigger any time the user
  asks for code implementing or modifying a STADE pipeline stage (parse,
  shape inference, activity analysis, snapshot/TBR analysis, derivative
  rules, linearization, tangent or adjoint codegen, GPU codegen, file
  I/O, validation).
---

# skill-stade-dev: house style and architecture contract for STADE

STADE is a single-file (`STADE.jl`), function-only Julia AD engine for
kernels compliant with skill-stade. This skill is the contract
that keeps independently-developed pieces mergeable.

## Installing Julia

Julia isn't on apt, and JuliaLang's binary host isn't reachable. The
user mirrors the official 1.10.11 LTS tarball as a GitHub release asset.

```bash
curl -sL https://github.com/luciano-drozda/julia-tar/releases/download/julia-1.10.11/julia-1.10.11-linux-x86_64.tar.gz -o /home/claude/julia.tar.gz
echo "fb49c6b174600cd2051e37ba3f7330f8acf06dd00bce609bab6611387fdb37bf  /home/claude/julia.tar.gz" | sha256sum -c -
tar -xzf /home/claude/julia.tar.gz -C /home/claude/
export PATH="/home/claude/julia-1.10.11/bin:$PATH"
```

The sha256 matches the official JuliaLang checksum. **If it fails, stop**
— treat the tarball as untrusted and tell the user. Re-verify if the
URL or tag ever changes. Prepend the `export PATH` line to every
subsequent `bash_tool` call needing Julia.

## Hard rules

1. **No `module` blocks**, except the single `module STADE ... end` that
   wraps the file. One file, organized by `# ==== prefix_* ====` banners.
2. **No `struct` or `@enum`.** Records are plain `NamedTuple`s with a
   fixed key set. Open-ended key sets use `Dict`.
3. **No global `const`** or any top-level mutable/shared state. Lookup
   tables are built fresh inside the function that uses them.
4. **Every function name carries its stage prefix**: `parse_`, `shape_`,
   `der_`, `emit_`, `act_`, `snap_`, `lin_`, `tgen_`, `agen_`, `hvp_`,
   `cgen_`, `jgen_`, `ii_`, `val_`, `io_`, `stade_`, and three stages
   added in v0.4.46 for code that was already there: `inl_` (kernel
   inlining), `norm_` (kernel-to-kernel normalisation: a pure rewrite of
   a kernel that states a fact the analyses cannot see) and `ddpgen_` (the
   data-parallel epilogue, called `bgen_` until v0.5.0). `io_` is the only prefix permitted to touch
   the filesystem. A function sits under the banner of its own stage,
   and every `stade_` function under a `stade_*` banner (the public API);
   a one-line helper may sit next to the code it serves. This replaces namespacing —
   a cross-prefix name collision is a bug to fix before merging.
5. **Frozen data shapes.** Changing a key is a breaking-change event
   across every stage touching it.
   - kernel `(sig, body)`
   - sig `(name, args, kinds::Dict{Symbol,Symbol}, independents, dependents)`;
     kinds ∈ `:scalar_float :scalar_int :array_float :array_int`;
     independents/dependents auto-derived by `parse_kernel`, never
     required from a caller
   - statement `(kind=:assign|:for|:if|:while, ...)`; a `while` is
     `(kind=:while, cond, body)`. The derivative stages support it
     (adjoint and HVP refuse it with `keep_push_pop = false`), and every
     walker must read its `cond` as well as its `body`
   - snapshot site `(kind=:value|:array|:branch|:tripcount|:whilecount|:whilecarry, array, at)`
   - linearization node `(op, args, darg_exprs)`
   - `ii_plan` `Dict{site_key => :independent|:reduction|:mixed|:recompute}`
6. **Expressions are raw `Expr`/`Symbol`/`Number`** — never a custom AST.
7. **Every stage function is pure** given its documented inputs (except
   `io_*`). This is what lets a contributor build `agen_*` against a
   hand-written fake `snap_plan` output.
8. **Comments are short and sparse** — one line, only where the code
   isn't self-explanatory. Design rationale belongs here, not inline.
9. **No corpus-specific code in `STADE.jl`.** Nothing may name a kernel
   in `val-corpus/`.
10. **A loop nest is whatever `for` structure the source contains.**
    skill-stade fuses a rectangular nest into one `for idx = 1:n*m` with
    indices recovered by `div`/`mod`. Treat that as a depth-1 nest with
    tripcount `n*m`. **The derivative stages (`parse_` through `hvp_`,
    `ii_`, `snap_`, `agen_`) never pattern-match body-level `div`/`mod` to
    reconstruct a synthetic nest** — those are ordinary assignments, not
    loop structure. A wrong match there changes a gradient and nothing
    fails loudly, and the flat loop is already correct without it.
    **The GPU stages (`cgen_`, `jgen_`) may recognize the flat form for
    speed**, because there a wrong match costs speed or is refused by a
    guard, and the fused style hides the reduction over the inner index
    that a row-wise kernel needs. A recognizer in those stages must:
    (a) match the exact shape (`div(r, N) + 1` and `mod(r, N) + 1` of one
    `r = idx - 1`, `N` made of kernel parameters only, each of `idx`, the
    row and the column assigned once, only scalar, store and atomic
    statements in the body), (b) refuse every other use of the derived
    symbols and every atomic target that depends on the column,
    (c) launch its twin only when a run-time condition proves that the flat
    range is exactly R rows of N (`mod(n_iter, N) == 0`, and for a
    descending loop `n_iter == lo`), keeping the plain kernel as the
    fallback, (d) be a twin or an opt-in keyword first, and (e) have a
    sabotage case for each guard. `cgen_rowblock_kernel` is the model.
    A recognizer that only decides WHETHER a loop may be offloaded, and
    does not rewrite it, may replace (c) and (d) with a symbolic proof,
    because the loop then runs as written and nothing is rewritten:
    `cgen_array_sliced_by_decoded_loopvar` (v0.5.6, `cgen_split_loop_gate`
    only; `cgen_array_ok_strict` stays untouched, because the AD
    ii-classification shares it). It accepts only when each digit is
    `mod(div(v - 1, P_k), R_k) + 1` (or `mod(v - 1, R_k) + 1` for the
    last), set once before its use, each `P_k` is the product of the later
    radices, each `R_k` is a kernel parameter or a literal that the loop
    does not assign, the range is exactly `1:` or `:-1:1` over the product
    of all radices, and every access holds all digits at fixed
    dimensions. Any other shape stays on the host, and each guard has a
    sabotage case in `test/validate_decode_gate.jl`.
11. **`snap_*`/`agen_*` duplicated pairs must be changed identically.**
    `stade_ii_plan_check` and `stade_site_level_tbr_check` assert exact
    equality between the two copies; treat a disagreement as a
    one-sided edit, not as a reason to relax the assertion.

## Public flag surface

`stade_tangent`/`stade_adjoint`/`stade_hvp` (and the `_file`
wrappers) take exactly two: `keep_push_pop::Bool = true` and
`fuse_ii_loops::Bool = false`. Site-level TBR is unconditional.
`stade_adjoint` (and its `_file` wrapper) takes one more,
`primal_outputs::Bool = true`; see below. Tangent and HVP do not take it.

Any new snapshot-exclusion mechanism must go through
`agen_ii_override_ectx`. `agen_push_pop_source` reads `ectx.push_pop`,
so modifying `value_needed` alone is silently ignored.

### `primal_outputs`

`true` must stay byte-identical to the output without the keyword. `false`
drops the forward sweep when the backward sweep reads no primal-written name
before writing it, touches no stack or table, and the forward body holds no
adjoint statement (a fused independent loop does). It then drops stores into
kernel-written arrays that nothing reads, the scalar assignments that only fed
them (kept when the right side has `push!`/`pop!`), and loops left empty.
The primal arrays keep their input values; the gradients are identical.

A store that reads a scalar accumulated in a loop nested in another loop that
also accumulates into an array is kept: the GPU stage splits the gradient loop
only while that scalar is live (`agen_dse_inner_acc!`).

### `keep_push_pop`

`true` must stay byte-identical to `ii_plan = nothing` output — both
flags off is an exact rollback, and that is what makes a two-flag
surface defensible for this much machinery.

`false` replaces every `push!`/`pop!` with an indexed write/read into a
pre-sized `Vector`, addressed by a closed-form, thread-local position.
This is what makes GPU codegen possible at all: a shared stack pointer
has no meaning once a loop splits across threads, and a running counter
is no substitute either, since a launch guarantees no visit order.

Slot order within a site **follows the thread loop**: the first loop frame
that the GPU stage turns into a kernel (or a reduction) is the
fastest-varying digit, and the other frames follow row-major in nest order
(`agen_local_position`). Adjacent threads then touch adjacent slots. With no
such frame the order is row-major, as before v0.4.23. Any new formula must
stay a bijection onto `1:multiplicity`; `test/validate_layout_bijection.jl`
measures that and the consecutive-thread property.

The mark of each loop comes from `agen_loop_par_map`, which runs `cgen_body`
on the primal (`cgen_from_kernel`) and reads the decision records
(`body_id = objectid(loop body)`). It is built once in `agen_layout`, kept in
`layout.par`, and read by `agen_frame` in the forward and the backward sweep.
The backward sweep keys on `primal_body[idx]`, not on its own linearization
node. A loop without a mark is an error, so the two sweeps cannot disagree
silently. The mark is a guess about the adjoint: a wrong guess costs speed,
never a result. If the walk throws, every loop counts as sequential.
`test/validate_thread_frame.jl` pins the verdict of nine small kernels.
Do not decide the thread from `cgen_split_loop_gate` alone: it called a
ping-pong time loop parallel while the real stage keeps it on the host.
**Measured on a V100:** the U-Net adjoint is 7.7 to 9.8 times faster than at
v0.4.22, and a time loop around two thread loops (`heat1d_multi`) matches
v0.4.22, where the outermost-fastest order (v0.4.23) was 1.1 to 3.0 times
slower. A linear kernel cannot show a forward/backward index mismatch (the
adjoint never uses the restored value), so sabotage-test index consistency
on a nonlinear corpus kernel.

**Tier A**: index computable in closed form from kernel arguments and
the site's own loop nest. Push/pop sites are matched by a *structural*
key, `agen_site_key(body, idx[, bv])`, never a running counter —
the two sweeps visit sites in different orders, and a launch guarantees
no visit order.

**Tier B**: a loop whose bound is reassigned inside *any* ancestor loop
has no closed-form trip count. The ancestor does not have to carry a
value between its own iterations. `agen_ragged_block`
resolves it into per-ancestor-iteration prefix/value tables, keeping the
site indexed and mutation-free; a narrow per-*stack* (never
per-occurrence) `push!`/`pop!` fallback remains for what can't resolve.

A Tier A size term that reads a scalar *assigned again later* must never be read live: the sweeps would
disagree on the offset of every later block. In a kernel with ragged blocks `agen_layout` replaces such
a term by `__mult_<k>`, set by the `initstacks_*` replay where the site stands and passed like `__tot_*`.

**Rematerialized restores** (`agen_remat_plan`, `keep_push_pop=false` only): a
pre-write save whose old value is an earlier same-block write of a pure
expression (read-only-after-load arrays, ints defined once per block, literals)
is replaced by recomputing that expression in the backward sweep, and its slot
disappears. Without it a tiled convolution's per-tap saves force 255 registers
and spills. A new snapshot-exclusion mechanism still has to leave the site-level
push map consistent for layout and emission: `agen_remat_apply` does that. Never
let a float local into the recomputed expression, and never skip the array-write
rule: the sabotage of purity, nested-write clearing and block-local int rules
all fail `remat_shapes`.

**Cross-iteration restores** extend the same pass to a loop-local scalar's first
write (`agen_remat_cross_*`): its save is dropped and each reverse iteration
rebuilds the end-of-iteration value from the last write's pure rhs. The scalar
must be written only at the top level of loop bodies, never rewritten in a
statement nested in a body that writes it, read only after a write in its own
body, and the decision is all-or-nothing per scalar. Never replace the per-body
coverage by a kernel-wide read count (it never fires on a tiled kernel whose
register names are reused across loops) or by an outer body's write (the first
iteration would read that write and later ones the previous iteration's value).

A cross scalar needs no block-boundary stack either: the emission walks pass
`ii_plan` and `cross` to `agen_block_boundary_vars`, the layout walks do not
(superset sizing), and `agen_finalize_stacks` must run (`force`) so the empty
stack is pruned.

**Array snapshot** (`agen_asnap_plan`, `keep_push_pop=false` only): a loop that
scatters into an array `A` and reads `A` after every write pushes the old value
at each write, and the push is a read-modify-write that keeps the loop on the
host. One copy of the whole `A` at the head of each iteration of the enclosing
loop, restored at the tail of its reverse, replaces those pushes and lets the
scatter offload (`ttgc`: 18 to 6 host loops). It is right only when every
derivative read of `A` follows every write to `A` in the body (G4). The
mechanism leaves the per-write pushes alone for every other array. Wiring: a
pseudo-site `<A>_snap` (stack `<A>_snap_stack`) joins the snapshot plan, the
push map gets `agen_site_key(B, 0, A) => true` and loses the write sites, and
`initstacks_*` takes the array, returns `__len_A` after the stacks and the
adjoint takes it as a trailing argument (`length` is not a whitelisted
intrinsic, so no generated kernel calls it; `cgen_is_length_call` admits it in
`initstacks_*` only). Correctness guards G4, G7, G9, G12 must each fail an
oracle or the array-state comparison when removed. G6, G10, G13, G14 are cost
guards: removed, the plan changes and the result stays right, and the stack
grows (a whole-array copy per iteration costs `length(A)` where a per-slice
write costs a few slots). Do not widen G14 past scatters: it is what keeps the
copy off `mpnn`, `transformer` and `advection`. An array-state comparison
against `keep_push_pop=true` is mandatory, because the gradient can stay right
while the restore is missing.

**Live-out rule of the ii classifier.** An `:independent` loop is fused at the
forward position and must not consume an adjoint that code after the loop seeds.
An active accumulator read after its loop defers to the backward position
(`:mixed`); any other live-out local refuses the loop. Change both classifier
copies identically.

**A site collides with itself.** A plain accumulation `a[t + k]` under an inner
serial loop is a cross-thread race even with a single write site; the pairwise
overlap analysis never sees it. `cgen_write_self_overlaps` counts only positive
evidence (integer coefficient on the thread variable, an offset that moves with
the loop through integer-scaled sums); a symbolic stride stays trusted.

Tier B index expressions must stay **pure** — an embedded mutation
double-evaluates under `hvp_double_stmt`. Any block-local scalar a
formula depends on must be in `value_vars` and substituted through its
own value table, never read as a bare in-scope reference.

The sizing loop writes a block's value tables and totals **before the first
retiring assignment**: a write to a size-relevant scalar that some loop, at any
depth, has already read as a bound. Look at nested loop headers **and** at
nested assignments, not only top-level statements (`retire_nested`, `retire_if`,
`retire_in_if`). A bound read again after its reassignment inside the same
iteration is refused with a message, not sized.

`initstacks_*`'s signature grows to accept the free variables its size
expressions reference — including scalars **derived in the kernel body**
(`n_d = n * d`), whose defining assignments are hoisted into its body in
dependency order. Its body must have **no free variable outside its
parameter list**; that invariant is guarded.

### `fuse_ii_loops`

Eliminates snapshots for provably-safe loops. Named after Tapenade's
`$AD II-LOOP`, but *proven* rather than asserted: `snap_ii_plan` and
`agen_ii_plan` are independent implementations, cross-checked. That caps
coverage at what can be proven, and the trade is deliberate.

| kind | forward position | backward position |
|---|---|---|
| `:independent` | *replaced* by one fused un-reversed loop | already emitted |
| `:reduction` | ordinary loop, `vn_red` excluded from push | `agen_emit_ii_loop(recompute=true)` |
| `:mixed` | ordinary loop, `vn_local` excluded | same; **never split** across positions |
| `:recompute` | ordinary loop, `vn_local` excluded | same as `:reduction` |

`:recompute` exists for loops containing an **escaping array write**:
the others fuse differentiation at the forward position, moving that
array's adjoint too early; `:recompute` moves nothing and replaces
snapshots with re-execution.

**The walker is post-order** — nested loops are classified before the
loop containing them, so the enclosing loop can see they're covered.
Reversing this silently disables nested classification.

Constraints, each of which is load-bearing for correctness:

- `ii_body_has_surviving_snapshot` must key on **site-level** decisions,
  not whole-variable `value_needed`. A pure accumulation
  (`res[i] = res[i] + auxres`) is value-needed as a variable yet emits no
  push; treating it as one refuses every scatter-accumulate loop.
- `agen_emit_ii_loop`'s `fwd` half is the real primal at the forward
  position but only a **recompute** at the backward one, where it must
  be filtered to scalar assignments. Re-executing array writes applies
  every accumulation twice — **gradients stay bit-identical while this
  happens**, so only an array-*state* comparison catches it.
- `ii_recomputable`'s scalar rule is **live-in**, not "assigned
  elsewhere". A scalar reassigned in a later unrelated region is fine.
- `ii_array_intact` is the exact dual of
  `ii_body_has_escaping_array_write` — one asks whether a *read* is
  reachable after the loop, the other a *write*. The wraparound pass is
  mandatory.
- Classification must check the candidate loop's **own header**, not
  only its body: `for i = 1:cur` with `cur` retired each pass gets its
  header re-run at the backward position against the wrong value.
- `agen_ii_covered_write_check`'s covered-kind tuple must list **every**
  kind. Missing one is the difference between "classified" and "the
  stack actually disappears".
- A local assigned two or more times with a read between the first and
  last assignment (`ii_versions_read`) has several live VERSIONS per
  iteration. Fusing or recomputing such a loop rebuilds the scalar from its
  last assignment only, so every read sees the final version. Both
  classifiers refuse it, except a self-accumulation `v = v + t`, which has
  one version. A register-tiled convolution reloads its weight scalar per
  tap; with the flag on, the gradient of its input came out wrong (relative
  error about 2) until this check. `ii_multiversion` is the witness.

Measured effect (peak stack slots, `false` → `true`): `ttgc` 504 → 240,
`transformer` 2406 → 1095, `unet` 432 → 324. Every other kernel is
unaffected — dominated by loops with no value-needed local scalar.
**Don't justify extensions on breadth this won't deliver.**

## Validation

The corpus is in `val-corpus/`. `validate_corpus.jl` runs
four oracles per kernel — tangent, adjoint, HVP (all central differences,
~1e-8 floor) and the **exact tangent-vs-adjoint dot-product identity**
`<Yb, J·Xd> == <J'·Yb, Xd>` (~1e-15, no epsilon). The exact oracle
catches systematic adjoint errors two orders below what FD can see; it
does *not* validate the tangent, since a bug shared by both codes
cancels, so it complements rather than replaces.

- **Pass the flags you generated with** through to the *validator*, not
  only to generation. The validator's defaults will otherwise check a
  different mode's math than the one under test, and the flagged path
  goes unexercised.
- Run in halves — `validate_corpus.jl` take kernel names.
- **Seed and draw so that Julia 1.10 and 1.11 give the same data.** Seed with `STADE.val_stable_seed(name)` (FNV-1a of the
  name), draw normals with `STADE.val_randn` and shuffle with `STADE.val_shuffle!`, and use `Random.Xoshiro(seed)` for an
  explicit generator. Never `hash`, `MersenneTwister`, `randn` or `shuffle!`. Measured on 1.10.11 and 1.11.9 (rome runs 1.11,
  the build host 1.10): every `MersenneTwister` stream differs, `randn(n)` differs for a large n, even a loop of scalar `randn`
  diverges after a few thousand draws, and `shuffle!` gives another permutation. `rand` of the default generator and of
  `Xoshiro` (floats, integer ranges, `randperm`) and `hash` of a String agree, and `val_randn` builds on `rand` only. A
  validator that uses the unstable forms tests other data on each machine, so a defect that one draw exposes can stay hidden
  on the other. `test/validate_seed_stable.jl` holds fixed values, fails if a Julia version changes one, and scans `test/` for
  the four forms.
- The baseline generator draws random integer arguments and retries.
  It gates candidates on the `keep_push_pop=false` `initstacks_*`, so a
  dimensionally incoherent draw is redrawn automatically — generic, with
  no per-kernel annotation. It catches only the *loud* class; a
  valid-but-wrong shape (`d != h*dk`) needs the relation **derived in
  the kernel body** instead, making the bad state unrepresentable.

## GPU (`cgen_`/`jgen_`)

`stade_gpu` ingests **already-generated** code; its keywords are
`precision`, `reduction_threshold`, `hoist_atomics`, `gather_stencil` (all backends) and the CUDA-only `warp_atomics`,
`sync_free_reduce` and `shared_private` (all default on; `false` restores the old output exactly), plus the CUDA-only opt-in
`coarsen` (default 1 = old output), `coarsen_min` and `coarsen_fill` (launch tests of the variant; 0 forces it) and `coarsen_occ` (occupancy gate, default 0.6; 0 removes it). Every backend also takes `inbounds` and `dead_scalars` (default on; both `false` is the exact v0.4.31 text). CUDA also takes `split_reduce` (lanes per output, default 16; 0 off), `split_min_inner` and `split_max_out`. CUDA also takes the opt-in `fresh_gradient` and `fresh_check` (default off; see below). **Only `keep_push_pop=false` output is
a GPU target** — `:stack` mode's growable `Vector`s are inherently
host-only. The caller pre-offloads array arguments; stacks must come
from the converted `initstacks_*_cuda`, not the host `initstacks_*`.

### `fresh_gradient` and `fresh_check` (CUDA, opt-in)

`fresh_gradient = true` rewrites `g[idx] = g[idx] + e` to `g[idx] = e` for an adjoint array with one write per element per call (`cgen_fresh_gradient`,
every condition proved on the text). The caller owns the contract: `g` zeroed, one adjoint call per reset. The CPU adjoint is not changed. A broken contract gives
wrong gradients and no error, so it is never a default. `false` must stay byte-identical to the output without it.

`fresh_check = true` adds an entry check per flagged array (`cgen_fresh_check`): an error if the array holds a non-zero value or a NaN. It runs after every other
GPU pass. The `isempty` guard is load-bearing on the device (`maximum(abs, empty CuArray)` is `-Inf`) and invisible on the CPU, so a V100 run covers it. The check costs
a reduction and a synchronization per array: for tests, not timing. `fresh_check` without `fresh_gradient` flags nothing and changes nothing.

### `split_coalesce` and `cublas` (CUDA)

`split_coalesce` (default `true`) transposes the split twin when every lane-loop reference has unit coefficient (`cgen_split_unit_refs`); `false` is the v0.4.59 text. `cublas = W` (default `2^26` from v0.4.62, `0` = off) emits
`CUDA.CUBLAS.gemm!` for an adjoint product with affine dense operands and M * N * K >= W, with the tile twin as the runtime fallback (`cgen_cublas_plan`). Both change summation order, so compare to 1e-12, not bitwise.
Sabotage-test the guards (`validate_split.jl`, `validate_cublas.jl`); a guard the adjoint recognizer cannot reach gets a comment, not a sabotage entry.
`row_block = M` (default `0`, opt-in) emits a row-block twin of a flat `div`/`mod` loop with an accumulation into `A[i]` (`cgen_rowblock_kernel`); it is the model for rule 10 (a GPU-stage recognizer: exact shape, refusal of other uses, run-time proof of whole rows, plain fallback, sabotage cases). The twin needs a device check, because the CPU shim has no shuffles.
Under `cublas > 0` a scratch array that a gemm or the first kernel fully writes is allocated `undef` (gemm with beta 0.0); the shim poisons undefined floats with NaN. The split recognizer skips empty loops and judges a temporary live after a loop only if a later item reads it before assigning it.

GPU parity compares to a **BigFloat truth** (the same CPU code run in 192-bit
BigFloat), never to the Float64 CPU result alone: the CPU result is off the exact
value by up to 1e-10 on a large HVP, so a device-vs-CPU gap is noise. One
verdict per run: the worst device error over the trials is at most 20 times the
worst CPU error, or at most an absolute ceiling of 1e-10, floor `rtol`. The device
rounds differently (libm, fused operations, atomic order), so its error is not a
multiple of the host's: the ratio ran from 0.01 to 87 on 192 V100 trials, and a
per-trial 20x rule failed a deterministic draw. A new GPU claim needs both
`validate_gpu_truth.jl` (no GPU) and a device run.

**`while` inside a thread (v0.5.8, B7).** `cgen_device_body` and `jgen_device_body` emit a `while` as a sequential loop inside the thread, for primal and tangent. Every analysis that gates a split must read the `while` CONDITION as well as its body: free variables (`cgen_collect_vars!`), use before definition (`cgen_use_before_def`), array accesses (`cgen_collect_array_accesses!`, `cgen_deep_array_occurrences!`, `cgen_array_private_to_loop`). When `while` first reached a kernel, the free-variable walk missed the condition (a device compile error, found only on the V100) and `cgen_array_private_to_loop` skipped a top-level `while` silently (a missed hazard, found by an adversarial case). Audit a statement kind a new way: list every walker that dispatches on `:for` and check it handles the new kind and its header expressions. `test/validate_while_in_thread.jl` isolates each guard; `cgen_rmw_walk!` and `cgen_collect_subst_accesses!` also read the `while`, but no case reaches them alone, because `cgen_array_private_to_loop` refuses first.

**Known limit (B6).** With `fuse_ii_loops = false`, an independent loop that rewrites a local scalar keeps a snapshot stack for it: the forward loop saves the scalar before assigning it (the previous iteration's value) and the reverse loop reads the restored one, so both loops carry a value between iterations and stay on the host. That is correct, not a gate defect. Offloading it would give wrong gradients. `fuse_ii_loops = true` proves the stack unnecessary and offloads. Do not teach `cgen_`/`jgen_` to recompute such a stack: that is a third copy of the `snap_ii_plan`/`agen_ii_plan` proof. `test/validate_scalar_stack_limit.jl` pins both sides. Of the 111 battle subjects only `f1_scalar_priv` differs between the two settings.

Measure **loops offloaded**, never device-kernel count — adjacent
splittable loops merge, so fewer kernels can mean more offloaded.

**An HVP must offload exactly as well as its adjoint.** It is the adjoint
with every statement doubled by `hvp_double_stmt` — same loops, same
bounds, same snapshot sites. Any gap is a defect, not a property of the
mode. `validate_offload.jl` measures both against one ceiling.

Nothing downstream of `cgen_snapshot_save_dead` may assume a snapshot
save and its covering overwrite are **adjacent**. That holds for an
adjoint and is two statements early for an HVP, whose interleaved shadow
twin sits between them. mpnn is the witness: adjoint fully offloaded,
HVP launching one kernel per graph edge and per graph node. `cgen_`/
`jgen_` are the only stages that ingest already-doubled code, so they are
the only place this class can appear.

**Split-gate hazards.** Plain writes through unknown indices are trusted;
only provable overlap is refused. `cgen_split_loop_gate` therefore ends
with `cgen_overlap_proven_arrays` (`:overlap`) and
`cgen_rmw_hazard_arrays` (`:rmw`, gathered indices only, a wider rule lost
cellscatter, mpnn and entry_dead). It starts by folding a CSE'd
accumulation back to `A[e] += x` (`cgen_fold_accumulates`), without which
`idm_cse_acc` is refused. `validate_ownership.jl` is the oracle, and its
known-flag table stays empty; `idm_dup_write` is the designated flag.

**Save-only scalars.** `cgen_saveonly_synth` lets a register-tiled loop
offload although its stack saves read a scalar before assignment. It needs
the four conditions in the manual (end-of-body push, no later read, no read
outside loops that write it, every other read covered). Never relax
`cgen_use_before_def` for a read that computes something: only the bare
`X_stack[i] = v` save is exempt. Sabotage each guard: the ownership check
fails with relative error 0.9 to 1.5 when one is removed.

`jgen_` gets no free zero-trip guard. `cgen_launch_expr` survives a
zero-trip loop by launching one block whose threads all fail the device
kernel's own `__tid > trip_count` check; JACC's callee is a plain indexed
function with no such guard, and `range = 0` raises `DivideError` on a
live device. `jgen_launch_expr` must skip the launch instead.

A JACC kernel with more than `jgen_max_splat_args()` free variables takes them as
one tuple (`__jargs`), because JACC splats its arguments and Julia cannot compile
a splat that wide. Never hold such a loop on the host instead: a host fallback
mishandles any scalar adjoint that JACC promoted to a device array.

**The `ii` callers use the strict gate only.** `cgen_reduction_only_loop`
(`snap_ii_classify`, `agen_ii_classify`) must stay byte-identical in result.
The GPU split uses `cgen_split_loop_gate`, which adds the accumulate-only and
consume-only idioms. Never route an `ii` caller through it, and never let the
strict gate call `cgen_array_ok_idiom`: AD output changes with no oracle
failing. `validate_ii_coverage.jl` pins `idm_src_consume` at zero for this.

**Plain writes are trusted, and the trust is tested.** Iterations of an
offloaded loop own disjoint elements for plain writes. After any change to a
gate or to `cgen_device_assign`, run `validate_ownership.jl` (CPU, no GPU),
`validate_idiom_oracle.jl` and `validate_atomic_guarantee.jl`. A new flag in
the ownership check is a finding: reproduce it on the previous source before
calling it a regression, and list it in `own_known()` with its reason.

A GPU parity pass means nothing unless the kernel **wrote** something.
Elements *compared* is the wrong count: an all-zero integer draw leaves
arrays at full length while every loop bound collapses to zero trips.
Count elements changed. GPU baselines live in their own `.gpu.yaml`
namespace, because `.yaml` is gitignored and `validate_zerotrip.jl`
deliberately draws integers from `[0, 2]`.

`validate_backend_agreement.jl` compares kernel counts between CUDA and JACC, so every CUDA-only twin variant that is on by default
(`reduce_block`, `row_block`, `shared_private`, ...) must be pinned off in its CUDA call, and an unpinned one fails 30 pairs at once
(it did in every chain on record, v0.4.71 to v0.5.2, unnoticed because the script returned 0). A new twin gets a pin and an entry in its "pins still
matter" block.

A loop-invariant atomic is hoisted (`cgen_hoistable_atomic_keys`) only after
its index passes four tests: no array read, no variable assigned in the loop,
not the loop variable, and every use of the array in the loop is a site. The
flush after the loop is guarded by a flag set inside it. A zero-trip loop must
not flush: an index can be 0 exactly when the loop does not run, and the flush
would write out of bounds. `test/validate_atomic_hoist.jl` sabotage-tests each
test, the flag and the cap.

A privatized kernel is a **second function** (`_p` suffix) chosen by the host,
never a branch inside the original: a first version kept both paths in one
kernel and cost 7 to 14 percent on kernels that declined privatization. A
privatization test passes only if a device run shows the variant faster at
the size it is chosen for; the same kernel changes sign between sizes, so
measure two sizes. A site that used the warp helper keeps it on the shared
copy: dropping it made a 3M-parameter MLP adjoint 2.6 times slower.
`test/validate_shared_private.jl` sabotage-tests each qualification and each
launch test; GPU parity uses `shared_private = 0` so the variant actually runs.

The adjoint of an affine stencil scatters (`xb[i-1] += ..; xb[i+1] += ..`),
which costs one atomic per term. `cgen_gather_stencil` rewrites such a loop into
a **gather loop** (thread `j` owns `xb[j]` and sums the terms of iterations
`j - c`, recomputed at the shifted index) plus a residual loop, so no atomic is
left. It runs on the ingested adjoint before the other GPU passes and changes
only loops it can prove: step ±1, assignments only, receiving arrays touched
only by accumulations at `var + constant`, every other written array owned and
replayed as a scalar, at most 8 offsets and 24 replayed statements. Read the
mechanism before changing it: the receiving array must never be read in the
loop (a replay would read a partial sum), a scalar read before it is defined
carries a value between iterations, and a loop that is refused must come back
unchanged. `test/validate_gather_stencil.jl` sabotage-tests each of these. A gathered
kernel has no atomic, so `validate_write_overlap` checks the property instead (one plain
write at the thread's own index, no other access of that array); its atomic-repair checks
run with `gather_stencil = false`, which is the exact rollback.

`dead_scalars` deletes a scalar assignment that nothing reads later in the thread (backward liveness, least fixpoint in
loops, opaque statements keep all they mention live, an array read counts as pure only when `inbounds` is on); `inbounds` wraps
the whole kernel body, thread guard inside, in `@inbounds`. Both run last, on the kernels. An `@inbounds` kernel turns a wrong index into
a silent wrong access, so debug with `inbounds = false`, and a validator that inspects generated text must pass both `false`. A
mutant that cannot change any output (the first guess of the loop fixpoint) cannot be sabotage-tested; say so, do not hide it.
A sabotage harness must keep the modified source: guard the include in the test file with `isdefined(Main, :STADE) ||`, or every
mutant runs against the original and "NOT CAUGHT" means nothing.

`split_reduce = L` (CUDA) emits a twin `<name>_s!` of a one-thread-per-output kernel whose inner loops accumulate (`s = s + t`) or update arrays: a block of
32 outputs x L lanes, lane-partitioned loops, partial sums in dynamic shared memory summed in the same order by every lane, stores on lane 1 or lane-partitioned,
`sync_threads()` between groups of items that read what another wrote. The host launches it only when the outputs are in `1:split_max_out`, the inner trip count is at
least `split_min_inner`, the strides are nonzero and the block fits `CUDA.maxthreads` of the compiled twin. Read the guards before changing anything: an accumulator that
another statement reads, an integer start, a temporary live after the loop, a plain-stored array seen outside its loop or at two indices, and an atomically updated array that is read
each make the lanes disagree. Forced onto kernels with large outputs or short inner loops the twin is slower (the transformer lost 25%); the limits are measured, not derived. One guard
(the plain-stored array appears nowhere outside its loop) cannot be sabotage-tested: every shape that reaches it is already refused by the plain-write gate, so say it is a second
line of defense. Validators that inspect text pass `split_reduce = 0`.

`gather_stencil` is a level: 0 off, 1 gather form only (the v0.4.28 output), 2 (default) adds the
**zero-fold**. A residual that only touches its own elements (index = loop variable, assignments,
no carried scalar, no scalar escaping it) folds into the gather loop that FOLLOWS it as a guarded
prologue; each thread zeroes its own element and then adds. It cannot fold into the preceding
gather, because neighbour threads still read the old values, so the last zero of a time step (no
gather after it) stays a launch. Fold only when the residual's range lies provably inside the
gather's (constant affine difference) and the gather touches the zeroed arrays only at its own
variable. `test/validate_gather_stencil.jl` sabotage-tests each condition; the scalar rename
`_z<tag>` is redundant with the escape test and cannot be sabotage-tested.

Level 6 (opt-in, `gather_stencil = 6`; `true` is 5) is the **framed gather** (`cgen_gather_framed_loop`): the loop runs over the interior cells of a
flat grid that has a frame (`p = o + j * ld + i + 1`, plus `k * ld2` in 3D, run-time `o` and `ld`), and the
adjoint adds to `p` plus whole rows, planes and columns. A thread owns memory element `q`, decodes its digits
(`mod`/`div` by `ld`) and tests per offset that the sending cell lies in the box. The proof that carries it is the
digit window: `ld >= E + (dmax - dmin)` for each coordinate, shown on the outer definitions with `cgen_gather_ge`;
without it two cells decode to one `q`. A loop that does not prove it comes back unchanged. The residual loop is
renamed `__gr_<tag>`; the zero-fold of a framed residual goes through `ctx.recs` and `ctx.folds` (the cells and the
one cell-index polynomial of the residual, against the gather loop it joins) and
needs: the same loop length and coordinate forms, the same cell-index polynomial, the cell inside the digit windows
and inside the thread range, no other thread reading an array the residual writes, and no scalar of the residual
read later. The carry fold takes it through the same function. Transfer loops (restriction, prolongation) stay
scatters: their indices are not polynomials of the coordinates. `STADE_GATHER_FRAMED_FOLD=0` keeps the residual
apart. A fold gives the cell-index scalar of the residual the address of the thread (`q` plus a constant): any other
form (a `mod`/`div` chain) makes the device gate see two indices of one array and leaves the loop on the HOST, where it
runs one scalar device read at a time (v0.8.38; the multigrid adjoint then took 60 s a call). Measure the property: the
offload phase of `test/validate_gather_framed.jl` counts framed gather loops left on the host, on the CUDA file of the
benchmark kit. `test/validate_gather_framed.jl` (units against the original on the host, the corpus through the oracles
with the rewrite applied, offload, sabotage of every guard) and the corpus kernels `framed_jacobi2d` and `framed_jacobi3d`.
V100: the multigrid adjoint gains 1.6 to 4.3 % at n2047 and loses at n511 and n1023, so level 6 is not the default.

`coarsen = K` (CUDA, opt-in) emits a second kernel `<name>_c!` beside the plain one, in which a
thread runs K iterations 32 apart and sums the atomic adds of the copies in registers when their
addresses agree (thread-invariant, or a division of the thread index by a divisor above 32); the host
launches it only when `D >= coarsen_min` (threads per address) and the trip count is at least
`coarsen_fill`, and a private kernel (`shared_private`) wins over it. The plain kernel is never edited,
which is what keeps `coarsen = 1` byte-identical. Launch indices skip variants (`cgen_kernel_count`),
a variant is never privatized, and the validators force it with `coarsen_min = 0`. Measured on a V100
it wins on `unet2` (-16 to -18%) and, without the gate, lost on the transformer (+17%): the variant takes 1.6 to 2 times
the registers, so fewer blocks fit per SM. The ratio of blocks per SM by registers (variant over plain) separated all 15
kernels measured (<= 0.50 lost 17 to 39%, >= 0.60 gained or was neutral), so the host compiles both kernels with `launch=false`,
reads `CUDA.registers` and launches the variant only if that ratio is at least `coarsen_occ` (v0.4.30; it runs after the
thread-count tests, so a declined launch probes nothing). Merged share of atomic sites and the register count alone did not separate
the kernels; do not add them back without new data. The gate stays opt-in with `coarsen`, and 0.6 is measured on two kernel families
on one GPU model. `test/validate_coarsen.jl` sabotage-tests each guard, the selector and the gate (its CPU shim models `launch=false` and `CUDA.registers`).

## Self-check before returning STADE code

- [ ] No `module` but the one that wraps the file, no `struct`, `@enum`, top-level `const`, or shared state
- [ ] Correct stage prefix on every function, under the banner of its stage; no filesystem outside `io_*`
- [ ] `NamedTuple`s match the frozen shapes; a `:while` handled by every walker, its condition included; no ad hoc keys
- [ ] Plain `Expr`/`Symbol`/`Number`, never a custom type
- [ ] Only documented upstream shapes as inputs
- [ ] No caller-supplied independents/dependents
- [ ] Comments one line, only where non-obvious
- [ ] No corpus kernel named in `STADE.jl`
- [ ] Derivative-stage loop-nest analysis walks actual `for` structure; no synthetic nests (a `cgen_`/`jgen_` flat-index recognizer follows rule 10's list instead)
- [ ] Duplicated `snap_*`/`agen_*` pairs edited identically; the
      `stade_*_check` assertions pass
- [ ] Tier B index expressions pure; block-local scalars via value tables
- [ ] `initstacks_*` has no free variable outside its parameter list
- [ ] A `keep_push_pop=false` claim went through `stade_validate_*_file`
      with the flag explicitly passed
- [ ] A GPU claim was measured for **both** `:adjoint` and `:hvp`, and the
      run changed a nonzero number of elements

### Linearity and first touch

The value-needed rule treats `+`, `-`, a product with exactly one
non-literal operand, and a quotient with a literal denominator as linear.
It lives in three copies, `snap_linear_call`, `agen_linear_call` and
`ii_linear_call`, and they change together. A pass that asks whether the
**primal** reads a value (`norm_first_touch`) must count every occurrence,
never the value-needed rule: a linear read still sees the entry value, and a
reset written over it changes the primal. A `while` proves no write.
`cgen_loop_runs_once` is false for a `while`. `test/validate_linear_scale.jl`
sabotage-tests each of these.

## Discipline

1. Adversarial test kernels **before** implementing.
2. A minimal synthetic passing is not sufficient — validate on the corpus.
3. Check generated code directly, not just `ok=true`.
4. Run the corpus after every change, with matching flags.
5. Permanent regression test using the shape that caught the bug.
6. When a guard test breaks, the gate is wrong, not the test.
7. **Sabotage-test every new guard.** One never seen to fail is one you
   don't know you have.
8. **Measure the property, not a proxy.** Device-kernel count is not
   offload coverage; a liveness walker that cannot kill is not liveness;
   a single-kernel fingerprint is not default-path drift. Print the
   per-item detail beside any aggregate and check they agree.
9. **Verify a mechanism before writing it down in a comment.** A
   confidently wrong comment is worse than none.
10. **Keep a corpus kernel for every syntactic shape the analyses can
    encounter.** A shape absent from the corpus is a path that is never
    executed, and an unexecuted path is where defects survive. When
    adding a mechanism, enumerate the shapes it can meet and check one
    of each is represented.
11. **A loop that may not run has not run.** Any analysis concluding
    "this write establishes X" must prove the write executes: at the
    body's own top level, in BOTH arms of an `:if`, or inside a loop
    whose LITERAL bounds prove an iteration. A runtime bound proves
    nothing. The same applies in reverse -- an unprovable write also
    destroys anything established earlier, so it must clear the fact
    rather than be skipped.

    This exact bug has been written six separate times, in
    `norm_first_touch`, `cgen_last_assign_is_zero`,
    `ii_kill_and_collect!`, `cgen_loop_convergent_constant`, and the
    post-loop `known_consts` update in both `cgen_body` and `jgen_body`.
    Every instance produced silently wrong gradients; none was caught by
    the corpus unaided, and two needed a GPU run. The sixth was found by
    the fix for the fifth, not by the audit that followed it -- so audit
    by construction, not by recall.

    The audit that works: grep for a recursion into `stmt.body` whose
    result is ASSIGNED to accumulated state (`state = f(stmt.body, ...)`).
    That is the shape every instance took. Pure collectors that union,
    existence searches that return early, and codegen walkers that emit
    statements are all immune -- an unexecuted loop can only remove
    things from a union, never add a false fact. What is left after that
    filter is small enough to read line by line.

    Two ways to reach it. `test/validate_zerotrip.jl` runs the whole
    corpus with `int_lo = 0`, so any loop whose bound IS an integer
    argument executes zero times -- 19 kernels draw one, deterministically
    (validate_corpus seeds per kernel name). Run it alongside the ordinary
    corpus when touching any of these analyses.

    That does not reach a bound computed INSIDE the kernel, which is
    where all six were actually found. For those, retire a width past
    zero (`w = w - 3`, or `i_w0 - 5`) so every draw in the generator's
    range empties the loop. `retire_empty`, `entry_empty` and `ii_kill`
    are the three that exist; copy their shape rather than inventing one.

    The generator used to floor its draws at 1, on the stated grounds
    that "a zero-iteration loop would trivially pass". That is backwards:
    a zero-trip loop is where these bugs live. What passes trivially is a
    draw carrying NO SIGNAL -- every derivative check comparing 0 to 0 --
    and `val_generate_baseline` now rejects those explicitly instead,
    which is what makes `int_lo = 0` usable.

12. **The reverse sweep re-runs integer assignments in forward order.**
    A scalar that the body assigns at two or more sites, an integer array
    element copied to a scalar, and a loop bound that is shared or rewritten
    each need a restore. The re-run keeps only the last write. Before adding a
    shape to the integer-state analyses, run `test/fuzz_int_state.jl` over
    seeds 1 to 300, 1000 to 1125 and 2001 to 2150 with the old and the new
    source (`STADE_SRC=...`). A fuzzer that finds nothing against the old
    source has no teeth.

    `keep_push_pop = false` sizes the stacks from the arguments alone. A loop
    bound that it cannot rebuild must be a generation-time refusal
    (`agen_refuse_unsized`). It must never become an `UndefVarError` in
    `initstacks_*`.

13. **A shared stack is last-in first-out; the pop order is the reverse of the
    push order.** All `:tripcount` sites share one stack. Never take the order
    of pushes from a `Set` or `Dict`: the order is not defined, and the pop
    side must walk the same list in reverse. Sort the list, and pop it
    reversed. A kernel with two reassigned loop bounds in one loop is the
    shape that shows the defect. Run `test/fuzz_int_state.jl` over seeds 3001
    to 3030 after any change to this code.
