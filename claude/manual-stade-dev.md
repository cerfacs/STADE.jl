# A developer's manual to `src/STADE.jl`

This manual is for a developer who will change `src/STADE.jl` and who has
never worked on automatic differentiation before. It assumes you can read
Julia. It assumes nothing about derivatives beyond first-year calculus.

Read Part I if the words *tangent*, *adjoint*, and *tape* are new to you.
Read Part II for the shape of the program. Read Part III to learn how to
read STADE's own output, which is the main debugging tool. Part IV walks
each pipeline stage. Part V is a glossary of every domain-specific term
the source code uses. Part VI covers the build and the test discipline.

Line numbers refer to `src/STADE.jl` at the revision this manual
documents. They will drift. The `# ==== prefix_* ====` banners will not.

---

## Table of contents

- [Part I. Automatic differentiation from zero](#part-i-automatic-differentiation-from-zero)
- [Part II. What STADE is](#part-ii-what-stade-is)
- [Part III. Reading generated code](#part-iii-reading-generated-code)
- [Part IV. The pipeline, stage by stage](#part-iv-the-pipeline-stage-by-stage)
- [Part V. Glossary](#part-v-glossary)
- [Part VI. Working on STADE](#part-vi-working-on-stade)

---

# Part I. Automatic differentiation from zero

## I.1 The problem

A numerical kernel is a function. It reads some numbers and writes some
numbers. Here is one:

```julia
function affine_loss(loss, u, a, b, v, i_n)
    for i_x = 1:i_n
        v[i_x] = a[i_x] * u[i_x] + b[i_x]
    end
    for i_x2 = 1:i_n
        loss[1] = loss[1] + v[i_x2] ^ 2
    end
end
```

Mathematically this is a function `f`. It maps the inputs `u`, `a`, `b`
to the outputs `v` and `loss`. Many applications need the derivatives of
`f`. Gradient-based optimization needs them. Sensitivity analysis needs
them. Data assimilation needs them. Neural network training needs them.

You could compute a derivative by hand and write a second kernel. That is
slow work and it goes stale every time the first kernel changes.

You could use finite differences. Evaluate `f(x + h)`, evaluate
`f(x - h)`, and divide the difference by `2h`. This is easy but it has two
defects. It costs one full evaluation of `f` per input direction, and it
is only accurate to about 8 significant digits at best.

Automatic differentiation (AD) is the third option. An AD tool reads the
kernel and produces a second program. The second program computes exact
derivatives, up to floating-point rounding. STADE is such a tool.

## I.2 A program is a chain of elementary operations

The key insight of AD is small. Every kernel decomposes into elementary
operations. Each elementary operation has a known derivative. The chain
rule composes them.

Take one line of the kernel above:

```julia
v[i_x] = a[i_x] * u[i_x] + b[i_x]
```

This is a multiply followed by an add. The derivative of `x * y` with
respect to `x` is `y`. The derivative with respect to `y` is `x`. The
derivative of `x + y` is `1` with respect to each argument. These are the
**local partial derivatives**. STADE keeps a table of them, one entry per
allowed operator. The table is in the `der_*` section.

Nothing about AD is more complicated than that. Everything else is
bookkeeping. The bookkeeping is what fills 8600 lines.

## I.3 Two directions

The chain rule composes in two orders. Both give correct answers. They
cost different amounts, and they need different amounts of memory.

### Forward mode, also called tangent mode

Pick one input direction. Call it `Xd`. Push it through the program in
the same order the program runs. Each variable gains a companion called
its **shadow**, holding that variable's derivative along the chosen
direction. STADE names the shadow of `u` as `ud`.

For the line above, the tangent line is:

```julia
vd[i_x] = (u[i_x] * ad[i_x] + a[i_x] * ud[i_x]) + bd[i_x]
```

Read it as the product rule, then the sum rule. The shadow line is placed
**before** the primal line, so it reads pre-statement values.

One forward pass gives you `J * Xd`, one column-combination of the
Jacobian. Getting a full gradient of a scalar loss with respect to `n`
inputs costs `n` forward passes. Forward mode is cheap when the number of
inputs is small.

### Reverse mode, also called adjoint mode

Pick one output direction. Call it `Yb`. Push it through the program in
**reverse** order. Each variable gains a shadow holding the sensitivity of
the seeded output to that variable. STADE names the adjoint shadow of `u`
as `ub`.

The reverse of the same line is:

```julia
ab[i_x] = ab[i_x] + u[i_x] * vb[i_x]
ub[i_x] = ub[i_x] + a[i_x] * vb[i_x]
bb[i_x] = bb[i_x] + vb[i_x]
vb[i_x] = 0.0
```

Read it as follows. The sensitivity that arrived at `v` is `vb`. Each
input of the statement receives `vb` multiplied by that input's local
partial. The contributions accumulate with `+=` because one variable can
feed many later statements. The last line clears `vb`, because `v`'s own
sensitivity is now fully distributed and the slot must be clean before an
earlier statement writes into it.

One reverse pass gives you `J' * Yb`. For a scalar loss, one reverse pass
gives the **whole gradient**, whatever the number of inputs. This is why
reverse mode dominates in machine learning and in large inverse problems.

### The cost of reverse mode

Reverse mode is not free. It runs backwards, so it needs values the
forward run has already overwritten. Consider:

```julia
for i_x = 2:i_n
    u[i_x] = c * u[i_x - 1]
end
```

Each iteration overwrites `u[i_x]`. The reverse sweep needs the value that
`u[i_x]` held **before** the write, for every iteration. That value is
gone.

The fix is to save it. Classical AD tools save values on a stack, often
called a **tape**. STADE does the same, and calls the saved values
**snapshots**. The generated code pushes before the write and pops during
the reverse sweep:

```julia
for i_x = 2:i_n
    push!(u_stack, u[i_x])       # forward sweep, saves the old value
    u[i_x] = c * u[i_x - 1]
end
# ... other forward code ...
for i_x = i_n:-1:2               # backward sweep, note the reversed range
    u[i_x] = pop!(u_stack)       # restore before differentiating
    cb = cb + u[i_x - 1] * ub[i_x]
    ub[i_x - 1] = ub[i_x - 1] + c * ub[i_x]
    ub[i_x] = 0.0
end
```

An adjoint program therefore has two halves. The **forward sweep** replays
the original computation and pushes snapshots. The **backward sweep**
runs the statements in reverse, pops snapshots, and accumulates
derivatives. Both halves live in one generated function.

Memory is now the central engineering problem of reverse-mode AD. Saving
every value is always correct and often too expensive. Most of STADE's
complexity exists to save less. Two analyses do this work, and both are
described in Part IV.

## I.4 Second derivatives

A Hessian-vector product (HVP) is `H * v`, where `H` is the matrix of
second derivatives. You rarely want the full Hessian, because it has `n^2`
entries. You often want its action on a vector, because Newton-type
optimizers and uncertainty analyses need exactly that.

STADE computes an HVP by **forward-over-reverse**. It takes the adjoint
program, which computes the gradient, and applies forward mode to it. The
derivative of the gradient in direction `v` is `H * v`.

This composes cleanly because reverse-mode output is straight-line replay
code. It has no data-dependent recursion left to confuse a second pass.
The `hvp_*` stage therefore walks the already-generated adjoint code
directly, and does not repeat the earlier analyses.

## I.5 Why source transformation

There are two families of AD implementation.

**Operator overloading** replaces `Float64` with a custom number type that
records operations while the program runs. This is easy to build and works
on almost any code. The derivative program exists only at run time. You
cannot read it, and you usually cannot run it without the AD library.

**Source transformation** reads the source code and writes new source
code. This is harder to build, and it works only on a restricted subset of
the language. In exchange you get a plain source file.

STADE is a source transformation tool. The three motivations are in the
project README. The output is auditable, because it is Julia you can read.
The output is reproducible, because it runs with no dependency on STADE.
The output is portable to GPUs, because a source-level loop can be turned
into a device kernel by a further source-level pass.

The price is the restricted input language. That restriction is a real
contract, and it is documented separately in `skill-stade`. A kernel that
breaks it gets a parse error rather than a wrong derivative.

---

# Part II. What STADE is

## II.1 The input contract in one page

STADE accepts a narrow subset of Julia. The full rule list lives in
`skill-stade`. The rules that shape STADE's own design are these.

- Every variable has one of four shapes. They are `Float64`, `Int64`,
  `Array{Float64}`, and `Array{Int64}`. There are no Bools, tuples,
  strings, structs, or ranges in variables.
- A kernel never allocates an array. Every array comes from the caller.
  A scalar result travels in a length-1 array.
- Arguments are positional. Keyword arguments are refused.
- Indirect indexing (`a[b[i]]`) is refused. Read the index into a scalar
  first.
- Broadcasting is refused. Write the loop.
- Only whitelisted intrinsics may be called. The list is the 27 keys of
  `der_table()`.
- Integer division is written `div(a, b)` and nothing else.
- `while` is not supported. Only `for`, `if`, and assignment exist.

Type annotations are permitted and inert. STADE infers each shape from
usage and drops the annotation.

## II.2 The four outputs

For a kernel named `foo`, STADE can generate:

| Output | Function name | Meaning |
|---|---|---|
| Primal | `foo` | The original kernel, copied into the output file |
| Tangent | `foo_d` | `J * Xd`, forward mode |
| Adjoint | `foo_b` | `J' * Yb`, reverse mode |
| HVP | `foo_hv` | `H * v`, forward-over-reverse |

An adjoint or an HVP also comes with a companion `initstacks_foo_b`. That
function allocates the snapshot storage and returns it. The caller calls
it once and passes the result into `foo_b`.

A further pass ports any of these to a GPU. The GPU function is named
`foo_b_cuda` and its device kernels are named `cuda_kernel_foo_b_1!` and
so on.

## II.3 The public API

Seven functions are exported.

```julia
stade_tangent_file(in_path, out_path; keep_push_pop=true, fuse_ii_loops=false)
stade_adjoint_file(in_path, out_path; keep_push_pop=true, fuse_ii_loops=false)
stade_hvp_file(in_path, out_path;     keep_push_pop=true, fuse_ii_loops=false)

stade_cuda_file(in_path, out_path;   precision=nothing, reduction_threshold=32768, warp_atomics=true, sync_free_reduce=true, reduce_block=true, hoist_atomics=true, gather_stencil=true, shared_private=true, coarsen=1, coarsen_min=256, coarsen_fill=65536, coarsen_occ=0.6, inbounds=true, dead_scalars=true, split_reduce=16, split_min_inner=256, split_max_out=32768, fresh_gradient=false, fresh_check=false)
stade_amdgpu_file(in_path, out_path; precision=nothing, reduction_threshold=32768)
stade_metal_file(in_path, out_path;  precision=nothing, reduction_threshold=32768)
stade_jacc_file(in_path, out_path;   precision=nothing, reduction_threshold=32768, hoist_atomics=true, gather_stencil=true, inbounds=true, dead_scalars=true, merge_accum=true, split_reduce=16, split_fallback=8, split_min_inner=256, split_max_out=32768, split_coalesce=true, warp_atomics=true, jacc_async=false)
```

Each `_file` function has an `Expr`-in, `Expr`-out sibling without the
suffix. The `_file` wrappers are the only code allowed to touch
the filesystem, through the `io_*` stage.

The differentiation entry points take **exactly two** flags. Do not add a
third without a strong argument. Both flags are explained in Part IV.
`stade_adjoint` alone also takes `primal_outputs::Bool = true` (v0.4.57), a
deliberate exception: it changes which outputs the adjoint produces, not how
it differentiates.

Two further public functions are not differentiation entry points and take
no flag: `stade_freeze_names(expr, tag)` and
`stade_freeze_names_file(in_path, out_path, tag)`. They rename the names of
STADE output so that the output can go back into STADE (see "Name guards"
in IV.3).

## II.4 The pipeline

Data flows through eighteen stages. Each stage has a name prefix. The
prefix is the whole namespacing mechanism, because the file has no
submodules.

```
  .jl file
     |  io_          read the file, find the function definitions
     v
  raw Expr
     |  inl_         splice callee bodies into callers (multi-kernel only)
     v
  flat Expr
     |  parse_       validate and convert to (sig, body)
     |  shape_       infer every variable's kind
     v
  kernel = (sig, body)
     |  norm_        insert dead loop-entry resets
     |  act_         which variables carry a derivative
     |  snap_        which writes need a snapshot
     |  ii_          which loops can skip snapshots entirely
     |  der_         local partial derivative rules
     |  lin_         build the derivative tree per statement
     v
  analyses
     |  tgen_        forward-mode codegen
     |  agen_        reverse-mode codegen + initstacks_
     |  hvp_         forward-over-reverse codegen
     |  emit_        shared Expr builders used by all three
     v
  generated Expr
     |  cgen_        CUDA / AMDGPU / Metal port
     |  jgen_        JACC port
     v
     |  val_         correctness oracles
     |  io_          write the file
     v
  .jl file
```

Two prefixes do not appear in the diagram. `stade_` is the public API that
wires the rest together. `norm_` is a small normalization pass called
from `stade_adjoint` and `stade_hvp` before analysis begins.

## II.5 The frozen data shapes

STADE uses no `struct` and no `@enum`. Records are plain `NamedTuple`s
with a fixed key set. Changing a key is a breaking change for every stage
that touches it. The shapes are declared in the file header, at lines
69 to 107.

```julia
kernel        :: (sig, body)
kernel_sig    :: (name::Symbol, args::Vector{Symbol},
                  kinds::Dict{Symbol,Symbol},
                  independents::Vector{Symbol}, dependents::Vector{Symbol})
statement     :: (kind=:assign, lhs, rhs)
               | (kind=:for, var, lo, hi, step, body)
               | (kind=:if, cond, then, els)
statement_list:: Vector{NamedTuple}
active_map    :: Dict{Symbol,Bool}
snapshot_site :: (kind=:value|:array|:branch|:tripcount, array::Symbol, at::Int)
snapshot_plan :: Vector{snapshot_site}
lin_node      :: (kind=:leaf|:op, expr, op, args, children, partials, active)
der_rule_pair :: (tangent::Function, adjoint::Function)
cuda_plan     :: (host::Expr, kernels::Vector{Expr})
cgen_kernel   :: (name, args, body, ret)
ii_plan       :: Dict{site_key => :independent|:reduction|:mixed|:recompute}
```

Expressions inside these records are raw Julia `Expr`, `Symbol`, and
`Number`. STADE has no custom AST type. Everything a stage builds is
something `Base.string` can print back as valid Julia.

`independents` and `dependents` are derived by `parse_infer_indep_dep`.
They are every float-kinded argument. A caller never supplies them. The
`parse_override_indep_dep` escape hatch exists for the rare exclusion
case and is not part of the public API.

## II.6 House rules you must follow

These come from `skill-stade-dev`. They are the contract that lets several
people work on separate stages without a merge conflict in the middle of
the analysis code.

1. **One file, top level, no submodules.** The file has one `module STADE`
   wrapper for packaging. It has no other module block. Organize with
   `# ==== prefix_* ====` banners.
2. **No `struct`, no `@enum`, no global `const`.** Lookup tables are built
   fresh inside the function that reads them. `der_table()` builds its
   whole dictionary on every call, on purpose.
3. **Every function name carries its stage prefix.** A cross-prefix name
   collision is a bug. Fix it before you merge.
4. **Only `io_*` touches the filesystem.**
5. **Every stage function is pure**, given its documented inputs, except
   `io_*`. This purity is what lets you build `agen_*` against a
   hand-written fake `snap_plan` output.
6. **A stage consumes documented upstream shapes only.** It does not reach
   into another stage's private helpers.
7. **Comments are one line and sparse.** Put design rationale in comments
   only where the code cannot show it.
8. **No corpus kernel is ever named in `STADE.jl`.**

### The duplicated pairs

Rule 5 forces one surprising pattern. Several analyses exist **twice**,
once under `snap_` and once under `agen_`. `snap_value_needed_sites` and
`agen_value_needed_sites` are one such pair. `snap_ii_plan` and
`agen_ii_plan` are another.

The duplication is deliberate. Two independently written implementations
of the same rule catch each other's mistakes. `stade_site_level_tbr_check`
and `stade_ii_plan_check` assert exact equality between the two copies on
every call.

If the two disagree, you made a one-sided edit. Fix both. Do not relax the
assertion. Edit a duplicated pair identically or not at all.

---

# Part III. Reading generated code

The fastest way to understand STADE is to read what it writes. Every
example below is real output from the corpus.

## III.1 A tangent

Input:

```julia
function affine_loss(loss, u, a, b, v, i_n)
    for i_x = 1:i_n
        v[i_x] = a[i_x] * u[i_x] + b[i_x]
    end
    for i_x2 = 1:i_n
        loss[1] = loss[1] + v[i_x2] ^ 2
    end
end
```

Output of `stade_tangent_file`:

```julia
function affine_loss_d(loss, lossd, u, ud, a, ad, b, bd, v, vd, i_n)
    for i_x = 1:i_n
        vd[i_x] = (u[i_x] * ad[i_x] + a[i_x] * ud[i_x]) + bd[i_x]
        v[i_x] = a[i_x] * u[i_x] + b[i_x]
    end
    for i_x2 = 1:i_n
        lossd[1] = lossd[1] + (2 * v[i_x2]) * vd[i_x2]
        loss[1] = loss[1] + v[i_x2] ^ 2
    end
    return nothing
end
```

Observations to carry with you:

- Each float argument gained a shadow argument right after it. `i_n` is
  `Int64`, so it gained nothing.
- The loop structure is untouched. Forward mode never reverses anything.
- The shadow line precedes its primal line. A tangent never needs the new
  value of its own left-hand side, so reading pre-statement values is
  always safe.
- There is no stack anywhere. Forward mode needs no memory, which is why
  both flags are no-ops for `stade_tangent`.

## III.2 An adjoint with no stack

```julia
function affine_loss_b(loss, lossb, u, ub, a, ab, b, bb, v, vb, i_n)
    for i_x = 1:i_n                       # --- forward sweep ---
        v[i_x] = a[i_x] * u[i_x] + b[i_x]
    end
    for i_x2 = 1:i_n
        loss[1] = loss[1] + v[i_x2] ^ 2
    end
    for i_x2 = i_n:-1:1                   # --- backward sweep ---
        vb[i_x2] = vb[i_x2] + (2 * v[i_x2]) * lossb[1]
    end
    for i_x = i_n:-1:1
        ab[i_x] = ab[i_x] + u[i_x] * vb[i_x]
        ub[i_x] = ub[i_x] + a[i_x] * vb[i_x]
        bb[i_x] = bb[i_x] + vb[i_x]
        vb[i_x] = 0.0
    end
    return nothing
end
```

Observations:

- The two halves are visible. The forward sweep replays the primal exactly.
  The backward sweep comes after it.
- Statement order reverses. Loop **direction** reverses too, from `1:i_n`
  to `i_n:-1:1`.
- Every adjoint update accumulates with `+`. The variable's own slot is
  cleared once its sensitivity is fully distributed. That is the
  `vb[i_x] = 0.0` line.
- No snapshot was needed here. `v[i_x]` is written once, from a linear
  expression, and never read before its write inside a sequential loop.
  The snapshot analysis proved that and emitted nothing.

## III.3 An adjoint that needs a stack

```julia
function geomrecur(loss, u, c, i_n)
    for i_x = 2:i_n
        u[i_x] = c * u[i_x - 1]        # value-carrying recurrence
    end
    for i_x = 1:i_n
        loss[1] = loss[1] + u[i_x] ^ 2
    end
end
```

Output with `keep_push_pop = true`:

```julia
function initstacks_geomrecur_b()
    u_stack = Vector{Float64}()
    return u_stack
end

function geomrecur_b(loss, lossb, u, ub, c, cb, i_n, u_stack)
    for i_x = 2:i_n
        push!(u_stack, u[i_x])
        u[i_x] = c * u[i_x - 1]
    end
    for i_x = 1:i_n
        loss[1] = loss[1] + u[i_x] ^ 2
    end
    for i_x = i_n:-1:1
        ub[i_x] = ub[i_x] + (2 * u[i_x]) * lossb[1]
    end
    for i_x = i_n:-1:2
        u[i_x] = pop!(u_stack)
        cb = cb + u[i_x - 1] * ub[i_x]
        ub[i_x - 1] = ub[i_x - 1] + c * ub[i_x]
        ub[i_x] = 0.0
    end
    return cb
end
```

The recurrence forced a snapshot. `u[i_x]` is read at `i_x - 1` by the
next iteration, so the reverse sweep must restore each element before it
differentiates the write.

Note the return value. `c` is a scalar float argument, so its adjoint `cb`
cannot escape through mutation. It escapes through `return`. Array
adjoints mutate in place and need no return.

## III.4 The same adjoint without `push!`

Now with `keep_push_pop = false`:

```julia
function initstacks_geomrecur_b(i_n)
    u_stack = Vector{Float64}(undef, max(0, div(i_n - 2, 1) + 1))
    return u_stack
end

function geomrecur_b(loss, lossb, u, ub, c, cb, i_n, u_stack)
    for i_x = 2:i_n
        u_stack[(i_x - 2) + 1] = u[i_x]
        u[i_x] = c * u[i_x - 1]
    end
    ...
    for i_x = i_n:-1:2
        u[i_x] = u_stack[(i_x - 2) + 1]
        ...
    end
    return cb
end
```

Two things changed. `initstacks_` now takes `i_n` and pre-sizes the
vector. Every `push!` became an indexed write, and every `pop!` became an
indexed read, at a **closed-form position** derived from the loop nest.

This matters for one reason. A shared stack pointer has no meaning once a
loop runs across GPU threads. A running counter is no substitute, because
a kernel launch guarantees no visit order. Only a closed-form,
thread-local index survives parallel execution. `keep_push_pop = false` is
therefore the only GPU-portable mode.

## III.5 A branch snapshot

```julia
function branchsel(loss, x, y)
    if x > y
        loss[1] = x ^ 2 - y
    else
        loss[1] = y ^ 2 - x
    end
end
```

```julia
function branchsel_b(loss, lossb, x, xb, y, yb, branch_stack)
    if x > y
        push!(branch_stack, 1)
        loss[1] = x ^ 2 - y
    else
        push!(branch_stack, 0)
        loss[1] = y ^ 2 - x
    end
    __branch = pop!(branch_stack)
    if __branch == 1
        xb = xb + (2x) * lossb[1]
        yb = yb + -(lossb[1])
        lossb[1] = 0.0
    else
        yb = yb + (2y) * lossb[1]
        xb = xb + -(lossb[1])
        lossb[1] = 0.0
    end
    return (xb, yb)
end
```

The backward sweep must take the same branch the forward sweep took. It
cannot re-evaluate `x > y`, because the reverse sweep may already have
disturbed `x` or `y`. So the forward sweep records the branch taken as an
integer flag, and the backward sweep replays the recorded choice. Every
`if` gets one of these. That is the `:branch` snapshot kind.

## III.6 A trip-count snapshot

```julia
cur = n
for i_l = 1:levels
    for i = 1:cur
        ...
    end
    cur = div(cur + 1, 2)     # the bound shrinks each pass
end
```

The inner loop's bound changes on every outer pass. The backward sweep
must run each inner loop with the bound that pass actually used, not with
whatever `cur` holds at the end. So the forward sweep pushes `cur` before
entering, and the backward sweep pops it. That is the `:tripcount`
snapshot kind.

## III.7 Loop fusion under `fuse_ii_loops`

Take a loop whose local scalar is needed for its derivative:

```julia
function fuse_demo(loss, u, i_n)
    for i_x = 1:i_n
        s = u[i_x] * u[i_x]
        loss[1] = loss[1] + s * s
    end
end
```

With `fuse_ii_loops = false`:

```julia
function fuse_demo_b(loss, lossb, u, ub, i_n, s_stack)
    s = 0.0
    sb = 0.0
    for i_x = 1:i_n
        push!(s_stack, s)
        s = u[i_x] * u[i_x]
        loss[1] = loss[1] + s * s
    end
    push!(s_stack, s)
    s = pop!(s_stack)
    for i_x = i_n:-1:1
        sb = sb + s * lossb[1]
        sb = sb + s * lossb[1]
        s = pop!(s_stack)
        ub[i_x] = ub[i_x] + u[i_x] * sb
        ub[i_x] = ub[i_x] + u[i_x] * sb
        sb = 0.0
    end
    return nothing
end
```

With `fuse_ii_loops = true`:

```julia
function fuse_demo_b(loss, lossb, u, ub, i_n)
    s = 0.0
    sb = 0.0
    for i_x = 1:i_n
        s = u[i_x] * u[i_x]
        loss[1] = loss[1] + s * s
        sb = sb + s * lossb[1]
        sb = sb + s * lossb[1]
        ub[i_x] = ub[i_x] + u[i_x] * sb
        ub[i_x] = ub[i_x] + u[i_x] * sb
        sb = 0.0
    end
    return nothing
end
```

The stack disappeared. So did `initstacks_`'s allocation and the
`s_stack` argument. The iterations of this loop do not interact, so the
derivative of iteration `i` can run inside iteration `i` while `s` still
holds the right value. There is nothing to remember and nothing to
reverse.

This is the entire point of `fuse_ii_loops`. It is named after Tapenade's
`$AD II-LOOP` directive, where the user asserts that a loop is
iteration-independent. STADE **proves** it instead. That caps coverage at
what the analysis can prove, and the trade is deliberate.

## III.8 A GPU port

`stade_cuda_file` applied to the adjoint of `affine_loss` gives:

```julia
function cuda_kernel_affine_loss_b_4!(a, ab, bb, i_n, u, ub, vb)
    __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
    if __tid > div(1 - i_n, -1) + 1
        return nothing
    end
    i_x = i_n + (__tid - 1) * -1
    ab[i_x] = ab[i_x] + u[i_x] * vb[i_x]
    ub[i_x] = ub[i_x] + a[i_x] * vb[i_x]
    bb[i_x] = bb[i_x] + vb[i_x]
    vb[i_x] = 0.0
    return nothing
end

function affine_loss_b_cuda(loss, lossb, u, ub, a, ab, b, bb, v, vb, i_n)
    nthread_per_block = 256
    @cuda threads = nthread_per_block blocks = ... cuda_kernel_affine_loss_b_1!(a, b, i_n, u, v)
    ...
end
```

Each loop that the analysis proves parallel becomes one device kernel plus
one launch. The loop variable is recovered from the thread index. The
bounds check makes out-of-range threads return early.

One loop in the same file got different treatment:

```julia
function cuda_kernel_affine_loss_b_2!(i_n, loss, v)
    ...
    CUDA.@atomic loss[1] += v[i_x2] ^ 2
    return nothing
end
```

`loss[1]` has an index that does not depend on the thread variable. Every
thread writes the same slot. That is a race. The write is an accumulation,
so an atomic add fixes it. If the write had been a plain replacement,
`cgen_device_assign` would raise an error instead, because no atomic can
fix a replacement race.

Note that the GPU stage is **not** a derivative stage. It is a loop-nest
transform. It ingests already-generated code and knows nothing about
derivatives.
---

# Part IV. The pipeline, stage by stage

Each subsection below states what the stage consumes, what it produces,
and what a new contributor most often gets wrong there.

## IV.1 `io_*` — file access

**Consumes** a path. **Produces** `Expr` values, or writes a file.

This is the only stage allowed to touch the filesystem. Every other stage
works on `Expr` in memory. That separation is what makes the rest of the
pipeline testable without temporary directories.

`io_read_kernel` expects exactly one `function ... end` in the file and
errors otherwise. `io_read_kernel_corpus` reads many and keys them by
name. `io_read_kernel_bundle` reads many and keeps file order, for a
generated file that holds `initstacks_foo_b`, `foo_b`, and a copy of
`foo` together.

`io_write_kernel_file` writes the generated definitions and then appends
the primal. That is why every generated file ends with the original
kernel. The file runs on its own, with no dependency on STADE.

## IV.2 `inl_*` — inlining

**Consumes** `Dict{Symbol,Expr}` of raw kernel definitions.
**Produces** the same dictionary with every call spliced away.

This is the only stage that runs **before** `parse_kernel`, so it works on
raw `Expr` and not on the frozen statement shape.

A call is a bare `callee_name(args...)` statement with symbol-only
arguments. `inl_build_call_graph` finds them, `inl_topo_sort` orders them,
and `inl_inline_body` splices each callee body into its call sites. A call
cycle is a hard error.

The **root kernel** is the one no other kernel calls. That is the kernel
the public API differentiates.

Local variables of a callee are renamed per call site by
`inl_rename_map`, so two call sites cannot collide. The new name is the old
name, `_`, the callee name, `_c` and the call-site number. `inl_inline_body`
carries a `taken` set: every name of the caller and every name an earlier
call site produced. A new name that is taken gets one more `_`. Before v0.9.0
there was no such set: a caller variable named like a renamed local was
overwritten by the callee, the inlined kernel computed something else than the
source, and no oracle noticed, because every oracle checks the inlined kernel.
A name that is not taken is not changed, so the output of every kernel
without a clash is the same as before. After this stage, a
multi-kernel corpus looks exactly like a single flat kernel, and no later
stage needs to know that calls ever existed.

## IV.3 `parse_*` — validation and conversion

**Consumes** one raw `Expr`. **Produces** `kernel = (sig, body)`.

This stage enforces the input contract. Every rejection is a loud error
with a message naming the rule. Keyword arguments, stored comparisons,
indirect indexing, broadcasting, `÷`, `fld`, `Int(...)` conversions, and
any call outside the intrinsic whitelist all fail here.

`parse_desugar_compound` turns `+=`, `-=`, `*=`, `/=`, and `^=` into plain
assignments before anything else sees them. `÷=`, `%=`, `\=`, and `.=` are
not covered and remain errors.

A `for` header of the plain `lo:hi` form parses with `step` set to the
literal `1`. The `step` field always exists, so no consumer decides
whether to look for it.

`parse_infer_indep_dep` derives independents and dependents. They are
every float-kinded argument, and nothing else. Never add a public flag
that asks a caller for them.

### Name guards (v0.9.0)

STADE builds names, and a name that the user wrote can be equal to one of
them. Three mechanisms cover this.

**Shadow names.** The shadow of a float variable `v` is `v` plus `b`, `d`
or `bd`. `parse_check_shadow_names` runs inside `parse_kernel`. It refuses a
float variable whose name is the shadow of another float variable. The
message names both variables. The shadow suffix rule is a frozen data shape:
the guard refuses the clash and never renames.

**Reserved names.** STADE builds names that start with `__`: `__cse_N`,
`__icse_N`, `__hcse_N`, `__ihcse_N`, `__oldb_N`, `__bnd_N`, `__inl_...`, and
the GPU names (`__tid`, `__jacc_i`, `__ct_*` and others). Each generator
numbers its names from 0, and the common-subexpression pass finds its
own temporaries by prefix (`emit_cse_is_temp`, `emit_cse_prune`,
`emit_cse_renumber`, `hvp_register_temp_shadows!`). A source variable with
such a name is taken for a temporary. Measured before the guard: `__cse_0`
and `__oldb_0` gave a wrong derivative with no message, and `__icse_0`,
`__hcse_0` and `__ihcse_0` gave an undefined-variable error at run time.
`parse_check_reserved_names(expr)` refuses every name that starts with `__`.
The one exception is the form `__inl_<callee>_<site>_<i>` that the
inliner builds, because the `_file` functions inline first and pass the
inlined kernel on. When the kernel that holds such a temporary is inlined in
turn, `inl_rename_map` renames the temporary like any other local. It gets
`_<callee>_c<site>` (and one more `_` for each name that was taken), one
suffix for each level of nesting. The exception covers that form too
(`__inl_inner_1_3_middle_c1`). Before v0.10.1 it did not, and a call with an
expression or literal argument inside a nested kernel was refused with a
message about a name that the user did not write. The rule is one prefix,
not a list, so a new family needs no change.

The check is **not** in `parse_kernel`. The GPU stages and the validators read
STADE's own output through `parse_kernel`, and that output holds these names
by construction. The check runs on the kernel as the caller wrote it, at the
entry of `stade_tangent`, `stade_adjoint`, `stade_hvp`, and at the two
internal sinks that the validators use (`agen_adjoint_unrolled`,
`agen_hvp_unrolled`) and in `val_generate_baseline`. A new generator entry
that takes a source kernel must call it.

**Feeding STADE output back in.** The output of one pass holds both kinds of
clash: temporaries from the first pass, and shadow names (`b1` and `b1d`).
`stade_freeze_names(expr, tag)` renames exactly those names. A renamed name is
the old name without its leading `_`, then `_` and the tag: `__cse_0` becomes
`cse_0_p1` and `b1d` becomes `b1d_p1` for the tag `p1`. The tag must end in a
digit, so that no new name can be the shadow of another. Arguments are
renamed and keep their position. The function name is not renamed. A kernel
without a clash comes back unchanged. The function returns the new function
and the map from old names to new names. Use a new tag for each pass.

```julia
t1  = stade_tangent(primal)
fr  = stade_freeze_names(t1, "p1")      # fr.expr, fr.renames
t2  = stade_tangent(fr.expr)            # u_xx from u_x
```

Tests: `test/validate_reserved_names.jl` (the guard and the inliner),
`test/validate_freeze_names.jl` (the helper), `test/validate_nested_names.jl`
(a tangent of a tangent against finite differences, and the four oracles on
both frozen kernels). Each has sabotage cases. The nested test reproduces the
old failure when the freeze is sabotaged: u_xx is wrong by a factor of one.

## IV.4 `shape_*` — kind inference

**Consumes** `sig` and `body`. **Produces** `kinds::Dict{Symbol,Symbol}`.

Every variable gets one of four kinds: `:scalar_float`, `:scalar_int`,
`:array_float`, `:array_int`.

Kinds come from **usage**, never from a type annotation. A declared
`::Float64` is stripped and discarded. Two questions decide the kind.

- Is the variable ever indexed? If yes it is an array.
- Is there evidence of integer use? A loop variable, a range bound, a
  `div` argument, a subscript, or a comparison all count as evidence.

Anything not provably `Int64` defaults to `Float64`. Integer evidence
propagates through int-preserving operators, and the propagation loop runs
to a fixed point, capped at 8 passes.

This is why `skill-stade` insists on `div(a, b)`. A literal `div` call is
one of the signals shape inference reads. The other spellings never reach
this stage, because `parse_*` refuses them first.

## IV.5 `der_*` — the derivative rule table

**Consumes** an operator symbol and its arguments. **Produces** local
partial derivatives, and from them a tangent or an adjoint contribution.

`der_table()` maps 27 operators to a `(tangent, adjoint)` pair. It is
rebuilt on every call, because house rule 2 forbids a global constant.

The real content is `der_partials`. For each operator it returns one
partial derivative per argument. Everything else is generic:

- `der_tangent_generic` computes `sum_i partials[i] * dargs[i]`.
- `der_adjoint_generic` returns one contribution per argument, for
  `agen_*` to accumulate.

Both drop zero terms and simplify multiplication by one, so the generated
source stays readable. That simplification is not an optimization for
speed. It is what keeps the output auditable.

To add an operator you write `der_partials_<name>`, add a two-line
tangent/adjoint pair, add the table entry, and add the symbol to
`parse_intrinsic_whitelist`. All four steps are required.

## IV.6 `act_*` — activity analysis

**Consumes** `kernel`. **Produces** `active_map::Dict{Symbol,Bool}`.

A variable is **active** when its value depends on an independent input.
An inactive variable has no derivative to carry, so no shadow line is
generated for it. This is the first and cheapest way STADE avoids emitting
dead code.

The analysis is a forward taint propagation from the independents, swept
to a fixed point. It is whole-variable and monotonic. Once a variable is
active it stays active, even past a later overwrite.

One pass is not enough. A loop can carry taint backwards into its own
earlier statements, so `act_analyze` repeats the pass until nothing
changes, bounded by the variable count plus one.

Integer variables are never active. That fact does real work elsewhere: it
is what excludes loop index variables from the fusion analysis.

## IV.7 `norm_*` — dead loop-entry resets

**Consumes** `kernel`. **Produces** a `kernel` with extra reset statements.

This small pass runs from `stade_adjoint` and `stade_hvp` before analysis.

Consider a scalar assigned only inside a nested block, always written
before anything reads it. Its value from the previous iteration reaches
the top of the block but nothing uses it. The adjoint's pre-write snapshot
still reads that value. To `cgen_use_before_def` the loop then looks
loop-carried, and the loop stays on the host.

`norm_insert_dead_entry_resets` writes `var = 0.0` at the top of the
block. That states the kill explicitly. Suppressing the snapshot instead
does not work, because `cgen_use_before_def` refuses the loop regardless.

`norm_first_touch` decides whether the first touch along **every** path is
a write. A write counts only when it is guaranteed, which means both arms
of an `if`, or a loop whose literal bounds prove at least one iteration.
Anything weaker and the entry value can survive to a later read.

A read here is **any occurrence** of the variable, linear or not. The
question is whether the primal sees the entry value, not whether the
adjoint needs it. `y[i] = s + 1.0` and `y[i] = 0.5 * s` both read `s`. A
`while` proves no write, because its body may not run, and its condition
and body are reads. Until v0.4.27 the test used the value-needed rule
(`agen_var_value_needed!`), which skips linear reads. A carried scalar read
through a sum before a branch that assigns it in both arms then got a
reset at the top of the body, and the primal changed: the adjoint was wrong
by a relative 0.8 in the corpus kernel `lin_carried_sum`, and by 0.3 in
`while_carried_cond` for a `while` condition. Both kernels are in the
corpus now, with sabotage cases in `test/validate_linear_scale.jl`.

## IV.8 `snap_*` — snapshot planning

**Consumes** `kernel` and `active_map`. **Produces**
`snapshot_plan::Vector{snapshot_site}`, and separately a per-site decision
dictionary.

This is the memory analysis. It answers one question per write: does the
reverse sweep need the value this write is about to destroy?

The classical name for this question is **TBR analysis**, short for
to-be-recorded. STADE implements the equivalent.

### The whole-variable layer

`snap_var_value_needed!` walks an expression from the root, threading a
`needed` flag. The flag starts false and stays false through nested linear
calls (`snap_linear_call`), because a partial derivative with no variable
in it never needs its operand's value. A call is linear when it is `+` or
`-`, a product with exactly one operand that is not a literal (`0.25 * x`,
`2.0 * 3.0 * x`), or a quotient with a literal denominator (`x / 4.0`). Any
other call is nonlinear, so `needed` flips true and stays true inside it.

The consequence is worth internalizing. A copy, a sum, or a scaling by a
literal needs nothing saved. A product of two variables (`a * x`, `x * x`),
a quotient by a variable, a power, or a `sin` needs its operands saved. A
product with a scalar coefficient that is a variable stays nonlinear even
when that coefficient is not differentiated. Using the activity map there
would save more, and is not done.

Before v0.4.27 only `+` and `-` were linear. A stencil written
`u[i] + 0.25 * (u[i-1] - 2.0 * u[i] + u[i+1])` therefore marked `u` as
needed, and an in-place time loop over it stored one snapshot per pass for
nothing. The rule exists in three copies that must agree: `snap_linear_call`,
`agen_linear_call` and `ii_linear_call`. `test/validate_linear_scale.jl`
checks the three on the same expressions.

A change to the value-needed rule can move a refusal pin. `idm_refuse_scalar_read`
used `z[i] = s * 3.0`; once a linear use stopped saving `s`, the GPU stage no
longer met the scalar gate and refused the loop on the array alone. The gate was
not weakened, the control kernel stopped reaching it. `idm_refuse_scalar_read_nl`
(`s * s`) keeps a witness, and `validate_offload.jl` pins both. When a pin
breaks, read the report of the kernel before editing the pin, and add a twin
that still reaches the gate.

### The site-level layer

`snap_fwd_walk!` refines the whole-variable answer to a per-write answer.
A write `w` to `var` needs its old value if and only if one of two things
holds. Either `w` self-references `var` nonlinearly, or a nonlinear read
of `var` occurred strictly before `w` in forward order.

Loops need a fixed point here. A read near the bottom of a loop body
precedes a write near the top on every iteration except the first. So
`snap_fwd_walk_loop!` repeats the walk until the seen-set stops growing,
then walks once more to record decisions at the fixed point.

Site-level decisions must be a **subset** of the whole-variable set. They
refine it and never diverge from it. `stade_site_level_tbr_check` asserts
that on every call.

### The four site kinds

| Kind | What it saves | Why |
|---|---|---|
| `:value` | A scalar's pre-write value | The reverse sweep needs the old value |
| `:array` | One array element's pre-write value | Same, for an indexed write |
| `:branch` | An integer flag, 1 or 0 | The reverse sweep must take the same branch |
| `:tripcount` | A loop bound | The reverse sweep must run the same iteration count |

Every `if` gets a `:branch` site. There is no analysis to skip it.

### Sites that need nothing

`snap_plan` emits no site for a write with all three of these properties:
no sequential-loop ancestor, exactly one assignment site, and no
read-before-write. This is the common case, and it is why the
`affine_loss` adjoint in Part III has no stack at all.

`agen_exempt_vars` computes a related set. An **exempt** variable is
value-needed but written once, outside any loop, with no earlier read. It
needs no stack.

### Block-boundary pushes

`snap_boundary_snapshot_vars` handles a different shape. A scalar written
inside a nested block, and read outside it, can be covered by one push at
the block boundary instead of one push per iteration. That collapse
matters for GPU coverage: a per-iteration push inside a loop makes
`cgen_contains_stackop` refuse to split the loop.

`snap_boundary_kill_vars` retires exactly the sites the boundary push
replaces, so the push and its matching pop stay balanced.

The emission walks (`agen_block_boundary_vars` with `ii_plan` and `cross`)
drop two more cases, because their stack would have no reader. A scalar
whose writes the `ii_plan` covers needs no boundary stack, and neither does
a loop-local scalar of the cross-iteration rule below: the head of each
reverse iteration rebuilds it. When this empties a stack,
`agen_finalize_stacks` prunes it. That pass runs when `ii_plan` is set or
when `force` is set, and `force` is set for a cross scalar. The layout walks
(`agen_layout_*`, `agen_tier_b_sizing_walk`) call the function without
those two arguments and so size a superset of the stacks. Never pass them
there: a layout smaller than an emission would index outside its stack.

## IV.9 `lin_*` — linearization

**Consumes** `kernel` and `active_map`. **Produces** `lin_plan`.

A `lin_node` mirrors one primal sub-expression. It is either a `:leaf`, a
variable read or a literal, or an `:op`, a rebuilt call carrying its
`partials` and one child node per argument. Every node carries
`active::Bool`.

An array-element read is a **leaf**. The array's own name carries
activity, and indices are always `Int64` and never differentiated.

`lin_stmt` parallels the frozen statement shape. Only `:assign` gains a
`tree`. The `:for` and `:if` fields mirror the primal exactly, which is
what lets the backward sweep walk `lin_plan` and the primal body in
lockstep.

The same `lin_plan` feeds both codegen directions. Tangent generation
sweeps it one way, adjoint generation the other.

## IV.10 `tgen_*` — tangent codegen

**Consumes** `kernel` and `lin_plan`. **Produces** one `Expr`.

This is the simplest codegen stage, and a good first place to contribute.

One sweep, original order, no stacks. Every active statement gets a shadow
line placed before its primal line, built from current pre-statement
values. The shadow is emitted **even when it collapses to `0.0`**, so a
later active read sees the reset rather than a stale value.

`tgen_shadow` appends `d` to a name. Every float argument gains a shadow
argument right after it.

A reassigned scalar argument's shadow escapes through `return`, because a
scalar cannot mutate in place. `emit_return_scalars` builds that return.

Both public flags are documented no-ops here. Tangent code emits no
`push!` at all, so neither the storage strategy nor the fusion has
anything to apply to. The flags exist so a caller can iterate uniformly
over the three modes.

## IV.11 `agen_*` — adjoint codegen

**Consumes** `kernel`, `lin_plan`, `snapshot_plan`, and optionally a
`layout` and an `ii_plan`. **Produces** `(adjoint, initstacks)`.

This is the largest stage, roughly 1900 lines. It builds two sweeps and
one companion allocator.

### The forward sweep

`agen_forward_body` replays the primal and inserts a push before any write
the snapshot analysis marked. It also pushes branch flags and trip counts.

### The backward sweep

`agen_backward_body` walks `lin_plan` in reverse. For each active
assignment it seeds the left-hand side's shadow and calls
`agen_distribute!`, which recursively pushes `target = target +
contribution` at every active leaf.

Loop direction reverses. `agen_negate_step` builds the reversed header.

A **pure accumulation** is special. In `res[i] = res[i] + aux` the
left-hand side's own slot must not be reset, because its incoming
sensitivity is still needed. `agen_is_pure_accumulation` detects the
shape, and `agen_distribute!`'s `skip_expr` argument suppresses the
self-contribution. Everything else resets the shadow to `0.0` after
distributing.

### Branch scalars and branch flags

A scalar assigned in an `if` arm and read elsewhere gets back its value in one of two places. The ordinary pre-write restore runs at the
`if`'s own reverse position. When the scalar is a **block-boundary** scalar (assigned in a nested `if` or loop of the body), the pop at the
head of the reverse body already gives it the value it had at the end of the body. That is the post-`if` value whenever no later statement
of the block writes it again.

Through 0.4.9 a third mechanism, the **branch-scalar hoist**, popped the branch flag at the head of the reverse body and recomputed the
scalar from its right-hand side in the arm that the flag chose. It had three defects, and it was removed in 0.4.10:

1. The recompute ran after the head-of-body restore and overwrote the restored value. When the right-hand side read an array that the
   sweep rewrites (`left = u[i_j - 1]` in an in-place stencil) it read the array in a later state, and the adjoint was wrong in both
   `keep_push_pop` settings (`inplace_stencil_if`; the tangent and HVP checks did not see it).
2. Under `keep_push_pop = true` it popped a flag that was not on top of the shared stack whenever another `if` or a loop holding an `if`
   followed in the block (`if_scalar_then_if`, `if_scalar_then_loop_if`).
3. A later write to the scalar in the same block made the recompute overwrite that write's value (`if_scalar_rewrite`, fixed in 0.4.6 by a guard).

After the head-of-body restore was given priority, no corpus kernel, no mutated corpus (each loop body wrapped one level deeper, in a
one-trip loop or an always-true `if`) and none of the reduced kernels reached the hoist, so the code was deleted and generated output was
byte-identical on all of them. `if_top_scalar`, `if_top_two` and `if_in_outer_loop` keep the shapes that used to reach it in the corpus.

**Flag order under `keep_push_pop = true`.** The forward sweep pushes an `if`'s flag after the body of the arm, and the backward sweep
pops it before replaying the arm. A flag pushed at the start of the arm sat above the flags of any `if` nested in it, so every `if` inside
an `if` popped the inner flag first (through 0.4.9; `nest_if`, `nest_if_scalar`). Indexed mode addresses every flag by its own site key and
is unaffected.

Push and pop sites are matched by a **structural key** and never by a running counter: the two sweeps visit sites in different orders, and a
device launch guarantees no visit order at all.

`validate_if_nesting.jl` holds all of the above and the captured size terms of Tier A (witnesses in the four flag combinations, the refusal
described under Tier B, four sabotage runs).

### Unsafe integer variables

`agen_unsafe_int_vars` finds `Int64` variables that are evolving state
rather than recomputable values. The set is seeded by **self-reference**,
not by mere multiplicity, so a fresh per-loop variable stays hoistable.
Anything depending on the set joins it. Members are never hoisted or
recomputed. Their loop bounds are already restored through `:tripcount`
sites.

### `initstacks_*`

`agen_init_emit` builds the companion allocator. Under
`keep_push_pop = true` it allocates empty growable vectors and takes no
arguments. Under `keep_push_pop = false` it pre-sizes every vector, and
its signature grows to accept the free variables its size expressions
reference.

The signature grows to the **minimal** set, not to the kernel's full
argument list. Scalars derived in the kernel body, such as `n_d = n * d`,
have their defining assignments hoisted into the allocator's body in
dependency order. The invariant is guarded: `initstacks_*` must have no
free variable outside its own parameter list.

### Post-generation cleanup

`agen_finalize_stacks` prunes any stack with zero remaining references in
the generated body. It checks the actual generated code and never predicts
the outcome ahead of time, because a variable's fusion coverage does not
by itself guarantee its stack became unused.

With `keep_push_pop = false` the pass always runs (`force = !keep_push_pop`, in
the adjoint, the split path and the HVP). It used to run only with fusion on, an
array snapshot or a remat across blocks. A scalar whose pre-write value is
rematerialized (`z = z0; z = z * x` at the top level, with `z0` unchanged) had
its push removed, so `initstacks_*` left its stack out, while the adjoint's
signature kept `z_stack`: the adjoint could not be called. No corpus kernel had
this shape; the fixed-point fuzz found it. `test/validate_stack_signature.jl`
checks every corpus kernel, adjoint and HVP, fusion off and on (1492 functions):
the stacks in the signature are the stacks `initstacks_*` returns. The corpus
kernel `remat_unused_stack` is the witness; the old condition fails it.

### Integer state in the reverse sweep

The reverse sweep re-runs, at the top of its body, every integer assignment that
is not marked unsafe (scalars and integer-array writes), in forward order. A
scalar assigned once per iteration from values that do not change is then correct
at every iteration. Three mechanisms cover what that recompute cannot rebuild.
Each one lives in a `snap_*`/`agen_*` pair that is edited identically.

- `:ivalue` stacks restore an integer scalar at the block boundary (v0.4.18).
- `snap_itbr_arrays`, `snap_itbr_vars` and `agen_unsafe_int_vars` restore an
  integer array that the kernel reads and then writes again, and mark every
  scalar that depends on it unsafe (v0.4.19).
- `:tripcount` sites push a reassigned loop bound before the loop and pop it
  before the reverse loop.

v0.4.21 closed four ways in which a restore was still missing. All four gave a
silent wrong gradient.

1. **A scalar assigned at more than one site of a loop body**
   (`jj = idx[i]; ...; jj = idx[j]`). The recompute keeps the last write, so a
   read before it sees the wrong value. `agen_seed_unsafe_multi_site!` marks such
   a scalar unsafe when a read sits before its last write. The same name in two
   different loops does not count: each loop body is its own scope.
2. **A loop bound that several loops share, or that a loop rewrites.**
   `agen_multisite_bound_vars` and `agen_collect_reassigned_all` widen the
   `reassigned` test, which used to require an assignment inside a loop. A bound
   assigned between two loops at the top level now gets its own `:tripcount` push.
3. **A bound read from an array element** (`for i = 1:cnt[3]`).
   `parse_hoist_array_bounds` rewrites it to a scalar that is assigned just
   before the loop, so it goes through the same sites as any scalar bound.
4. **An integer copy of an array element that is used only as a number**
   (`c = cnt[i]; s += c * x[i]`). `shape_expr_int_status` now returns `:int` for a
   `:ref` to an integer array. Before, `c` stayed float and kept the value of the
   last iteration in the reverse sweep.

Two smaller changes. `agen_propagate_unsafe!` counts the index expressions of an
array left-hand side, so a write at an index that is itself unsafe is not
replayed. `agen_init_derived_stmts` skips a derived scalar that reads an array
the kernel writes, because `initstacks_*` sees the arguments as they are on
entry, not as they are at that point of the kernel.

**`keep_push_pop = false` refuses what it cannot size.** A loop bound that
`initstacks_*` cannot rebuild from the arguments (an array element, a value
derived from a written array, a scalar assigned at several sites) used to give
`UndefVarError` when the allocator ran. `agen_refuse_unsized` now raises a
generation-time error. The text names the free variables and the two ways out:
pass the bound as an integer argument, or use `keep_push_pop = true`.

### The differential fuzzer (`test/fuzz_int_state.jl`)

`julia fuzz_int_state.jl FIRST LAST [OUTDIR]` builds one random integer-state
kernel per seed and checks it against several oracles: the tangent and the
adjoint against central differences, the exact tangent-vs-adjoint dot-product
identity, and `keep_push_pop = false` against `true`. A refusal whose text
contains "must be restored", "no trip count" or "cannot size the stacks" is a
legal answer. The run counts it and never counts it as a pass. A failure writes
`OUTDIR/fail_SEED.jl` with the kernel, the inputs and the verdict of each
oracle. `STADE_SRC=path/to/STADE.jl` runs the fuzzer against another version of
the source.

- Seeds 1 to 999: general shapes.
- Seeds 1000 to 1999: a restricted mode. Every loop has a bound that
  `initstacks_*` can compute, so `keep_push_pop = false` is accepted and runs.
- Seeds 2000 to 2999: integer accumulators, integer-conditioned statements, and
  strided and reversed loops.
- Seeds 3000 and up: ragged range loops (`fz_range_kernel`). The kernel takes
  `rp` (row pointers) and `n`, and each outer iteration runs an inner loop from
  `rp[v]` to `rp[v + 1] - 1`. The loop has two bounds that are reassigned.

The generator pins the type of every integer array (`fz_int_typed`). A literal
that has only array-valued pairs promotes an integer array to `Float64`, and the
finite-difference harness then perturbs it. Such a failure belongs to the
harness, not to STADE.

Against v0.4.19 the fuzzer found six defects, four of them silent wrong gradients
that the corpus and the earlier validators never reached. On the v0.4.21 tree,
600 general seeds, 250 restricted seeds and 300 seeds from 2001 to 2300 gave no
failure. Run the fuzzer after any change to `snap_itbr_*`, `agen_unsafe_int_vars`,
the `:tripcount` sites or `initstacks_*`.

The ragged mode found a seventh defect in v0.4.21 and earlier. All `:tripcount`
sites of one kernel share a single stack, so the push order and the pop order
must be last-in first-out. The code took the bounds from a `Set{Symbol}`, whose
iteration order is not defined, and used the same order for the push and for
the pop. With two reassigned bounds in one loop, the reverse sweep read the
values swapped. The gradient was wrong without any error. `agen_tripcount_bound_vars`
now returns the bounds sorted by name, and the pop side walks them in reverse.
Seeds 3001 to 3030 give 30 failures on v0.4.21 and none on v0.4.22.

### The record/replay split of the adjoint (v0.5.35)

`stade_adjoint_split(expr; independents, dependents)` returns the adjoint as two functions, `NAME_b_fwd` and `NAME_b_bwd`. The forward half re-runs the primal and records the tape. The backward half only reads the tape and runs the reverse sweep. A caller that needs many reverse sweeps at one fixed primal state (the Christianson two-step adjoint of a fixed-point loop) calls the forward half once and the backward half many times. The split is always generated with `keep_push_pop = false`, `fuse_ii_loops = false` and `primal_outputs = true`. Fusion moves adjoint work into the forward sweep, which would give the forward half a reason to read an adjoint. The public flag surface is unchanged. There is no HVP split: the forward sweep of an HVP depends on the direction, so there is nothing to record once.

The result is `(initstacks, forward, backward, carry_init, carry_f, carry_i, restore, consume)`.

- **carry.** A scalar that the forward half assigns and the backward half reads before it assigns it (`agen_split_uev!`, a flow-sensitive upward-exposed-use walk). `initcarry_NAME_b()` makes the two carry vectors `__carry_f` (Float64) and `__carry_i` (Int64). Both halves take them as last arguments. Only Float64 and Int64 scalars are carried; anything else raises an error. The corpus survey gave 350 of 359 kernels with no carry.
- **restore.** The primal arrays that the backward half writes (the reverse sweep rewrites them). A caller that repeats the backward sweep gives each sweep a fresh copy of these arrays.
- **consume.** The host stacks (`Vector` with `push!`/`pop!`) that the backward half pops. A caller copies them before each repeated sweep. Indexed tape arrays are only read, so they need no copy. The multigrid cycle has five of these, and the copies are why its replay gain is 1.6x, not the 2.4x that a hand split gives.
- **guards.** A forward half that mentions an adjoint name raises an error ("reads the adjoint"). A carry that is not a Float64 or Int64 scalar raises an error. A carried name that the primal initialisations do not set gets a zero initialisation at the top of the forward half, so the carry vector never holds an undefined value. The shadow-local initialisations (`agen_local_shadow_inits`) move to the start of the backward half. Common-subexpression elimination runs per half.

**GPU stage (v0.5.36).** The halves go through `stade_jacc` and `stade_gpu` as two functions that share one tape, and the GPU stage sees one function at a time. `cgen_dead_pops` deletes the stores into a stack that nothing in the function reads, which is right for a whole adjoint and wrong for a forward half: its tape is its output, and the backward half then restores zeros. `cgen_split_half` recognises a half by the name that `agen_split_fwd_name` and `agen_split_bwd_name` give it; `cgen_dead_pops` skips a forward half in both stages, and the CUDA stack shrink (`cgen_dead_stack_apply`, dead and compacted stacks) skips either half, because the allocator `initstacks_NAME_b` is shared. A pass that reasons about stack stores inside one function must treat a half as open. The CPU suite cannot see this class (it never calls the GPU stage); `test/validate_adjoint_split_jacc_cpu.jl` runs the JACC text of both halves on the serial stand-in, and `test/validate_adjoint_split_gpu.jl` is the same library for a V100 job (`tools/split36/build_split_gpu.py` in the handoff). A device kernel with a host stack in `consume` has no device form. On the V100 (362 kernels): 357 ok; the three FAIL rows have the same error for the device full adjoint, so they are not the split's. The CUDA code of the halves (v0.5.37): `validate_adjoint_split_gpu.jl` takes an `env` (`sg_jacc_env`, `sg_cuda_env`), `test/validate_adjoint_split_cuda_cpu.jl` runs the whole corpus on the serial CUDA stand-in (360 ok, 66 refused by the full adjoint, 1 host stack, 1 vacuous by design, 1 with no draw), and `tools/split36/build_split_cuda.py` builds the V100 job.

Tests: `test/validate_adjoint_split.jl` (`--sabotage` runs the 11 sabotage cases) and the corpus `test/split-corpus/` (`sp_carry`, `sp_restore`, `sp_branch_off`, `sp_branch_on`). For each kernel the suite checks that the forward and backward halves together equal the full adjoint bit for bit in every argument, stack and returned scalar; that only `consume` stacks change; that every array the backward half changes is in `restore`; and that a second backward sweep with a second seed equals a full adjoint with that seed. Two seeds must give different adjoints, so a vacuous pass is refused. A GPU build of the split is not done.

### The fixed-point reverse of a counted-guard loop (v0.5.37, nested at any depth in v0.5.38, behind `stade_adjoint` and `stade_adjoint_file`, unreleased)

`stade_adjoint_file` differentiates a kernel that has one counted loop with a guard, `for kk = 1:maxit` whose whole body is `if rn > tol ... end` (the form a solver takes when it must stop on a residual and a `while` is not allowed). The unrolled adjoint reverses every forward iteration. At a fixed point every iteration is the same map, so the fixed-point adjoint reverses the **last active iteration** only, and repeats that reverse sweep until the state adjoint stops changing. The forward pass keeps **one slot of tape**, the last active iteration's: a tape position is a function of the loop counter and a stack size a function of the trip count, and both are replaced by the constant 1 (see *the rewrite*). The tape does not grow with the cap `maxit`: measured at the design-note sizes, `fp_array_tanh` (n = 1e6, `maxit` = 1000) 7.45 GiB → 7.6 MiB, `hb_gs1d` (n = 1e5, `maxit` = 1e4) 7.45 GiB → 781 KiB, `ir_mg2d_solve_3` (n1 = 255, `maxit` = 100) 684 MiB → 6.8 MiB, and the scalar-state kernels 40-56 bytes. The sweeps save work only where the reverse contracts faster than the forward (Newton: 2 sweeps for 5 iterations); on the linearly converging corpus kernels the sweeps run were about equal to the forward iterations (Jacobi 293 for 303, Gauss-Seidel 53 for 53, multigrid 18 for 18). What it gives is the derivative of the limit, not of the truncated iteration. `stade_adjoint` applies it by itself, and `stade_adjoint_file` calls `stade_adjoint`: the internal `agen_adjoint_fixedpoint` builds `(initstacks, adjoint, primal_pruned, loop)`, and `agen_fp_adjoint_or_nothing` decides whether to call it. `agen_adjoint_unrolled` is `stade_adjoint` without that choice. It needs `keep_push_pop = false`, `fuse_ii_loops = false` and `primal_outputs = true`. With any other flag, or with a refused loop, STADE prints one `@info` line with the reason and keeps the unrolled adjoint, so the default flags give the v0.5.36 output byte for byte. The validators (`stade_validate_dotprod_file`, `stade_validate_from_baseline`, `stade_validate_gpu_file`) and `val_generate_baseline` use `agen_adjoint_unrolled`: the exact dot-product identity holds only for the unrolled adjoint, the HVP shares the unrolled adjoint's stacks, and a central difference at the baseline's random (loose) tolerance differs from the derivative of the limit (one baseline gave 2.7e-8, the next 0.147). `agen_fp_validator_note` prints one `@info` line when a validator skips the fixed-point reverse.

- **detection** (`agen_fp_detect`, on the source `Expr`). A `for kk = 1:hi` (`hi` a scalar) at any depth of loop and branch nest (`agen_fp_walk_solves!` walks every `for` and `if`), whose body is one `if` with no else. The condition is `rn > tol` or `rn >= tol`: `rn` a Float64 scalar that the body assigns and that is assigned before the loop, `tol` a Float64 scalar or a literal that the body does not assign. The counter `kk` must not appear in the body (an iteration that reads its counter is not the same map each time). State is every array the body writes and every Float64 scalar the body reads before it assigns it and assigns (`agen_split_uev!`). At least one such loop is required; none, or one with no state, raises an error; several are accepted when each passes the refusal rule. Each detected loop carries its enclosing nest (`enclosing`), `inside`/`holds` (another solve loop around it or inside it), `cap_elsewhere` (uses of its cap outside solve headers and bodies) and `stale` (see the entry value, below).
- **whitelist** (`agen_fp_features`, `agen_fp_refusal`). The path applies only to a loop whose features all appear in a validated corpus kernel; every other loop keeps the unrolled reverse with one `@info` line per reason. Refused: a division by a value computed from a reduction (the conjugate-gradient step length), a nest deeper than 4 (v0.8.27: the limit was 2, depth 3 and 4 validated on the CPU, the device stand-ins and a V100), a loop bound that the body assigns (v0.8.26: the one-slot rewrite cut the tier-B prefix tables to one entry while the sizing loop wrote one entry per iteration, BoundsError in `initstacks`; a bound assigned once before the solve loop works), an `if` inside the guard, a literal tolerance, the loop's cap read inside the body (an inner bound that uses it would be sized by the trip-count substitution), a call outside `div`, `mod`, `sin`, `cos`, `tanh`. The nest adds (`agen_fp_nest_reasons`): a solve inside or holding another solve; the cap used outside solve headers; an enclosing loop that is not a plain counted loop; an enclosing loop with independent iterations (`agen_fp_carries`: only provable carried-value evidence accepts it, because the GPU stage offloads an independent loop and a sweep cannot run in a thread); an enclosing bound assigned in the loop, depending on an outer counter, or assigned in an outer loop (ragged nests); the cap or tolerance assigned inside an enclosing loop. The rule names no corpus kernel. A new shape needs a validated corpus kernel before the rule accepts it.
- **the entry value of the state** (`agen_fp_stale`). The reverse of a solve loop leaves its state at the last iteration's value; the unrolled reverse rolls it back to the value the loop found on entry. A statement that reads the state before a solve loop overwrites it, with its value needed by the adjoint of that statement (`agen_fp_need`: a use other than in a sum, a difference, or a product or quotient with inactive factors), would read the wrong value in the reverse. The scan runs each statement list backwards with the set of states a later solve overwrites; a plain assignment to a scalar ends the path for it (the generated adjoint saves the old value there), a self-update (`x = ... x ...`) is exempt, and scalars that an enclosing loop assigns come back at their end-of-iteration value, so only arrays wrap around an iteration. Measured: a nonlinear read before the solve (`ys = x*x`) gave a 15% to 98% error in the scalar case, at the top level too; an array read after the solve and before the next one overwrites it gave 12%. Both are now refused with a reason. The earlier top-level path (v0.5.37) had the same defect.
- **the converged state as tape** (`agen_fp_converged_apply`, called from `stade_adjoint_` after the site-level TBR check, only on the one-slot path). The pre-write save of an array that a solve loop updates in place is dropped when the reverse can start from the converged state: the reverse of the last active iteration then reads the converged field the primal left in the array, and no copy of the last iteration's input is stored (the last-iteration slot of the loop's own array, 3 to 2 state arrays per time step). Conditions, each refused with a reason and sabotage-tested: (1) every read of the array in the guard's top-level statements sees an iterate (the read is in a statement that does not write it, before the first or after the last writing statement; a scratch array written, read, then written is refused); (2) the reverse leaves the array as the loop left it: every write at or after the statement holding the loop, at any depth of enclosing loop, keeps its save (`sites[key] === true` on the final sites, after the remat and asnap passes), and none lies inside a solve body; (3) a solve inside a loop (more than one instance) has an unconditional covering pre-write earlier in the same loop body or in a block of an enclosing `if` that holds the solve (`lchain`; a write under an `if` that the solve is outside of does not count) (same canonical loop bounds and subscripts with the loop variables renamed by depth, free symbols not assigned in that loop body), because a later instance's unsaved writes would otherwise be read back by the earlier one; a solve outside any loop has one instance. The adjoint is evaluated at the converged state and differs from the cap-sized tape by O(sqrt(last residual)) (1e-11 at `tol = 1e-24`, 1e-16 at `1e-30`), so the validator no longer compares bit for bit against `tape = :full` when a loop was converted (`conv > 0`; the bound is 1e-9). The two reductions are alternatives, not additive: dropping the outer `w = u` save as well gives a wrong gradient (`phc_heat_steps`, error 0.137 against the unrolled adjoint and 0.187 against a central difference), because after the first reduction the converged `w` of step t-1 comes back from the outer restore (`w[i1] = w_stack`) of step t, which is that save. The conversion is a site decision, so `snap_plan` and the layout drop the stack, its size and its restores without further code. `snap_sites` and `agen_sites` have the same edit; `agen_site_key` is `objectid`-based, so the keys must come from the kernel object that `stade_adjoint_` holds.
- **the rewrite** (`agen_fp_rewrite_one_slot`, on the generated adjoint; `tape = :full` keeps the earlier two-reverse form `agen_fp_rewrite` as the bit-identical reference for tests). The generated forward loop is `for kk = 1:hi; if rn > tol; <branch-flag store>; body; tape pushes; else <flag store 0> end; post-guard tape writes end`. `agen_fp_one_slot_forward` turns it into `for kk = 1:hi; if rn > tol; body; tape writes; __fp_last = kk; end; end`: the flag stores and the writes after the guard are gone, so an iteration after the guard closed writes nothing and cannot overwrite the last active iteration's slot; `__fp_last` counts the iterations that ran. It refuses (an error at generation) a forward loop that is not one guard with an else branch followed by tape writes only. `agen_fp_slot` then replaces the trip-count expression `max(0, div(hi - 1, 1) + 1)` by 1 in every stack size and tape position of the adjoint and of `initstacks`, and the counter `kk` by 1 in the tape positions of the forward loop, folding the integer arithmetic it leaves (`(kk - 1) * n` → 0). The counter used anywhere else in the generated adjoint is an error. The branch stack is removed from the argument list and from `initstacks`. The reversed loop `for kk = hi:-1:1` is dropped: the sweeps run its body once per sweep on slot 1, without the branch-flag reads (they only fed the guard's test). A host local `__fp_cut` is 1 when `hi >= 1` and the guard is still open after the loop (`rn` still above `tol`: the loop stopped on its cap): then `fp_info[4] = 1`, `fp_info[5] = 2`, no sweep runs and the adjoint raises the cut-off error. Otherwise at most `hi` sweeps run (none when `__fp_last == 0`), then the stop test. Parameter adjoints accumulate in every sweep. If the sweeps hit their cap, `fp_info[5] = 1` and the adjoint raises an error (a sweep that did not settle has changed the adjoint state, so there is no fallback). A loop with `maxit = 0` is not cut off and raises nothing.
- **stop rule.** A sweep adds up the squares of the state adjoint it consumes: `agen_fp_instrument` adds `__fp_cn = __fp_cn + __oldb_N * __oldb_N` after each `__oldb_N = <state adjoint>` read that the generated reverse of an overwrite makes. Elements that the loop never writes (a boundary layer) are never consumed, so they do not count; the first idea, the norm of the whole adjoint array, never settled because a boundary layer accumulates parameter adjoint. The sweeps stop when the consumed norm is at most `tol` times the first sweep's, with the loop's own `tol`. A loop that only accumulates (`u[i] = u[i] + f[i]`) never consumes a state adjoint, so the stop test would pass at once; the generator raises an error instead.
- **diagnostics.** `initstacks_NAME_b` returns one more array, `fp_info` (Float64, 5 entries), which the adjoint takes as its last argument: [1] iterations that ran in all instances (with `tape = :full` the last active iteration), [2] most sweeps in one instance, [3] worst final over first consumed norm, [4] instances that stopped on their cap (with `tape = :full` 0 or 1), [5] status: 0 ok, 1 the sweeps of an instance hit their cap, 2 an instance stopped on its cap. Only the generated adjoint writes it. On the CPU both errors are raised inside the adjoint. On a device a generated kernel cannot raise, so the GPU stage drops both raises at ingest (`cgen_is_fp_raise`) and puts one host read of `fp_info[5]` back at the end of the host function (CUDA and JACC, `cgen_fp_raise_append`): the cut-off message when it reads 2, the unsettled message otherwise. `agen_adjoint_fixedpoint_check(fp_info)` is the same verdict for a caller that holds the array. Measured on the V100, one host read of a device array costs 12 us (CUDA) and 10.5 us (JACC).
- **semantics.** A converged loop gives the derivative of the limit and leaves the arrays at the converged field (what the primal run produced), not at the entry values: the unrolled reverse rolls an overwritten array back through its whole history, the fixed-point reverse only through one iteration. A loop that stopped on its cap raises: there is no fixed point to differentiate, and the earlier iterations' tape is not kept. This changes the earlier plan (rule 4 of `plan_stade_adjoint_file_fixedpoint.md`, a cut-off loop gives the unrolled adjoint): the unrolled adjoint of a loop that ran to its cap needs the cap-sized tape, which is what this design drops. The derivative of the iterations that ran is still available with `keep_push_pop = true` (or `agen_adjoint_unrolled`). The shadows and the returned scalars are the adjoint. The tangent differentiates the iterations that ran, so it agrees with the converged adjoint only to the loop tolerance, and the exact dot-product identity (1e-15) does not hold for these kernels. The HVP takes the fixed-point path as well (the bullet *the HVP*).
- **the HVP** (`stade_hvp`, v0.5.45; `agen_hvp_fixedpoint`). `stade_hvp` follows the same dispatch as `stade_adjoint`: with `keep_push_pop = false`, `fuse_ii_loops = false` and a loop the whitelist accepts it takes the fixed-point path (`agen_fp_adjoint_or_nothing(...; hvp = true)`, one `@info` line); otherwise it returns the unrolled HVP, `agen_hvp_unrolled`, with the reason. The HVP text has the shape of the adjoint, every statement doubled by `hvp_double_stmt`, so the rewrite is the same function (`agen_fp_rewrite_one_slot(...; hvp = true)`): the one-slot forward, the sweeps, `fp_info` as the last argument; the tape statements it recognises include the stores into `*_stack_d`, the shadow stacks. Three points differ. (1) The stop rule reads the state adjoint **and its tangent** (`tgen_shadow(n)` is added to the instrumented names): with a zero seed and a nonzero tangent seed the state adjoint is zero and a rule that reads only it stops after one sweep, so the suite has a "tangent seed" variant. (2) The converged-state rule is applied in `stade_hvp_` after its own site-level TBR check (the arguments `fp_dets`, `fp_report`), so the HVP drops the same saves as the adjoint. (3) The HVP's `initstacks_NAME_b` has the name of the adjoint's: a test that compiles both renames one (`sg_rename`). Measured on `phc_heat_steps` (n = 8, 3 steps): the HVP tape is 57 elements for `maxit` 500, 1000 and 2000 where the unrolled HVP stores 13548, 27048 and 54048. The HVP agrees with the unrolled one to 1e-8 for three seedings (seed, tangent seed, both) on the 11 corpus kernels and the 42 generated shapes, with the arrays the solve loops do not write equal bit for bit (worst 2.8e-10, on `fp_mixed_state`); the cap regime raises the cut-off message (`fp_info[5] = 2`) as the adjoint does. The validators (`stade_validate_*` and the GPU validators) compare the unrolled HVP (`agen_hvp_unrolled`), as they do for the adjoint. Tests: `test/validate_fixedpoint_hvp.jl` (`--sabotage`) and `test/validate_fixedpoint_hvp_gpu_cpu.jl` (the CUDA and JACC text on the serial stand-ins, against the CPU fixed-point HVP and its `fp_info`). Not yet measured on a device (V100).
- **GPU stage.** `fp_info` is only written, so `cgen_dead_pops` and the CUDA stack shrink treated its stores as dead (an exact copy of the v0.5.36 defect). `cgen_split_half` now returns `:fixedpoint` for a function that has an `fp_info` parameter, and both stages leave such a function alone.
- **what it is not.** The detector can be wrong; the whitelist reduces that risk and does not remove it, and a wrong refusal only loses an optimisation. A loop with a cap that is too small for the tolerance now raises where the unrolled adjoint returned an answer; the message names the two ways out. A non-contractive iteration (conjugate gradients, a power iteration with a small gap) is not a fixed point of one map: `phc_cg_laplace2d` is detected but is not one map (it divides by a value computed from a reduction), and `phc_power_iter` is not validated (the central difference fails for both adjoints). The implicit route for conjugate gradients is separate work. Out of scope: a solve loop inside another solve loop, ragged enclosing bounds, enclosing `while`, enclosing loops that the GPU stage offloads, and a tape in time (checkpointing). The cut-off error is raised right after the forward statement that holds the last solve loop on the CPU, and at the end of the host function on a device (the ingest drops every raise and the stage puts one host read of `fp_info[5]` back), so a device adjoint that is cut off runs its reverse before it raises. The messages do not name the loop.

The tape: for each instance of a solve loop the branch stack becomes a count stack (`bstack[E] = 0` before the loop, `bstack[E] = kk` in the guard; `E` is the instance's slot, found by inlining the `__icse_N` index temporaries), the trip counts of every solve are replaced by 1 in every stack size and position (the stacks share offset segments), and the solve counter by 1 inside the solve's own loops; the enclosing counters stay. The reversed loop is replaced by the sweeps of its instance (`__fp_cnt = bstack[E]`).

Tests: `test/fp_shapes.jl` (a generator of solve loops in nests: none, one and two loops, an if-branch, solve first or last, two in one body, two loops, a literal bound, two caps, a time-dependent fixed point, reads before, between and after, and the refused shapes) and `test/validate_fixedpoint.jl` (`--sabotage`; includes the whitelist verdict table with the cap-in-body rule, the transformer's refusals built from the real adjoint of `fp_scalar_cos` with one statement added, and the unsettled regime `fp_slow_linear`), `test/validate_fixedpoint_gpu_cpu.jl` (the CUDA and JACC text on the serial stand-ins, `--sabotage`), and the corpus `test/fp-corpus/` (`fp_newton_sqrt` and `fp_scalar_cos` scalar state, `fp_array_tanh` nonlinear array with a scratch array, `fp_gauss_seidel` in-place sweep, `fp_mixed_state` array and scalar state, `fp_slow_linear`, `fp_two_loops` (two solve loops), and the refused `fp_counter_used`, `fp_accumulate`), with `phc_jacobi2d`, `phc_gs1d`, `hb_gs1d` and `ir_mg2d_solve_3`. For each kernel four regimes: converged (the fixed-point adjoint against the unrolled adjoint to 1e-9, against a central difference to 1e-5, against the same adjoint with `tape = :full` bit for bit, or to 1e-9 when a solve array was converted to the converged-state rule, and the same number of tape elements for twice the cap), zero (the guard closed before the first iteration), cap (`maxit = 3`: the adjoint raises the cut-off message, `fp_info = [3, 0, 0, 1, 2]`) and nocap (`maxit = 0`: no raise, `fp_info` all zero). On `ir_mg2d_solve_3` the sweeps are 18 where the unrolled adjoint reverses every forward iteration.

Tangent and HVP on the same kernels (`test/validate_fixedpoint_tangent_hvp.jl`, `--sabotage`; 265 checks on the 11 corpus kernels and 42 generated shapes, converged regime, three random directions with the tolerance left alone). The tangent and the HVP differentiate the iterations that ran and the fixed-point adjoint differentiates the limit, so the suite checks each against an independent reference and the modes against each other: the tangent against a central difference of the primal (worst 4.3e-9), `<seed, J d>` against `<fixed-point gradient, d>` (worst 1.1e-11, bound 1e-8: this identity holds to the loop tolerance and not to rounding), and the HVP against a central difference of the fixed-point gradient (worst 1.1e-6 on `fp_mixed_state`, bound 1e-5). It also refuses a vacuous pass (the tangent and the HVP must be nonzero in some direction). A direction must keep the structure its case needs: the multigrid kernel's zero ghost cells (`prep` is applied to each direction), or the perturbed solve never converges and the adjoint raises its cap error. The HVP's `initstacks` has the name of the fixed-point one, so the test renames both before compiling. The three sabotage cases (the sign of the cos partial, an HVP assignment without its shadow, one sweep only in the fixed-point adjoint) are each caught. A first sabotage anchor (`der_tangent_cos`) was dead code: the tangent takes its partial from `der_partials_cos`, and the mutation left the generated tangent identical. Since v0.5.45 `stade_hvp` takes the fixed-point path, so this suite tests the fixed-point HVP: its reference is the central difference of the fixed-point gradient, and `test/validate_fixedpoint_hvp.jl` compares it with the unrolled HVP.

Fuzz of the entry-value rule (`test/fuzz_fp_entry.jl`, suite `test/validate_fixedpoint_fuzz.jl`). A generator places random statements (updates, kills, partial-array kills, reads of every kind, branches on the state, a copy taken early and used late, a second state that reads the first as a parameter) around one or two random solve loops, in a time loop, a branch or neither; one directed kernel per kind of read of the state before a solve completes it. The dispatch decides each kernel. An accepted kernel must give a fixed-point adjoint equal to a central difference of the primal (1e-4), on four draws of the inputs. A kernel refused for the entry value only is run with the fixed-point adjoint forced, to measure the rule. Result (1000 kernels, the final oracle; 600 with one draw and 400 with four): 620 accepted, none wrong; of 371 refusals for the entry value, 301 (81 %) are wrong when forced (the rule is needed) and 70 (19 %) are right (the rule is conservative). With the scan turned off 44 of 120 kernels are wrong; each of the four parts of the rule (the scan, a product, a call, a quotient) has a sabotage case in the suite. **The judge is the finite difference, not the unrolled adjoint.** When an instance starts on its fixed point (two solves of one state with the same parameters, or the same forcing at two steps with the first instance's fixed point as the second's entry) the unrolled reverse differentiates the one iteration that ran, which is not the derivative of the fixed point; a finite difference with a perturbation larger than the tolerance runs more iterations and agrees with the fixed-point adjoint. A fuzz that judges by the unrolled adjoint reports four false defects on such kernels. The fuzz also found a defect outside the fixed-point path (see IV.12, the unused-stack cleanup).

Tape in a time loop (measured, `tools/split36/measure_fp_time_tape.jl` in the handoff, closed-form `initstacks` sizes, checked against a real allocation at n = 1000, 100 steps: 2.29 MiB both ways before the converged-state rule). `phc_heat_steps` (one Jacobi solve per step) with the one-slot tape stores 2 state arrays per time step, whatever the cap: `w_stack` 1 (the entry value of `w`, saved by the initial-guess overwrite `w = u`) and `u_stack` 1 (the overwrite `u = w` at the end of the step, the time loop's own history). It stored 3 before the converged-state rule dropped the last iteration's `w = wn` slot. The unrolled tape stores `maxit + 2` arrays per step. At n = 10^6 (7.63 MiB per array): 15.3 MiB per step; 10 steps 153 MiB, 100 steps 1.49 GiB, 10^4 steps 149 GiB (unrolled with a cap of 10^4: 7.28 TiB at 100 steps, 728 TiB at 10^4). A 32 GiB device holds about 2100 steps of a 10^6-point state. Beyond that the time loop needs checkpointing (store the state every k steps, recompute the steps in between, which re-runs their solves). The pre-write save of a scratch array that the next statement overwrites in full (`w = u`) is dead in principle (the old content is never read), but it cannot replace the converged-state rule: the two are alternatives (see the bullet above), and dropping it alone needs an element-level coverage analysis. The two remaining arrays hold the same data for t >= 2 (`w` at the end of step t-1 equals `u_{t-1}`); getting to 1 array per step needs copy-forwarding (re-establish `w` from `u` before `u` is restored in the reverse of `u = w`) or checkpointing in time. Neither is built.

### Checkpointed regions (v0.5.47, `checkpoint = true`, unreleased)

`agen_ckpt_*` (stade_adjoint and stade_adjoint_file, opt in). A region is a loop `for t = lo:hi` at the top level of the kernel that carries state from one iteration to the next and holds tape. The transformation is a text pass on the ordinary adjoint of a strip-mined kernel, as the fixed-point reverse is on its own kernel.

1. `agen_ckpt_candidates` keeps the top-level loops with a two-part range, that are not solve loops themselves, whose bounds the body does not write, that carry state (`agen_ckpt_carries`: a scalar read before it is assigned, or an array written at a subscript that is not the same at every access and does not hold the loop variable), that do not assign `ck` or their own counter, and whose literal trip count (when there is one) is more than 8 (the tape of 8 steps is smaller than the checkpoints of any segment). Each other loop gets one reason, printed with `@info`.
2. `agen_ckpt_strip_mine` writes `for s = 1:nseg; for tl = 1:ck; t = (s - 1) * ck + tl (+ lo - 1); if t <= hi; body; end; end; end` and appends `ck` to the kernel arguments. `nseg = div(span + ck - 1, ck)`.
3. The adjoint of that kernel is generated with `keep_push_pop = false`. `agen_ckpt_rewrite` changes its text: the forward loop over `s` saves the state (`<arr>_ck_stack`, `<scalar>_ck_stack`, `nseg` copies; a second region uses `_ck2_stack`) and keeps the primal without the tape statements; the reverse loop over `s` restores the checkpoint, runs the inner loop with its tape and then the reverse inner loop. Every tape position and every stack size loses the factor `nseg` and the counter `s` (`agen_fp_slot`, the same rewrite as the solve counter of the fixed-point reverse), also the positions that lie outside the regions (a snapshot after the loop has an offset that holds `nseg`). `__icse_` definitions stay: the primal reads them.
4. A region whose forward loop holds no tape (ignoring the branch flag of the `t <= hi` guard) is dropped and the adjoint is generated again. `initstacks_*` takes `ck`, raises when it is below 1, and returns the checkpoint stacks after the others.
5. `agen_ckpt_set` gives the state of a region: every array and every float scalar the body writes (a float scalar that each step assigns before it reads still has its old value pushed on the tape), the integer scalars that hold a value on entry (the adjoint does not declare the others before the loop), and the inputs: arrays and scalars that the region reads, does not write, and a later top-level statement writes. The reverse runs a segment again after that statement, and a branch outcome or an index that the adjoint taped is read again from the array (`flag[i] > 0` with `flag` rewritten after the loop). The inputs are copied once before the forward loop (`<arr>_cki_stack`) and put back before the reverse loop.
6. The state of a variable that the reverse does not restore (`agen_ckpt_pops!` finds the restores) is saved before the reverse loop and put back after it: the adjoint without checkpoints leaves such a variable at its forward value (the objective accumulator of a time loop), and the restore of a checkpoint would leave it at the value after the first segment.
7. Solve loops (v0.5.49). When the strip-mined kernel has solve loops (`agen_fp_detect`), the raw adjoint is `agen_adjoint_fixedpoint` of the strip-mined kernel (a refusal of `agen_fp_refusal`, or `primal_outputs = false`, gives an `agen_ckpt:` error and so one `@info` line and no region). The same text rewrite applies: the count of each solve instance is tape like the others, slotted per segment (`__fp_ncut` counts in the forward loop, the cap error is raised before the reverse, so the second forward run of a segment cannot change it). A solve loop is never a region itself. The converged-state analysis (`agen_fp_ksolves!`, `lchain`) follows a solve through the `if` blocks that enclose it, because the strip-mined step is under `if t <= hi`: a write that precedes the solve in any block of the chain from the loop body down to the solve covers it. Without that the checkpointed adjoint kept a per-iteration tape of the solve state and differed from the plain fixed-point adjoint by rounding.

8. Scratch arrays (v0.5.50). `agen_ckpt_set` returns `scratch`: the written arrays whose value on entry to a step no read of the step sees (`agen_ckpt_exposed!`). The analysis walks the step in order with, per array, a list of covered intervals (linear forms of integer symbols; `agen_ckpt_lin`). A write `a[e]` adds the point `[e,e]`; a loop that holds writes at points with its variable covers the range of the variable (the points are expanded to `[lo+c, hi+c]`; a write without the variable, or a window of width above one, counts only where the loop provably runs); adjacent intervals merge (`[a,b]` and `[b+1,c]` give `[a,c]`, empty ones included); a read is covered when an interval holds it for every value of the enclosing loop variables (`agen_ckpt_le` replaces each variable by the bound that makes the difference smallest). Writes under an `if` cover what follows them in that arm only. A read with a subscript the analysis cannot read (`div`, `mod`, a symbol that the step assigns, two subscripts), or a loop of unknown range, leaves the array exposed. A scratch array is not saved by a segment (`<a>_ck_stack` is gone, the stacks are `nseg` times smaller); the re-forward of a segment rewrites it before it reads it. If the reverse sweep pops it, its state on entry to the region is saved once (`<a>_cke_stack`) and put back at the start of the first segment, which the reverse runs last, so that its pops leave the array where the plain adjoint leaves it; otherwise it is in the end-state set like any variable that the sweep never restores. `phc_heat_steps` saves `u` per segment and keeps `w`, `wn` as scratch. The plan's test 5 (the set is no larger than the tape of one step) is not built: the lengths of the arrays and the loop bounds are unrelated symbols at generation time, so it cannot be proved; the tests measure the tape against the one without checkpoints. `test/validate_checkpoint_sets.jl` prints the set of every corpus kernel that has a region.

9. Device code (v0.5.51). `stade_gpu` (CUDA and JACC) takes the checkpointed adjoint and its `initstacks_*` unchanged. The guard of `ck` in `initstacks_*` is an `if ck < 1; error(...) end` statement (a `&&` form is not a statement the ingest reads); the ingest drops it like the fixed-point raise, and `cgen_guard_prepend` puts the leading argument guards of the input (the condition reads scalar parameters only) back first on the host function, in `stade_gpu` and `stade_jacc`, so a segment length below 1 raises on the device too. Tests: `test/validate_checkpoint_gpu_cpu.jl` (every region shape, `nt` in 0, 1, 2, 10, `ck` in 1, 2, 3, on the CUDA and JACC stand-ins against the CPU checkpointed adjoint, 1e-12, 248 checks; the guard with `ck` 0 and -3; `--sabotage` takes each re-insertion out) and `validate_checkpoint_corpus.jl --device` (the forced corpus, 139 kernels, 1e-9, also with `--zero`: none differs). The same file runs on a V100 with the real environments (`sg_cuda_env`, `sg_jacc_env`, passed as `envs`): 254 of 256 before `ck_index` was excluded, and the other 248 equal the CPU adjoint to 1e-12. `ck_index` (`u[mod(3t, n) + 1]` updated in place) is outside the contract of the stage: the adjoint without checkpoints launches its loop in parallel too, and the update is not a commutative accumulation. The corpus run found a defect of the serial track that the checkpoint exposed: a serial kernel inside a host loop (the segment loop) assigned a scalar that it reads before it assigns (`tb`) and the next segment reads, and the copy-back box did not carry it, because the live-out analysis (`ii_escapes_nested`) skips the loop's own read in the next repetition. `cgen_serial_plan` now adds, for a loop inside any repeating loop, the assigned scalars that the loop reads first (live in). Regression: `serial_outer` in `test/validate_serial_loops.jl` (sabotage: the gradient differs by 0.2). Measured on a V100 (`test/measure_checkpoint_device.jl`, `phc_heat_steps`, 10^6 points, 100 steps): the stacks are 1526 MiB without checkpoints and 244 MiB at `ck` 5 or 10 (358 MiB at 20, 794 MiB at 50), the adjoint takes 2.86 s against 1.48 s (the second forward run), and the shadows are bit for bit those of the adjoint without checkpoints on CUDA and on JACC. At 2500 steps the tape without checkpoints would be 37 GiB; `ck` 50 runs in 1160 MiB (69 s CUDA, 75 s JACC).

10. The HVP (v0.5.53). `stade_hvp(...; checkpoint = true)` follows the adjoint: the same strip-mined kernel (`agen_ckpt_strip_mine`), the HVP of it with `keep_push_pop = false` (`agen_hvp_unrolled`, or `agen_hvp_fixedpoint` where there is a solve loop), then the same text rewrite, `agen_ckpt_rewrite`. `agen_ckpt_adjoint_(...; hvp = true)` is the one driver for both; the HVP text comes back in the field `adjoint` of that function (the `stade_hvp` result calls it `hvp`, with `initstacks`, `regions`, `sets`, `primal`). The doubled forward writes the tangent of every float variable it writes, so `agen_ckpt_hvp_sets` adds to each set the tangent (`tgen_shadow`) of every float array and scalar whose tangent the HVP text holds, for the per-segment stacks, the end state, the inputs and the scratch list; a variable without a tangent (inactive) adds none. The tangent stacks are `<name>d_ck_stack` and the like, sized by the primal array (`base`: tangent => primal, so `initstacks_*` takes the primal arrays only, as for the adjoint). The reverse restores `ud` from `u_stack_d` where it restores `u`, so `agen_ckpt_pops!` sees both without new code. The shadow stacks `*_stack_d` of the tape are allocated in the HVP itself (`length(u_stack)`), and take the new size. One difference in the text: the CSE pass of an HVP names its integer temporaries `__ihcse_`, and a tape index may be written with them; `agen_ckpt_collect_hdefs!` adds them to the table that `agen_ckpt_slot_tape` inlines (sabotage: a segment count stays in the index and the stack runs out of bounds). `ck` comes before the tangent arguments in the HVP, not last. A kernel whose strip-mined fixed-point HVP the rewrite cannot read (`agen_adjoint_fixedpoint: the source has ...`, seen on `fps_buf_cover_nn`, where the adjoint stops earlier on a ragged tape) keeps the HVP without checkpoints and one `@info` line. Tests: `test/validate_checkpoint_hvp.jl` (every region shape, `nt` in 0, 1, 2, 10, `ck` as for the adjoint, and every `fpt_cases()` kernel in the four regimes; bit for bit against `stade_hvp(keep_push_pop = false)` for three seedings, adjoint seed, tangent seed and both, with `fp_info`: 340 checks; `--sabotage`: 6 cases), `validate_checkpoint_corpus.jl --hvp` (the forced corpus, 139 kernels checked, also with `--zero`: 140; none differs), `validate_checkpoint_gpu_cpu.jl --hvp` (the CUDA and JACC text on the stand-ins against the CPU checkpointed HVP: 248 checks). On a V100 (`validate_checkpoint_gpu_cpu.jl --hvp` with `sg_cuda_env` and `sg_jacc_env`): 248 of 248 checks on CUDA and on JACC, 1240 s. With the flags off nothing changed: `test/dump_generated_text.jl` writes the adjoint (`keep_push_pop` true, false, false with `fuse_ii_loops`), the HVP (true, false) and the tangent of every kernel of the 13 corpora (441 kernels, 2646 generations, 210 of them refusals) with one `STADE.jl`; the file from `cfef48e` (v0.5.46, before the checkpoints) and the file from this tree are byte for byte equal.

Errors that mean a limit (`agen_ckpt:` messages, a ragged tape in `initstacks_*`, a kernel the analysis cannot read, a strip-mined kernel that cannot be sized) give one `@info` line and keep the adjoint without checkpoints. Limits. The mixed array (restored at some statements and left at others) ends at the state after the first segment: the shadows and returned scalars do not depend on it. The checkpointed HVP has not run on a device yet. `ck` is one number for all regions.

Validation. `test/validate_checkpoint.jl` compares, bit for bit, every argument after the call and every returned scalar of the checkpointed adjoint with those of `agen_adjoint_unrolled(keep_push_pop = false)`, for the shapes of `test/ckpt_shapes.jl` (a carried array, a scratch array, a loop that starts at 2, a scalar, an index derived from the step, an accumulator, a data-dependent branch, a state read after the loop, a nest, two coupled arrays, two regions, a scan, an array that is both overwritten and accumulated, an expression bound), `nt` in 0, 1, 2, 10 and `ck` in 1, 2, `nt - 1`, `nt`, `nt + 1`, 3. It checks that the tape of a segment is smaller than that of all the steps and does not depend on `nt`, that each refusal gives its reason and leaves the adjoint without checkpoints, and that the default is byte for byte the adjoint as before. `test/validate_checkpoint_corpus.jl` forces a region (the literal trip-count rule off) on every top-level loop of the corpora that can be one, and compares the adjoint with the one without checkpoints at `ck` 1, 2, 3 and 7: 139 kernels checked, none differs; 61 kernels have a carried loop without tape and 17 a ragged tape, and keep the plain adjoint. The corpus run found two defects that the shapes did not: a read-only input that a later statement rewrites, and a float scalar whose old value only the tape reads. `test/validate_checkpoint_fp.jl` runs every shape of `fpt_cases()` with a region forced in the four regimes of `validate_fixedpoint.jl` (the cap regime must raise the same message). 31 sabotage cases take one guard out of a copy of `STADE.jl` each.

## IV.12 `keep_push_pop = false` in detail

This flag replaces every `push!` and `pop!` with an indexed write and read
into a pre-sized vector, addressed by a closed-form, thread-local
position.

`keep_push_pop = true` must stay **byte-identical** to the output with
`ii_plan = nothing`. Both flags off is an exact rollback. That property is
what makes a two-flag public surface defensible for this much machinery.

### The index formula

A site's index is `base_offset + local_position`.

- `agen_local_position` gives the 1-based position within the site's own
  loop nest. Each frame carries `par`, the layout stage's verdict on whether
  the GPU stage turns that loop into the thread. The first frame with
  `par` set is the fastest-varying digit. The other frames follow it
  row-major in nest order. With no such frame the whole order is
  row-major, innermost fastest (the order up to v0.4.22). With the
  outermost frame as thread, the position is `p_1 + T_1 * (sum over i >= 2
  of p_i * stride_i) + 1`, where `p_i` is the 0-based position in frame `i`
  and `T_1` the trip count of frame 1. Every case is a bijection onto
  `1:multiplicity`, so sizes and offsets do not depend on the order.
  On the GPU the thread is the loop that `cgen_body` makes a kernel, so
  adjacent threads touch adjacent slots.
- `agen_loop_par_map(kernel)` computes `par` for every loop of the primal
  kernel. It runs `cgen_body` on the primal (`cgen_from_kernel`) and reads
  the decision records, which carry `body_id = objectid(loop body)`. A loop
  with a verdict other than `:host` is parallel. The table is built once
  in `agen_layout`, stored as `layout.par`, and read by `agen_frame` in the
  forward and the backward sweep. The backward sweep keys on the primal
  loop (`primal_body[idx]`), because its own statement is a linearization
  node with a different body object. A loop with no entry is an error, so
  a sweep that disagrees with the other fails loudly. Tier B blocks use
  row-major order for their inner frames.
- The verdict is a guess about the adjoint. The adjoint's loops can fail a
  gate that the primal's pass. A wrong guess costs speed only. A throw in
  the walk makes every loop sequential.
- `agen_stride(loop_ctx, i)` is the product of trip counts of every frame
  strictly more nested than frame `i`.
- `agen_local_multiplicity` is the product of all frames' trip counts, so
  one occurrence's total slot demand.
- `base_offset` is the running sum of earlier occurrences' multiplicities
  on the same stack.

`agen_size_trip_count` clamps a trip count at zero when it is used inside
a **size sum**. A loop whose bound fell below its start runs zero times,
but `div(hi - lo, step) + 1` goes negative once `hi <= lo - 2`. Inside a
sum a negative term shrinks the allocation and undersizes the stack. The
raw unclamped form stays in `agen_stride`, where a stride is only ever
evaluated for a site that actually ran.

### Tier A and Tier B

**Tier A** is the good case. Every trip count is a closed-form expression
of kernel arguments and the site's own loop nest. One offset formula and
one size formula per stack.

**Tier B** is the ragged case. A loop whose bound is reassigned inside
**any** ancestor loop has no closed-form trip count. A multigrid solver's
level-halving sequence is the reference instance. The ancestor does not
have to carry a value between its own iterations. Even `w = m0 + i` in an
otherwise independent outer loop varies the inner trip count.

`agen_tier_b_offender` detects the shape. `agen_ragged_block` resolves it
into per-ancestor-iteration tables instead of refusing the kernel:

- a **prefix table**, holding each ancestor iteration's starting offset,
- a **total**, the sum over all iterations,
- a **value table**, holding each iteration's value of a block-local
  scalar that an offset or size formula depends on.

A real example from `mg_vcycle` shows all three:

```julia
prefix_u_stack_1[(i_level - 1) + 1] = __tot_u_stack_1
val_n_1[(i_level - 1) + 1] = n
__tot_u_stack_1 = __tot_u_stack_1 + max(0, div(n - 1, 1) + 1)
```

and the matching site index inside the body:

```julia
__idx_branch_stack_1_0 =
    prefix_branch_stack_1[(i_level - 1) + 1] +
    (((i_k - 1) * (div(val_n_1[(i_level - 1) + 1] - 1, 1) + 1) + (i_j - 1)) + 1)
```

Read it as `base_offset` from the prefix table, plus a local position that
looks up `n`'s value for this level in the value table.

Two rules govern Tier B index expressions.

1. They must stay **pure**. An embedded mutation double-evaluates under
   `hvp_double_stmt`.
2. A block-local scalar a formula depends on must go through its own value
   table. It must never be read as a bare in-scope reference, because
   `agen_backward_body` reverses per-statement order and a boundary
   occurrence's forward-last statement can run first in reverse, before
   any recompute of that scalar.

**Where the tables are written.** The sizing loop in `initstacks_*` writes the value
tables and adds to the totals at one point in the ancestor's body: after every
statement that comes before the first **retiring** assignment. A retiring
assignment writes a scalar that a size formula uses, after some loop has already
read that scalar as a bound. It belongs to the next ancestor iteration, so the
tables must be written before it. `agen_tier_b_split_point` finds the split from the **program-order events** of the whole body: each
loop header (a `:consume` of the scalars it reads) and each assignment, at every depth, including inside `if`s and nested loops. A
statement retires when it holds a write to a size-relevant scalar that a header already consumed, earlier in the body or earlier inside the
same statement. Through 0.4.8 the pass read only the headers of top-level statements (fixed in 0.4.9). A body such as `for i_ ... for i_cell = 1:nc ... end
end; nc = nc - 1` then recorded each level from the value after the `nc = nc - 1`. Every block was one cell short and overran its successor.
With the consuming loop inside an `if` the result was silently wrong gradients (0.59 relative error), not an index error. Through 0.4.9 the
same pass still asked only whether a top-level assignment retires, so a retiring write nested in an `if` was missed (`retire_in_if`).

The tables hold one value per ancestor iteration. When a loop header reads a size-relevant scalar **after** an assignment to it in the
stream that starts at the split statement, the second read would need the new value and the table holds the old one. The sizing pass stops
with an error that says so (`keep_push_pop = true` is unaffected). `validate_if_nesting.jl` checks the message and sabotages it.
`retire_nested`, `retire_if` and `retire_in_if` are the corpus witnesses, next to `coarsen_retire`, which has the consumer at the top level.

**Size terms of the stages before a block (`__mult_<k>`).** The slots of a ragged block start after the slots of every earlier stage, and
the offset of each later site holds the size of those stages. A stage size is a product of trip counts, and a trip count can read a scalar
that a later statement reassigns (`nc = nl - 1` in the level loop, after a smoother that ran over `1:nc`). The forward sweep read the live
`nc`. The backward sweep did not recompute it, so it read a stale one: the two sweeps used different indexes, giving a silent wrong gradient
or a `BoundsError` (through 0.4.10 before this fix; `early_stage_offset`). `agen_layout` now walks twice for a kernel with ragged blocks. The
second walk, with a set of the scalars assigned later in program order, replaces such a size term by `__mult_<k>`. The replay of
`initstacks_*` (`agen_tier_b_kernel_skeleton`) sets `__mult_<k>` at the position of the site, and `initstacks_*` returns it with the
`__tot_*` values, so the adjoint and the HVP take it as an argument. A kernel without a ragged block has no replay, and its output is
unchanged. The position of the site in its own loop (`(i_k - 1) * nc + (i_j - 1)`) still reads the live bound: the sweep restores that bound
from the tripcount stack, so both sweeps agree.

A stack that no block can resolve is **tainted**. It falls back to
growable `push!`/`pop!` regardless of the flag, per stack and never per
occurrence.

### Rematerialized restores

A register-tiled convolution rewrites each operand scalar once per tap, and the
adjoint saves the old value before every rewrite. With `keep_push_pop = false`
those saves are per-thread global stores, and they dominate: on the V100 the
forward re-execution kernels of the wide-128 U-Net used 255 registers, spilled,
and took two thirds of the adjoint's time.

`agen_remat_plan` removes a save when the old value is the right-hand side of an
earlier write in the same block and that right-hand side can be evaluated again
at the backward position with the same result. The restore then reads
`v = rhs_d` instead of popping a slot (`agen_backward_assign`, through
`ectx.remat`), and `agen_remat_apply` takes the site out of the site-level push
map before layout, stack sizing and emission, so no slot is allocated. Applies
only under `keep_push_pop = false`; `true` is untouched (byte-identical to
before on every old corpus kernel).

The right-hand side may use:

- literals and `+ - * / div mod ÷ %`;
- a scalar the kernel never assigns, or an enclosing loop variable;
- an int defined by exactly one top-level assignment in this or an enclosing
  block and by no nested statement of that block, not in `agen_unsafe_int_vars`
  (the backward sweep recomputes such an int up front, so its value at the
  restore equals its value at the load). Names reused across inlined calls do
  not matter: the test is per block, not per kernel;
- a load from an array with no write that can run after the load: later in
  program order, or anywhere inside a loop that encloses the load
  (`agen_remat_index!` numbers statements and records enclosing loops).

The walk does not enter `:if`/`:while` bodies (`agen_branch_pushed` mirrors the
forward gate there), and any nested write to the scalar clears the earlier
definition. A float scalar standing in the right-hand side blocks it.

`test/validate_remat.jl` pins the sites chosen for `remat_shapes` (nine loops,
each breaking one condition) and `so_tile`, checks that a tiled U-Net-shaped
kernel loses most of its stack references, and sabotages five guards in fresh
processes; `remat_shapes` must then fail its adjoint and dot-product oracles.
One guard is not distinguishable by any shape tried: the enclosing-loop rule for
array writes. Every array this analysis can load from was also snapshotted at
its overwrite, so dropping the rule changed nothing. It stays as a conservative
bound and is marked as such in the sabotage list.

### Cross-iteration restores (`agen_remat_cross_*`)

The block-local rule needs an earlier write in the same block. The **first**
write of an operand scalar in a loop body has none: its save holds the value
the previous iteration (or the code before the loop) left behind. On the
U-Net tiles those first-tap saves and the cross-iteration `x` saves were what
was left, 264 of 904 sites on tile A.

For a **loop-local** scalar nobody reads that old value. The first write then
saves nothing, and each reverse iteration starts by rebuilding the
*end-of-iteration* value from the pure right-hand side of the body's last
top-level write (`last_def` of the walk, the same purity rule as above). Inside
the iteration the earlier values come from the block-local restores. The
`ectx.remat` map carries two new entry kinds: `Expr(:cross, v)` at the dropped
site (`agen_backward_assign` emits nothing there), and an `Expr(:block)` of
`v = rhs` assignments under `agen_site_key(body, 0)` that `agen_backward_body`
appends right after its up-front int recompute. `agen_remat_apply` leaves the
head keys out of the push map.

A scalar is loop-local when `agen_remat_cross_scan!` finds all of:

1. every write of it is a top-level statement of a loop body (a branch-local
   or root-level write would lean on restores the transformed loops no longer
   perform);
2. no statement nested in a body that writes it at its top level writes it
   again (a nested loop's own first save brings back the enclosing body's
   first value for the read between them);
3. every read of it follows a write in the **same** body: an enclosing body's
   earlier write does not cover it, since the first iteration would read that
   write and later ones the previous iteration's value.

And it is all-or-nothing per scalar: if one loop that needs the first save
cannot rebuild its end value (its right-hand side goes through a float local),
no loop transforms. A loop that kept its save relies on the value the reverse
sweep leaves in the scalar after its neighbours, and a transformed neighbour
would leave it altered. Measured on the U-Net: stack references 1732 to 1212
(tile A), 832 to 512 (C), 502 to 282 (D); atomics and offload counts unchanged.

Sabotage coverage (`validate_remat.jl`): the nested-write rule (`cross_nested`),
the coverage rule (`cross_argread`), both together for `cross_readbefore` and
`cross_entry` (either guard alone catches those two), the all-or-nothing rule
(`cross_mixed`, whose loops sit at the top level because inside an enclosing
loop a block-boundary restore supplies the live value anyway) and the head
restore itself (`remat_cross`). Two guards are not distinguishable: the
placement rule (a write inside an `if` is recovered by the branch machinery's
own recompute) and the after-the-loop half of the coverage rule (served by the
block-boundary restore). Both stay as conservative bounds and print as `info`.

### Array snapshot (`agen_asnap_*`)

`ttgc` smooths a nodal field `mup` inside a Jacobi loop: zero it, scatter cell
contributions into it through `i_cell_to_node`, then read it in a nonlinear
node update. The site-level TBR pushes the old value of `mup` at all four write
sites, because the read at the bottom of the loop body reaches the writes at the
top through the back edge. A push at a scatter reads the old value, so the
scatter is a read-modify-write that the offload gate refuses (`rmw`). The four
cell loops inside the Jacobi loops stayed on the host.

No derivative reads a partial sum of `mup`. The reverse sweep needs only the
value the body left. So, for a loop `L` with body `B` and an array `A`:

1. the forward sweep copies the whole of `A` into slot `n` of `<A>_snap_stack`
   at the head of iteration `n` of `L`;
2. no write site to `A` in `B` pushes or pops;
3. the reverse sweep restores `A` from slot `n` at the tail of the reverse of
   iteration `n`.

At the head of the reverse of iteration `n`, memory holds the value `B` left (the
live value for the last iteration, or what the restore of iteration `n+1`
wrote). That is exactly what every final read needs, for every element, so no
argument about which elements `B` covers is needed. This matters: with an
indirect index no covering-zero-loop argument can be proved.

`agen_asnap_plan(kernel, active_map, sites; ii_plan)` is pure. `agen_asnap_apply`
returns the site map without the write sites, plus one
`agen_site_key(B, 0, A) => true` entry per snapshot, and the plan.
`agen_asnap_site(A)` is the pseudo-site `(kind=:array, array=<A>_snap)`, appended
to the snapshot plan so that the stack name, the signature, the allocation, the
HVP shadow stack (`<A>_snap_stack_d`) and the CSE float names follow without
extra code. `agen_layout_walk_top!` registers the head of each snapshot body and
`agen_layout` multiplies that stack's size by `__len_A`. `agen_forward_body`
emits the copy loop first, `agen_backward_body` emits the restore loop last.
Both are ordinary `for` loops over the linear index `1:__len_A`, so the code is
independent of the rank of `A`, and `hvp_double_stmt` doubles them like any
other loop. `initstacks_*` takes `A`, evaluates `__len_A = length(A)`, and
returns `__len_A` after the stacks; the adjoint and the HVP take it as a trailing
argument, the channel Tier B tables use. A stack whose every site was removed has
no layout entry: `agen_init_emit` leaves it out, and `agen_finalize_stacks` runs
with `force` so the unused name and its HVP shadow leave the signatures.
`cgen_is_length_call` lets the generated-code parser take `__len_A = length(A)`
in `initstacks_*`; the cgen parser still refuses `length` anywhere else.

Guards. Each refuses when it cannot prove its condition.

| Guard | Condition | Kind |
|---|---|---|
| G1 | `A` is an active float kernel argument | scope |
| G3 | at least one write site to `A` in `B` is still pushed | scope |
| G4 | every top-level statement of `B` that touches `A` at or before the last statement writing `A` only reads `A` as the self term of a pure accumulation | correctness |
| G5 | a read in an `if` condition counts as a read | cautious (no oracle can fail it: the reverse sweep replays a branch from its saved flag) |
| G6 | outermost qualifying loop only | cost |
| G7 | neither `L`, nor an ancestor, nor a loop in `B` that writes `A` is classified by `ii_plan` | correctness |
| G9 | no ragged-block ancestor (Tier B) | correctness |
| G10 | `B` writes `A` under an inner loop whose bounds are not both literals | cost |
| G12 | the kernel has no variable named `<A>_snap` or `__len_<A>` | correctness |
| G13 | no write index to `A` follows the loop variable (through scalars, inner loop bounds, or written integer arrays) | cost |
| G14 | a pushed scatter site exists: a read-modify-write of `A` through an index an integer array supplies | cost |

G10, G13 and G14 exist because the copy costs `length(A)` per iteration. Without
them the first version snapshotted `mpnn` (a per-edge slice of a large scratch
array: quadratic memory, and the loops over edges and nodes left the GPU),
`transformer` (stack slots 4900 to 19924) and `advection` (8 to 16). With them
the corpus outputs differ from v0.4.7 only for the scatter kernels and `ttgc`;
`keep_push_pop = true` is byte-identical everywhere.

Measured (`validate_offload.jl` ceilings, host loops left, adjoint and HVP
alike): `ttgc` 18 to 6; the scatter witnesses `asnap_ok`, `_2d`, `_ifwrite`,
`_twoarrays`, `_zerocover`, `_zerotrip`, `_outside`, `_ii` 7 (or 9) to 3,
`asnap_nested` 10 to 6. Stack slots: `ttgc` 605 to 475 (`fuse_ii_loops`: 345 to
215), `asnap_ok` 60 to 24; a snapshot costs more when the body writes few
elements of a large array (`asnap_zerotrip` 9 to 21, `asnap_2d` 117 to 207). The
mechanism buys offload, not memory.

`test/validate_array_snapshot.jl` checks the plan of every corpus kernel, the
effect on `ttgc`, the final state of every array and adjoint against
`keep_push_pop=true` (exactly equal, with a negative control that removes the
restore loop), the ii guards with a synthetic plan, and sabotages each guard in
a fresh process. G5 prints as `info`.

## IV.13 `ii_*` and `fuse_ii_loops` — loop fusion

**Consumes** `kernel`. **Produces**
`ii_plan::Dict{site_key => classification}`.

The flag eliminates snapshots for provably safe loops. Part III.7 shows
the effect. This subsection covers the rules a contributor must not break.

### The four classifications

| Kind | Forward position | Backward position |
|---|---|---|
| `:independent` | Replaced by one fused un-reversed loop | Already emitted |
| `:reduction` | Ordinary loop, `vn_red` excluded from push | `agen_emit_ii_loop(recompute=true)` |
| `:mixed` | Ordinary loop, `vn_local` excluded | Same, and **never split** across positions |
| `:recompute` | Ordinary loop, `vn_local` excluded | Same as `:reduction` |

`vn_local` is the set of value-needed local scalars in the loop body.
`vn_red` is its reduction-accumulator part and `vn_ind` the rest. The
classifier checks each half against its own safety condition, so a loop
holding both a reduction accumulator and an independent chain still
classifies.

`:recompute` exists for a loop containing an **escaping array write**. The
three fusing kinds move that array's adjoint to the forward position,
which is too early. `:recompute` moves nothing and replaces snapshots with
re-execution.

### The walker is post-order

Nested loops are classified before the loop containing them, so the
enclosing loop can see that they are covered. Reversing the order silently
disables nested classification and no oracle notices.

### Load-bearing constraints

Each item below is a real defect that was found and fixed. Do not weaken
any of them.

- `ii_body_has_surviving_snapshot` must key on **site-level** decisions
  and not on whole-variable `value_needed`. A pure accumulation such as
  `res[i] = res[i] + auxres` is value-needed as a variable yet emits no
  push. Treating it as one refuses every scatter-accumulate loop.
- `agen_emit_ii_loop`'s `fwd` half is the real primal at the forward
  position, and only a **recompute** at the backward one. At the backward
  position it must be filtered to scalar assignments. Re-executing array
  writes applies every accumulation twice, and **gradients stay
  bit-identical while this happens**. Only an array-state comparison
  catches it.
- `ii_recomputable`'s scalar rule is **live-in**, not "assigned
  elsewhere". A scalar reassigned in a later unrelated region is fine.
- `ii_array_intact` is the exact dual of
  `ii_body_has_escaping_array_write`. One asks whether a *read* is
  reachable after the loop, the other whether a *write* is. The
  **wraparound pass**, which walks a repeating body's earlier statements
  after its later ones, is mandatory in both.
- Classification must check the candidate loop's **own header**, not only
  its body. A `for i = 1:cur` header with `cur` retired each pass is
  re-run at the backward position against the wrong value.
- `agen_ii_covered_write_check`'s covered-kind tuple must list **every**
  kind. Missing one is the difference between "classified" and "the stack
  actually disappears".
- A local assigned two or more times with a read between the first and
  last assignment (`ii_versions_read`) has several live VERSIONS per
  iteration. Fusing or recomputing such a loop rebuilds the scalar from its
  last assignment only, so every read sees the final version. Both
  classifiers refuse it, except a self-accumulation `v = v + t`, which has
  one version. A register-tiled convolution reloads its weight scalar per
  tap; with the flag on, the gradient of its input came out wrong (relative
  error about 2) until this check. `ii_multiversion` is the witness.

- **Live-out scalars.** `:independent` fuses a loop's adjoint into the FORWARD
  position, so every adjoint it consumes must already exist there. The adjoint
  of an active scalar the loop assigns and later code reads is seeded only by
  that code's backward sweep, which runs after the forward position. Such a
  loop previously produced a wrong adjoint (about 1.5 relative error) in every
  version up to and including 0.4.5: a reduction loop whose accumulator is read
  after it, with a nonlinear local in its body (`a = a + xv * xv * w[ci]`
  followed by `z[t] = a`). `snap_ii_classify` and `agen_ii_classify` now
  compute the live-out set with `ii_escapes_nested` over every active local and
  accumulator. An accumulator that is live out is deferred to the backward
  position (`:mixed`, with the surviving-snapshot and own-array-write gates
  that every deferred kind carries). Any other live-out local keeps only its
  last iteration's value, so every fusing kind would hand its adjoint to the
  FIRST iteration of an un-reversed loop, and the loop is refused.
  `test/validate_liveout.jl` pins the four shapes (`liveout_*`) and sabotages
  both halves. No corpus kernel and none of the U-Net tiles changed class.

### Escape detection tracks program order

A flat "read anywhere else" test is unsound. A variable name can be reused
in an unrelated later loop, and a flat check reads that loop's own fresh
overwrite as an escaping read of the earlier value. A fresh overwrite
kills the dependency. `ii_kill_and_collect!` threads an alive-set in
forward order for exactly this reason, and it treats a kill inside a
possibly-empty loop as **not** guaranteed. The `ii_kill` corpus kernel
guards that rule and fails by about 40 percent if it is relaxed.

### Measured effect

Peak stack slots, with the flag off then on: `ttgc` 504 to 240,
`transformer` 2406 to 1095, `unet` 432 to 324. Every other corpus kernel
is unchanged, because it is dominated by loops with no value-needed local
scalar. Do not justify an extension to this machinery on breadth it will
not deliver.

## IV.14 `hvp_*` — Hessian-vector products

**Consumes** `kernel`, `active_map`, `lin_plan`, `sites`. **Produces**
`(hvp, initstacks)`.

This stage applies forward mode to `agen_*`'s own generated `Expr`. There
is no second `lin_plan`. `hvp_double_body` walks the generated statements
and inserts a tangent line before each one.

The new mechanic is stack shadowing. A `push!` of an active value gets a
paired push on a shadow stack named `<stack>_d`. A `pop!` gets a paired
pop.

`hvp_drop_unused_shadow_stack_allocs` removes a shadow whose primal stack
turned out unused. `agen_finalize_stacks` with `is_hvp = true` keeps the
two functions' signatures consistent, which matters because validation
code shares one `initstacks_*` across both the adjoint and the HVP call.

Naming reaches four levels here. `u` is the primal, `ud` its tangent, `ub`
its adjoint, and `ubd` the tangent of its adjoint.

## IV.15 `cgen_*` — GPU codegen

**Consumes** a plain kernel or a STADE-generated function, plus a backend
record. **Produces** `cuda_plan = (host, kernels)`.

This stage computes no derivatives. It is a loop-nest transform. It proves
which loops are data-parallel and splits each one into a device kernel
plus a launch call.

`cgen_ingest` accepts either input form. `cgen_from_kernel` takes a
validated kernel. `cgen_parse_generated` takes STADE's own output, which
has a trailing `return` and a wider vocabulary.

### Two hard safety gates

**Stack safety.** A loop containing a `push!` or `pop!` anywhere, at any
depth, is never split. LIFO order cannot survive concurrent threads. This
is why only `keep_push_pop = false` output is a GPU target: growable
stacks are host-only by construction.

**Race safety.** `cgen_device_assign` classifies each write.

- The index depends on the thread variable, possibly through a chain of
  scalar bindings, and the chain is injective. The write is safe as is.
- The index is thread-invariant or non-injective, and the write is an
  accumulation. It becomes an atomic add.
- The index is thread-invariant and the write is a plain replacement. This
  is refused with an error. No atomic fixes a replacement race.

- The index is injective in the thread variable for each fixed inner-loop
  value but the SITE collides with itself across threads: `xb[t + ci - 1]`
  under an inner serial loop over `ci` (the adjoint of a convolution).
  `cgen_race_write_arrays` only paired different sites, so a single site kept a
  plain read-modify-write and lost updates on a V100 (relative error about
  1.5 in the adjoint and 2 in the HVP). `cgen_write_self_overlaps` now pairs a
  site with itself. It counts only positive evidence: every dimension must be
  affine in the thread variable with a nonzero integer coefficient and an
  offset that moves with the loop through integer-scaled sums. A symbolic
  stride (`(ci - 1) * hw + t`, a channel-major layout whose threads cover one
  slice each), a gather, or an invariant offset leaves the verdict to
  `cgen_expr_injective_ok` as before. `test/validate_selfrace.jl` pins both
  directions and sabotages the check.

`cgen_expr_injective_ok` refuses `div`, `mod`, `rem`, `fld`, `cld`, `÷`,
and `%` outright. These collapse several thread indices onto one result by
construction. A two-times upsample's `div(oim1, scale)` maps adjacent
output positions to the same source row, and a plain write through it
silently loses a fraction of the accumulation on real hardware.

### Proving a loop parallel

Two gates decide whether a loop is independent. They share their parts and
differ in one place.

The parts:

1. `cgen_loop_scalar_synth` walks the body with `cgen_use_before_def` and
   refuses any read of a locally-assigned scalar before its own definition
   inside this body. This subsumes a self-assignment check, because a
   cross-iteration dependency can exist with no self-reference on the
   left-hand side. A local scalar that fails may still be safe if it provably
   converges to the same literal on every path, **and** that literal matches
   the value known coming into the loop. `known_consts` carries that entry
   from a preceding top-level literal assignment. The proof then injects
   `var = c` as the device kernel's first statement.
2. `cgen_array_ok_strict` accepts one written array. Any structural mismatch
   between a write index and a read index disqualifies it, unless one of
   three relaxations applies.
3. `cgen_array_ok_idiom` accepts one written array if it is **accumulate-only**
   or **consume-only** (next section).

The gates:

- `cgen_reduction_only_loop` is the **strict** gate: part 1 and part 2. The
  `fuse_ii_loops` classifiers (`snap_ii_classify`, `agen_ii_classify`) call it,
  and they must never see part 3. A wider answer there changes the AD output
  and breaks the equality that `stade_ii_plan_check` asserts. `idm_src_consume`
  and the ceiling in `validate_ii_coverage.jl` hold this line.
- `cgen_split_loop_gate` is the **GPU** gate: part 1, then part 2 or part 3
  for each written array, then the overlap and read-modify-write checks below.
  `cgen_body` and `jgen_body` call it. It returns `(synth, reason, array, idiom,
  saveonly)`; `reason` is `:ok`, `:scalar`, `:array`, `:overlap` or `:rmw`.

### The two idioms, and the contract for plain writes

Accumulate-only: every write to the array is `A[e] = A[e] + ...` and the array
occurs nowhere else in the loop. Iterations commute, and the emitter turns
every site into an atomic add. Consume-only: every occurrence is a read
`old = A[e]` closed by a write `A[e] = c` with nothing touching `A` between
them. An HVP twin statement between the two is allowed.

STADE does not prove that two threads plain-write different elements. It trusts
the source. The contract: **iterations of an offloaded loop own disjoint
elements for plain writes.** Four controls make the trust explicit.

1. The idiom classifiers work on source text alone, so they cover generated and
   hand-written code with no metadata.
2. `test/validate_idiom_oracle.jl` classifies the arrays of each independent
   PRIMAL loop (read-only, write-only) and requires the matching REVERSE loop
   to have the matching shadow class. It skips and reports a loop it cannot pair.
3. `test/validate_ownership.jl` runs every generated CUDA plan on the CPU
   through `test/ownership_shim.jl`, which records which thread read, wrote or
   atomically added each element of each launch. It reports `multi_writer`,
   `write_vs_other` and `read_vs_atomic`, independent of thread order, and it
   repeats the run with the threads shuffled. `idm_dup_write` must be flagged.
4. `test/validate_atomic_guarantee.jl` reads the emitted kernels and requires an
   atomic add at every site of an accumulate-only array that has two or more
   different index expressions.

`stade_gpu_report_file(path, backend)` returns one record per loop:
`(owner, loop_var, lo, hi, step, depth, verdict, reason, array, via_idiom)`.
`verdict` is `:kernel`, `:reduction` or `:host`. `reason` also takes
`validate_offload.jl` pins the refusals with it.

### A lone `mod` index (v0.5.57)

One shape that breaks the contract by construction is refused as well. An array written through an index built from the loop variable by `mod`
or `rem` alone (`j = mod(3 * t, n) + 1; u[j] = u[j] * a`) sends two iterations to one element once the trip count passes the modulus. Equal read and
write indices do not make the iterations independent there. `cgen_writes_collide_by_mod` finds the shape: the index, with its scalar definitions
substituted (`cgen_nested_scalar_defs` also reads definitions inside branches, as in the guard `if t <= nt` of a checkpointed segment), holds a `mod`
or `rem` of an expression with the loop variable, and holds no `div`, no array read, and no dimension that is the loop variable itself. The array
then passes only if it is accumulate-only (an atomic add serves it); consume-only is not enough, because the read-then-overwrite races. A `div`
beside the `mod` is the digit decomposition of a fused nest and keeps the decoded-digit proof. An index read from an array is the scatter contract
above and is not touched. The loop stays sequential (the serial track).

**The one-to-one proof (v0.6.1).** A periodic roll `y[mod(i, n) + 1] = x[i]` over `i = 1:n` has no collision: `m` consecutive integers have distinct
residues modulo `m`. `cgen_mod_one_to_one` proves it for the shape `mod(X, m) ± literals` with `X` the loop variable plus or minus integer literals
(coefficient one; `mod(2i, n)` stays refused), after substituting the scalar definitions. The proof holds when the trip count cannot pass the modulus:
literal bounds with `|hi - lo| + 1 <= m`, or `lo >= 1` literal with `hi` the same expression as `m` (step 1), or the mirror `hi >= 1`, `lo == m` for
the reversed sweep `n:-1:1` of the adjoint. A longer loop (`for i = 1:nt`), a bound that is not the modulus, and a strip-mined segment (its length `ck`
is a run-time value, so nothing proves it is at most `n`) are not proven, and stay sequential. The gate passes `bounds = (lo, step, hi)` of the loop to
`cgen_writes_collide_by_mod`. `test/validate_mod_collide.jl` holds the cases (kept: the roll, shifted and in place, literal short trip; refused: long
trip, literal long trip, stride two, checkpointed in place) and four sabotage runs (guard off, proof always true, trip count unchecked, modulus not
compared). `ck_index` and `ck_roll` of `ckpt_shapes.jl` are the V100 witnesses (plain and checkpointed, adjoint and HVP): `ck_index` must stay
sequential, `ck_roll` runs as parallel kernels. The device text of every corpus kernel is byte-identical before and after (2442 sections), so no corpus
loop changed; the proof only matters to a kernel written in this shape.

### Two refusals the trust needs

The contract above is trust, and two shapes break it provably. Both live in
`cgen_split_loop_gate` and both were found by `validate_ownership.jl` on
unmodified 0.4.4.

- `cgen_overlap_proven_arrays` (`:overlap`). Two plain writes to one array
  whose indices differ by a constant (`v[i]` and `v[i+1]`) land on one element
  from two threads. `cgen_offset_difference` decides this exactly; an index it
  cannot analyse stays trusted, so mpnn's three slices of one buffer still
  offload. Two additive writes are exempt, since they become atomic adds.
  `idm_overlap_plain` is the witness. Since 0.5.34 a condition alone no longer snapshots an array, so `idm_refuse_cond_read` keeps only its host forward loop; `idm_refuse_cond_read_nl` keeps the restores.
- `cgen_rmw_hazard_arrays` (`:rmw`). Reached through an index that is itself
  read from an array (a gather), a read-modify-write that no atomic add repairs
  (`m[n] = m[n] * 0.5 + x`), an undo from a stack, and an array that is both
  accumulated and plainly written. `ttgc`'s scatter and its stack undo are
  the witnesses; its host loops went from 6 to 18, deliberately.

CSE hides an accumulation behind a scalar (`t = A[e]; A[e] = t + x`).
`cgen_fold_accumulates` folds that back to `A[e] = A[e] + x` when `t` is used
once, so the loop offloads as an atomic add instead of being refused as a
read-modify-write. The kernel emitters fold with the same function.

`test/validate_plain_write_gate.jl` pins the verdicts, checks that the guards do
not touch mpnn, stencil_loss, transformer and the others, and sabotages each
guard in a fresh process: the ownership check must then flag the kernel the
guard protects.

### Save-only scalars (register-tiled loops)

A tile loop reassigns operand scalars once per tap, reading between the
assignments. The adjoint saves each scalar's old value before every
reassignment, so the first save of an iteration reads the value the scalar held
on ENTRY. `cgen_use_before_def` refuses that, and the whole forward
re-execution of a tiled convolution stayed on the host (reason `:scalar`).

`cgen_saveonly_synth` accepts such a scalar when four things hold, and seeds
it with `0.0` in `synth`:

1. every other read in the loop follows an assignment
   (`cgen_use_before_def(...; save_ok = true)`, where `save_ok` skips a bare
   `X_stack[i] = v`);
2. the loop body ends by pushing `v` after its last write
   (`cgen_ends_with_push`), so the reverse iteration starts from its own slot;
3. no later statement reads `v` before redefining it
   (`ii_escapes_nested(...; save_ok = true)`, called from
   `cgen_liveout_is_zeroed`);
4. every non-save read of `v` anywhere in the program sits inside a loop that
   writes `v` and is covered there (`cgen_saveonly_closed`).

Condition 2 is what separates the tile loop (offloaded) from the tap loop
inside it (never): a tap iteration's entry save carries the previous tap's
value, which the reverse of that previous tap reads. The seeded value fills only
slots nothing reads. An HVP keeps its twin scalar's saves in `<var>_stack_d`,
so `cgen_is_stack_name` accepts both spellings.

Controls: `so_tile` offloads completely in adjoint and HVP; `so_inner`,
`so_hostread` and `so_liveout` each break one condition and must stay on the
host. `validate_plain_write_gate.jl` sabotages conditions 2, 3 and 4 and the
ownership check, which runs the emulated kernels with a fresh scalar per thread
and compares against the CPU adjoint, must then fail (relative error 0.9 to 1.5).

### Snapshot elision gates all three relaxations

`cgen_array_private_to_loop` sees a snapshot save's read of an array as an
ordinary consumer unless `cgen_snapshot_save_dead` proves the element is dead
on arrival: overwritten later in the same statement list with nothing touching
the array in between. Getting this wrong does not produce wrong numbers. It
produces correct numbers computed on the host, which no oracle notices.

The scan cannot be an adjacency test. An adjoint puts the overwrite immediately
after its own save, but `hvp_double_stmt` interleaves every statement's shadow
twin with its primal, so in an HVP the overwrite sits two statements later.
mpnn is the witness: its adjoint offloaded every loop while its HVP left the
loops over graph edges and over graph nodes on the host, launching one kernel
per edge and per node.

One measured caveat, so nobody over-trusts this guard. Replacing
`cgen_snapshot_save_dead` with an unconditional `return true` -- eliding every
snapshot save, however live -- changes **nothing** across the corpus: all 47
kernels in both modes offload exactly as before, `halo_assembly` still refuses,
and every oracle stays green. Dropping only the intervening-touch check is
likewise inert. So elision *precision* is not what keeps an unsafe loop off the
device; `cgen_array_private_to_loop`'s index arithmetic is, and elision only
moves the reader COUNT that pattern 3 keys on. The conservatism in
`cgen_stmt_touches_array` is belt-and-braces against shapes the corpus does not
yet contain, not a load-bearing safety check -- treat a change there as a
correctness question to reason about, not one the test suite will catch for you.

That gives a load-bearing invariant, and `validate_offload.jl` now asserts it:
**an HVP must offload exactly as well as its adjoint**, because it is the
adjoint with every statement doubled -- same loops, same bounds, same snapshot
sites. Measuring only the adjoint hid this defect for as long as that file
existed.

### The three aliasing relaxations

**Array privacy** (`cgen_array_private_to_loop`). The pairwise check
treats every access to an array as one undifferentiated set, so it cannot
tell disjoint per-sub-loop slices assembled into a whole apart from a real
value recurrence. This proof accepts an array whose every access
decomposes into an outer-invariant base plus an inner loop's additive
index, matching one of three patterns: no pure-reader group at all, every
group covering the same sub-region, or cumulative assembly with one reader
and all writers strictly on one side of it.

**Loop-variable slicing** (`cgen_array_sliced_by_loopvar`). Every access
pins one fixed dimension to the candidate loop's own variable, so
iteration `i` touches only slice `[.., i, ..]`. This is the
multi-dimensional counterpart of an index reducing to `base + i`.

**Literal disagreement** (`cgen_indices_cannot_alias`). Two index vectors
that disagree at a position where both are integer literals address
different memory. `cb[1, i_node]` and `cb[2, i_node]` are separate
components of one vector field and can never alias.

### Backends

`cgen_backend_cuda`, `cgen_backend_amdgpu`, and `cgen_backend_metal`
return one `gpu_backend` record each. The record holds a suffix, a launch
macro, thread and block keyword names, a thread-index expression, an
atomic macro, an `allowscalar` macro, a source preamble, a default
precision, and a precision lock with its reason. Adding a fourth
launch-macro vendor means writing one such function and nothing else.

### Route gate and private seed kernel (v0.10.0)

**The problem.** The flow-matching loss (`benchmarks/flow_matching`) has 128 x 128 weight gradients. Each one has 4 output tiles and a sum of 65536 rows. STADE took the plain atomic kernel for them. Each kernel took 39 ms. The adjoint took 85.9 ms and the loss took 2 ms.

**The cause.** The twin route (tile kernels, or cuBLAS) runs when `tiles` reaches a quarter of the tile count that the layout wants (`okt`). `cgen_contraction_emit` multiplies `tiles` by the split of the sum (`cgen_contraction_splits`) only when `gate = true`. Until v0.9.x the call sites set `gate = isempty(resid) || a.conv`. A group with a residual atomic add in its seed kernel (a bias gradient) had `gate = false`. The comment at the call site gave the reason: the seed kernel had no split-reduce form for these atomic adds (mpnn_gather 3.4 ms against 1.5 ms).

**The rule.** `cgen_contraction_gate(resid, conv)` is the one function that both call sites use (`cgen_contraction_apply` for CUDA and `jgen_contraction_apply` for JACC). By default it returns `true` for every group, so every group counts the split. `STADE_TILE_GATE=0` restores the rule of v0.9.x. The tile counts and the 240-block target are V100 values. The switch lets you compare the two rules on another GPU model.

**The private seed kernel.** The seed kernel `<name>_a!` of a group now has a variant `<name>_a_p!` (CUDA, `shared_private = true`). It adds each small bias array in shared memory by block and adds the block result to the global array once. The helper `cgen_seed_launch_stmts` writes the launch. It uses the same host test as the plain kernels (`cgen_private_host_test`): the arrays fit in 8192 bytes, the launch has at least 32 threads for each element, and a straight-line array has 4 threads for each element in a block of 256. If a test fails, the host launches the old seed kernel. JACC has no shared memory, so its seed kernel does not change.

**Measured on the V100** (`benchmarks/contraction_gate/results`, `benchmarks/flow_matching/README.md`):

| Test | Old rule | New rule |
|---|---|---|
| fm_loss adjoint, nb=65536, n_h=128 | 85.93 ms | 12.94 ms |
| fm_loss adjoint, nb=32768, n_h=256 | 14.70 ms | 12.30 ms |
| mpnn_gather 1e5 | 2.73 ms | 2.79 ms |
| mpnn_gather 1e6 | 26.97 ms | 25.53 ms |
| transformer_block (3 sizes) | no change | no change |

Without the private seed kernel, the new rule made mpnn_gather 1.8 times slower at 1e5 (4.94 ms, PF20). The private seed kernel is the part that keeps it at the old time.

**The cuBLAS error is not in STADE.** `CUBLAS_STATUS_NOT_INITIALIZED` on shapes such as 18 rows and a 65536-long sum comes from `libcublasLt.so.12` in the system path `/softs/nvidia/hpc_sdk/.../math_libs/lib64`, which the job `LD_LIBRARY_PATH` lists. The probe `benchmarks/contraction_gate/cublas_probe.jl` (PF21) passes all shapes when these entries are removed. The kit option `build_job.py --clean-ld` removes them for the runs of a job. The permanent fix is in `cluster_env.sh`.

**Byte identity.** With the default rule, the generated text of 2466 corpus sections (adjoint, adjoint with fusion, HVP; CUDA and JACC) changes only where a seed kernel or a gate changes: `transformer.jl` (CUDA, private seed kernels) and the new corpus kernel `fm_loss.jl`. With `STADE_TILE_GATE=0` the text of v0.9.x returns, except for the private seed kernels.

**Tests.** `julia test/validate_seed_private.jl` (the private seed kernel: cases that must and must not privatize, and three launch guards with sabotage). `julia test/validate_contraction_gate.jl` (the route cases for both backends, the rule, and three sabotage cases). The CPU shim `test/ownership_shim.jl` now runs a launch with dynamic shared memory as a block of threads, honours byte offsets of shared arrays and has an atomic add on shared memory.

## IV.16 `jgen_*` — JACC codegen

JACC.jl is not a `gpu_backend` value. Its programming model differs: a
plain indexed function plus `JACC.@parallel_for range=N`, with the vendor
chosen later through Preferences.jl. So it gets its own prefix, and it
reuses `cgen_*`'s backend-agnostic front end directly.

Two consequences follow from deferring the vendor choice.

- Precision is not locked, because STADE cannot know which backend will
  run the output.
- Stacks allocate through `JACC.zeros`, the only documented portable
  allocator. There is no `undef`-style JACC allocator, so this zero-fills.
  That is harmless in practice, because every element is overwritten by a
  push before its first read.

JACC splats its launch arguments into the kernel. A kernel with more than
`jgen_max_splat_args()` (32, Julia's `MAX_TUPLE_SPLAT`) free variables fails to
compile (`jl_f__apply_iterate`; `ttgc`'s HVP loop takes 42, measured on a
V100: 25 compile, 42 do not). Until v0.4.16 `jgen_body` kept such a loop on the
host. That was correct only by accident: a scalar adjoint promoted to a
one-element device array (`dtbd`) was still updated by host code, which died with
`+(CuArray, Float64)`. Now `jgen_kernel_def` packs the free variables into one
tuple parameter (`__jargs`), unpacks them first, and `jgen_launch_expr` builds
the tuple in its own host statement. A kernel at or below the limit is emitted
exactly as before. `validate_backend_agreement.jl` compares the unpacked count
with the CUDA kernel's argument count.

JACC also has no `allowscalar` escape hatch, so a reduction result cannot
be written back to a device array with a plain host assignment.
`jgen_reduction_writeback_kernel` synthesizes a `range=1` kernel instead.

### JACC split twin, warp atomics and async launches (v0.4.71)

Three passes run in `stade_jacc` after `dead_scalars` and before `cgen_inbounds_wrap`. Each has a keyword that restores the v0.4.70 text exactly.

**Measured cause (V100, JACC 1.3.1).** Atomic adds dominate the slow JACC kernels: 53 to 83 percent of the time in `unet2`, `transformer_block` and `mlp3_push`. The access pattern comes second. Launch overhead (the stream sync after every default launch) costs 2 to 7 percent.

1. **Warp atomics** (`warp_atomics`, default true; `jgen_warp_atomics`). Lanes of one warp that add to the same index first sum their values with a shuffle. One lane then issues the atomic. The fast method is typed on `CUDA.CuDeviceArray`. Other array types fall back to `Atomix.@atomic`. Float sums reassociate, so the last bits change. A static gate keeps the helper off sites whose address cannot be equal in all 32 lanes. `jgen_warp_classes` gives each scalar of a kernel one of four classes: `:U` (no launch index in it), `:S` (constant on runs of lanes: `div` of a lane-dependent value by a uniform one), `:D` (differs between adjacent lanes: affine in the launch index, or `mod` of it, plus `:U` or `:S` terms) and `:X` (anything else, such as a read at a lane-dependent position). `jgen_warp_rewrite` skips a site only when the class of its index is `:D`. A wrong class costs speed and never correctness, because the helper is exact for any addresses. Without the gate, `euler2d_step` (36 scatter sites with one address per lane) was 33 to 59 percent slower than v0.4.70. Measured before the gate (V100): `unet2` 142.3 to 37.75 ms, `transformer_block` 123.0 to 45.9 ms, `mlp3_push` 5.985 to 0.979 ms.
2. **Split twin** (`split_reduce = L`, default 16; 0 or 1 is off; `split_fallback = 8`; `split_min_inner`, `split_max_out`, `split_coalesce`; `jgen_split_apply`). `jgen_split_apply` reuses `cgen_split_kernel` with `style = :jacc`. The twin runs with a `JACC.launch_spec(; threads, blocks, shmem_size)`. It uses `JACC.shared` for the lane partial sums and `JACC.sync_workgroup()` for the barriers. The kernel gets the global indices `(i, j)`. The range is padded to whole blocks, and the kernel returns early for `i > M`. JACC swaps the 2-D axes when `M < N`, so the emitter keeps `M >= N` and `L <= 32`. The host takes the twin only when the trip count of the outer loop is in `[1, split_max_out]`, the maximum inner trip count is at least `split_min_inner`, and all strides are nonzero. A guarded `try` falls back to the `split_fallback` twin, and then to the plain launch, when CUDA.jl raises "Block register count exceeds device limit" or the driver raises `OUT_OF_RESOURCES`. Only the CUDA backend has real shared memory, so the twin launch is gated by a runtime check of the backend name. Measured prototypes: 3.57 to 0.27 ms (n=2048, L=16) and 8.65 to 1.59 ms (n=5120, L=8).
3. **Async launches** (`jacc_async`, default false; `jgen_async_launches`). Adds `sync = false` to every `JACC.@parallel_for` and `JACC.launch_spec` of the host function. Measured (V100, adjoint, after items 1 and 2): 2 to 7 percent for `unet2` and `transformer_block`, 8 to 33 percent for the stencil kernels, 17 to 47 percent for `mlp3_push`. The default stays off because the generated host function then returns before the kernels end. A read of a device array from the host waits by itself. A caller that times the call without its own synchronize would measure the launches only. The CUDA text behaves this way already.

`mlp3_push` kernels have one thread per weight element and no inner loop. The split twin does not apply to them. Warp atomics do.

Pass `split_reduce = 0, warp_atomics = false` (and leave `jacc_async` at false) to get the v0.4.70 text. The corpus text survey (644 files, CUDA and JACC) confirmed this is byte-identical. By default no CUDA file changes. 194 of 322 JACC plans change: 150 with warp calls only and 44 with a twin in 22 kernels.

Measured on the V100 (41 cases, adjoint, defaults): the geometric-mean gap to JAX falls from 3.04 to 1.88. `mlp3` 13M 11.42 to 0.95 ms, `mlp3_push` 79M 54.3 to 4.4, `unet2` c16_n256 284 to 42, `transformer_block` d512 123 to 38.7. No case outside the contraction kernels changes by more than 3.4 percent, which is the noise of a kernel whose text is unchanged. `transformer_block` stays 11.5 to 39 times JAX.

`validate_corpus_gpu` has `jacc_split_reduce`, `jacc_split_min_inner`, `jacc_split_max_out`, `jacc_warp` and `truth` keywords. `truth = true` accepts a result that the Float64 CPU comparison rejects when its error against a 192-bit BigFloat run is within `max(rtol, 20 * CPU error, 1e-10)`. Use it for `unet`, `transformer` and `so_tile`, whose CPU result is itself off by 1e-12 to 1e-11.


### JACC contraction tile twin (v0.4.72)

The weight-gradient kernels of `transformer_block` and `unet2` were the slow JACC kernels left after v0.4.71: plain `JACC.@parallel_for` kernels with one thread per output and a long inner loop. The CUDA path already tiles these (`cgen_contraction_emit`: a 64 x 64 tile per block of 16 x 16 threads, 4 x 4 outputs per thread, split-K for long inner lengths). v0.4.72 runs the same recognizer and emitter on JACC (`jgen_contraction_apply`, keyword `jacc_contraction`, default 256, 0 is off, 1 forces every shape the recognizer accepts).

**How the CUDA kernel becomes a JACC kernel.** `jgen_split_pseudo` recasts the plain kernel in the CUDA kernel's form, so both targets tile exactly the same loops. The emitted kernel is then recast by `jgen_contraction_recast`:
- `threadIdx` and `blockIdx` come from the global indices `(i, j[, k])` that JACC hands to the kernel: thread = `mod(g - 1, 16) + 1`, tile = `div(g - 1, 16) + 1`.
- The one dynamic shared array is `JACC.shared(__jsh)`. `__jsh` is a scratch vector of the needed length; JACC copies it into dynamic shared memory at offset 0 (one shared array per kernel).
- `sync_threads()` is `JACC.sync_workgroup()`.
- The recast refuses (and the plain kernel stays) when any of `threadIdx`, `blockIdx`, `blockDim`, `gridDim`, `CuDynamicSharedArray`, `sync_threads` or `CUDA` is left in the text.

**JACC 1.3.1 launch facts that shape the design** (read in the cluster source).
- A 2-D `launch_spec` launch swaps the two axes when `M < N`, even with explicit `threads`, and the wrapper returns early for indices past `M` or `N`. A thread that skips a barrier hangs the block. So the dimensions are whole blocks, with the larger count first. The kernel receives `__jsw` (1 when the host exchanged the axes) and picks the row and column tile from it.
- The 3-D launch `(L, M, N)` honors the spec's threads and blocks and does not swap. Split-K and batched products use it; the third axis is the piece or batch number.
- A launch passes at most 32 arguments (`jgen_contraction_max_args`). JACC calls `f(i, j, k, x...)` and Julia infers a splat only for at most 32 elements; a longer one is a dynamic call (`jl_f__apply_iterate`) that fails with `InvalidIRError` on a device. A doubled HVP seed kernel carried 33. A group with any launch above the limit stays plain. The error cannot show on the CPU stand-in; the V100 corpus run found it.
- A block is 256 threads and the shared array is at most 48 KB (checked when the text is made), so a launch cannot fail for resources and the twin needs no fallback. An adjoint group overwrites its seeds, so a fallback after a failed launch could not be exact.

**Where it runs.** The twin is gated at run time by `__stade_jcu` (the backend name contains `CUDA`); any other backend runs the plain kernel from the `else` branch. Pass order in `stade_jacc`: dead scalars, `jgen_contraction_apply`, `jgen_split_apply`, `jgen_async_launches`, warp atomics, inbounds. Tile kernels (those with a `__jsh` parameter) are excluded from the warp pass: when it rewrote the tile epilogues the CPU stand-in results disagreed, and the launch check now requires the tiled kernels to keep their plain atomics.

`jacc_contraction = 0` gives the v0.4.71 text byte for byte (survey: 644 of 644 files identical). `split_reduce = 0, warp_atomics = false, jacc_contraction = 0` gives v0.4.70.

**Measured on the V100 (JACC 1.3.1, adjoint device time, plain JACC from v0.4.71 to v0.4.72).**

| case | primal | adjoint |
|---|---|---|
| `transformer_block` d512_T512 | 9.3 to 2.17 ms | 39.7 to 6.99 ms |
| `unet2` c32_n128 | 3.27 to 4.08 ms | 37.8 to 23.1 ms |
| `mlp3`, `mlp3_push` 13M | unchanged | unchanged |

`unet2` has a cost: five of its forward contractions get slower as tiles (kernels 1, 2, 4, 11, 12: for example 848 to 1170 us), one gets faster. The adjoint gain is 14.7 ms against a forward loss of 0.8 ms, so the net is positive, but the forward threshold is not tuned for JACC. `jacc_contraction` raises both thresholds together.

**Corpus coverage is thin by nature.** Only `transformer` tiles in the corpus (24 adjoint and 22 HVP tile kernels on JACC), even with `jacc_contraction = 1`. The 137 unit cases of `validate_jacc_contraction.jl` (CUDA test shapes, run on the CPU stand-in) cover the other shapes. The V100 corpus run forces the twin for 28 corpus kernels, adjoint and HVP, with `truth = true`.

Tests: `julia validate_jacc_contraction.jl` has three phases. `units` compares the twin with the plain kernel for every case of `validate_contraction.jl` and `validate_adjoint_contraction.jl` on a CPU stand-in for JACC and CUDA (coroutine blocks, barriers, `JACC.shared`, 1-D, 2-D and 3-D launches, a conflict log and an early-return log). `launch` checks the geometry (axes, whole blocks, exchange), the shared memory, the backend test, and the 32-argument boundary (pad a kernel with unused arguments so launches sit at 32 and 33). `sabotage` applies 25 one-line edits of the source, each of which one check must catch. Run the phases in separate processes (`uslice`, `slice`); the whole file under `GC.enable(false)` needs several GB.

### JACC dead stores and tile fill (v0.4.73)

Two changes to the JACC path, both generic. Neither names a kernel.

**`jacc_dead_pops` (default on).** The CUDA path has always run `cgen_dead_pops` first (`stade_gpu`, under `dead_scalars`): an `Expr` to `Expr` pass that deletes the restores of a scalar that the reverse sweep overwrites before it reads them, and the stores into a stack that no read has the index formula of. `stade_jacc` did not run it. A taped forward sweep therefore kept one `s_stack[...] = s` store per iteration of its inner loops (`unet2` kernel `b_11`: 7 stores per thread against 1 in the CUDA text), and those stores also hid the contraction shape from the tile recognizer, so 10 forward kernels stayed plain. `stade_jacc` now runs the pass first, under `dead_scalars && jacc_dead_pops`, given `init_hosts` (the `initstacks_*` function of the adjoint, which says which arguments are stacks).
- `stade_jacc_file` reads the `initstacks_*` functions of the bundle. When two functions that take stacks share one `initstacks_*` it passes nothing (the same rule as `stade_gpu_file`: neither may change the shared allocation). `stade_validate_jacc_file` and `validate_corpus_gpu.jl` pass `gen_out.initstacks`.
- `stade_jacc(expr)` called without `init_hosts` does nothing new: the pass needs to know the stacks.
- The pass shrinks no allocation (CUDA's `cgen_dead_stack_apply` does that; it is not ported).
- `STADE_DEAD_POPS=0` switches the pass off for both backends.

**`jacc_tile_fill` (default 64).** The 64 x 64 forward twin of v0.4.72 ran slower than the plain kernel when the product has a short side: a 32-channel convolution fills half of every tile (`unet2` kernels 1, 2, 11, 12; the CUDA path has 16 and 32 wide variants, the JACC twin does not). The run-time gate of a forward twin now also requires `min(M, N) >= min(cmin, jacc_tile_fill)`. The adjoint groups and the batched products keep their gates. `jacc_tile_fill = 0` is the v0.4.72 gate.

Restore keywords: `jacc_dead_pops = false, jacc_tile_fill = 0` gives the v0.4.72 text (survey: 322 plans, identical); `jacc_contraction = 0` as before.

**Measured on the V100 (JACC 1.3.1), `unet2` c32_n128.**

| text | primal | adjoint | device busy, adjoint |
|---|---|---|---|
| plain, v0.4.72 | 3.66 ms | 37.8 ms | |
| plain, dead pops on | | 30.7 ms | |
| twin, v0.4.72 | 5.09 ms | 26.4 ms | 23.13 ms |
| twin, dead pops on | 4.8 ms | 20.3 ms | 17.64 ms |
| twin, dead pops on, fill 64 | 3.91 ms | 19.1 ms | 16.60 ms |

Gradient sums and the number of changed elements equal the plain text in every row. `transformer_block` has no stack stores to remove and its forward products are wider than 64: the text of the gate changes, the launches at the bench size do not.

Tests: `julia validate_jacc_dead_pops.jl` has four phases: `units` (stack stores before and after for every case of `validate_dead_pops.jl`, the restore keywords, `dead_scalars = false`), `file` (the file driver, shared `initstacks_*`), `fill` (a forward product with a short side: plain at fill 64, twin at fill 0, equal outputs on the CPU stand-in) and `sabotage` (8 edits of the new code). The pass itself is checked by `validate_dead_pops.jl`; its runs on a device by `validate_corpus_gpu.jl`.


### Test cost (v0.4.74, tests only)

`src/STADE.jl` is the text of v0.4.73. Three changes to the test tree cut the time of a full validation; none of them weakens a check.

**Sabotage runs stop at the first failure.** `test/sabotage_run.jl` holds `sab_read(script)`, which every sabotage loop now calls in place of `read(pipeline(...))`. It reads the output of the sabotaged process as it appears. The first line that starts with `FAIL` ends the run: the case is caught and the checks after it can add nothing. A run that never prints `FAIL` is read to the end, so a case that is NOT caught still runs every check, and `NOT CAUGHT` is reported as before. `SAB_NOFF=1` reads to the end in every case.

**One phase per sabotage case.** Eight test files run several check phases for each sabotaged copy (`validate_colblock`, `_cublas`, `_gather_periodic`, `_rowblock`, `_jacc_split`, `_jacc_dead_pops`, `_split`, `_reuse_stored`, and `_conv_contraction`, `_merge_accum`, `_primal_outputs`). `sab_phase_sum(file, label, phases)` runs the phase that `test/sabotage_phases.tsv` names for that case, and every phase when the case has no entry. `SAB_ALL_PHASES=1` runs every phase for every case. The table is written by `julia sab_phase_map.jl OUT.tsv LOG...` from a run with `SAB_MAP=1 SAB_NOFF=1`: each phase runs alone and prints `SABMAP` lines (failures, seconds); the fastest phase that fails is the entry. Run it again after a case or a phase changes. A stale entry can only select a phase that no longer catches the case, and that shows as `NOT CAUGHT`. A new case has no entry and runs every phase until the table is refreshed.

**Slices of the long tasks.** `validate_corpus_flags.jl`, `validate_zerotrip.jl`, `validate_shared_private.jl` and `validate_ownership.jl` already take kernel names as arguments; a chain task runs a share of the corpus (every k-th kernel of the sorted list). `validate_split` and `validate_reuse_stored` run `phases = (:units,)` in one task and `slice = a:b` of the sabotage cases in others. The layout is built by `rome/chain/mk_chain2.py` and `plan74.py` of the bench kit (not part of the release); the release carries only the pieces above.


## IV.17 `val_*` — the oracles

**Consumes** a kernel, its generated code, and a baseline. **Produces**
`(ok, max_rel_err, trials)`.

Four oracles run per kernel.

1. **Tangent.** A direct JVP check against central finite differences of
   the primal.
2. **Adjoint.** The dot-product identity `<y, J*x> == <J'*y, x>`,
   evaluated with `val_finite_diff_check` on a scalar closure.
3. **HVP.** The same JVP oracle applied one layer out, against the adjoint
   instead of the primal.
4. **Exact tangent-versus-adjoint identity.** The same
   `<Yb, J*Xd> == <J'*Yb, Xd>`, computed from the two generated codes
   directly with no finite differences at all.

The first three carry an epsilon and cap out near `1e-8`. The fourth
agrees to about `1e-15` and carries no epsilon. It catches systematic
adjoint errors two orders of magnitude below what finite differences can
see.

The fourth oracle does **not** validate the tangent. A bug shared by both
generated codes cancels in the identity. It complements the other three
and replaces none of them.

### What a GPU parity pass has to mean

`stade_validate_gpu_file` and `stade_validate_jacc_file` take
`mode = :adjoint | :hvp`. The HVP argument layout -- the whole adjoint list,
then one `(tangent, tangent-of-shadow)` pair per float argument -- cannot be
derived from `sig.kinds`, so `val_gpu_call_args` and `validate_corpus_gpu.jl`'s
`gval_build_call` both reimplement it. Two arrays of equal length swapped
between those slots raises nothing anywhere; `validate_gpu_arglayout.jl` pins
the two against the generated signature, position for position, with no GPU.

The parity script compares the device result to a **BigFloat truth**, not
to the Float64 CPU result. The Float64 CPU code is itself off the exact value
(3e-12 on the U-Net HVP, up to 1e-10 on the transformer HVP, measured with
192-bit BigFloat), so a device-vs-CPU difference adds two roundings and used to
pass or fail by draw, on stock v0.4.10 as well. The script runs the same CPU
code in BigFloat on the same inputs. The run gets one verdict. It passes when
the worst device error against that truth, over the trials, is at most 20 times
the worst CPU error over the same trials, or at most an absolute ceiling of 1e-10,
and never below the atomic-count `rtol`. The device does not round like the host
(its libm, fused operations, the order of an atomic sum), so its error is not a
multiple of the host's. Over 64 V100 runs (8 draws of four large kernels, adjoint
and HVP, 192 trials) the per-trial ratio ran from 0.01 to 87. Judging each trial
against its own CPU error failed one transformer HVP draw deterministically
(3.7e-12 against a worst CPU error of 7.7e-13). With the verdict above, 63 of the
64 runs pass on the 20x bound and the other passes on the ceiling. The ceiling is
a single constant, `truth_ceiling`, in `val_gpu_parity_script`. A gap above it
is no longer rounding. If the BigFloat run throws, that trial falls back to the
device-vs-CPU comparison with `rtol`. The stack comparison stays exact. The JSON line carries `truth_trials`
(trials that had a truth), `tr_cpu` and `tr_gpu` (worst errors against it).
`validate_gpu_truth.jl` pins the criterion without a GPU: it makes the device
side a copy of the host side, so the script must pass, and then changes one
element, so the script must fail. It also pins the verdict itself with seven checks: a lucky CPU draw,
a heavy draw below the ceiling, a gap of 1e-8, one catastrophic trial, the sharp edge of
the ceiling, a kernel whose own CPU error is 1e-10, and empty trial data.

The parity script also reports `stack_max_rel_err`, the worst difference between
the host stacks and the device stacks. It is informational and is not part of `ok`.
The script zero-fills the float stacks before each run. Without that, a slot that
nothing writes held allocator garbage, and the value changed between runs (a fused
`ttgc` HVP gave 1.0 in one run and 5e-16 in the next, on 0.4.7 as well). A nonzero
value now means a written slot differs. A nonzero value does not mean a wrong
gradient. `retire_if` reads 1.0 on a V100 with an exact gradient (adjoint and HVP):
62 of 184 slots of `t_stack` differ. The device forward kernel runs each
(`i_l`, `i_r`) pair in its own thread, and `t` starts at 0.0 there, while the CPU
carries `t` over from the earlier pair. `t` is overwritten before any derivative
expression reads it, so the restored value is not read. This is the same class as
`cellscatter` (a slot written from a host scalar that the device did not keep).
The exact gradient on every trial is the evidence, not a proof. Treat such a value
as a finding to read, not as a failure. `validate_gpu_stack_compare.jl` checks the
comparison with no GPU, with a sabotage run.

A parity run also has to have done something. Counting elements *compared* is
not enough: an all-zero integer draw leaves every array at its baseline length
while collapsing every loop bound to zero trips, so the arrays are compared,
they match, and a run that executed no device code reports a pass -- measured
live at 416 elements compared and `max_rel_err = 0.0`. What is counted instead
is elements the CPU reference actually **wrote**, and a run that wrote none is
reported `vacuous` rather than `ok`.

### Baselines

`val_generate_baseline` draws random integer arguments and random float
values, then writes them to a YAML file so a run is reproducible. The
generator gates each candidate draw on the `keep_push_pop = false`
`initstacks_*` call, so a dimensionally incoherent draw is redrawn
automatically. This is generic and needs no per-kernel annotation.

It catches only the loud class of bad draw. A valid-but-wrong shape, such
as `d != h * dk` in an attention kernel, has to be prevented by deriving
the relation **in the kernel body** instead, which makes the bad state
unrepresentable.

---

# Part V. Glossary

Terms are grouped by the part of the system that uses them. Within a
group they run roughly in the order a reader meets them.

## V.1 Automatic differentiation vocabulary

**Automatic differentiation (AD)**
A method that computes exact derivatives of a program by composing the
known derivatives of its elementary operations. It is not symbolic
differentiation and it is not finite differences.

**Source transformation**
An AD implementation strategy that reads source code and writes new source
code. The alternative is operator overloading, which builds the derivative
program at run time inside a custom number type. STADE is a source
transformation tool.

**Primal**
The original, underived kernel and its values. In generated code the
"primal line" is the copy of the original statement, and the "primal
value" is the value the original program held at that point.

**Independent**
An input the derivative is taken with respect to. `parse_infer_indep_dep`
derives this set as every float-kinded argument.

**Dependent**
An output the derivative is taken of. STADE derives the same set, because
a kernel writes its outputs into its float-kinded arguments.

**Active / activity**
A variable is active when its value depends on an independent. An inactive
variable carries no derivative and gets no generated shadow line.
`act_analyze` computes the whole map.

**Taint**
The propagation mechanism activity analysis uses. Activity spreads forward
from the independents through assignments, the way a taint spreads.

**Shadow variable**
The companion variable holding a primal variable's derivative. STADE uses
three suffixes. `ud` is a tangent shadow, `ub` an adjoint shadow, and
`ubd` the tangent of an adjoint shadow, which appears only in HVP code.
The generated names come from `tgen_shadow` and `agen_shadow`.

**Tangent, forward mode, JVP**
Three names for the same thing. Propagate a chosen input direction forward
through the program. One pass yields `J * Xd`. Generated function suffix
`_d`.

**Adjoint, reverse mode, VJP**
Propagate a chosen output direction backward through the program. One pass
yields `J' * Yb`, which for a scalar output is the whole gradient.
Generated function suffix `_b`.

**Seed**
The vector you start a sweep with. `Xd` seeds a tangent sweep and `Yb`
seeds an adjoint sweep. Inside `agen_distribute!` the word also means the
sensitivity arriving at one node of the derivative tree.

**Sweep**
One traversal of the program. An adjoint function contains two: a forward
sweep that replays the primal and saves values, then a backward sweep that
accumulates derivatives in reverse order.

**Local partial derivative**
The derivative of one elementary operation with respect to one of its own
arguments, treating the others as constants. `der_partials` returns the
list for each operator.

**Linear operation**
An operation whose local partials hold no variable, so it never needs its
operands' values saved. STADE treats addition, subtraction, a product with
exactly one non-literal operand, and a quotient with a literal denominator
this way. Everything else is nonlinear for snapshot purposes.

**Accumulation, pure accumulation**
A write of the form `x = x + something`, where the left-hand side appears
only under linear operators. Its derivative with respect to its own old
value is exactly 1, so it needs no snapshot and its shadow must not be
reset. `agen_is_pure_accumulation` detects it.

**Hessian-vector product (HVP)**
`H * v`, the action of the second-derivative matrix on a vector. Generated
function suffix `_hv`.

**Forward-over-reverse**
The way STADE computes an HVP. Apply forward mode to the already-generated
reverse-mode code. This composes because reverse-mode output is
straight-line replay code.

**Oracle**
A check that decides whether generated code is correct. STADE has four,
described in section IV.17.

## V.2 Kernel and intermediate-representation vocabulary

**Kernel**
The frozen record `(sig, body)`. In loose speech it also means the input
Julia function, and in GPU sections it means a device kernel. Context
disambiguates.

**`sig`**
The record `(name, args, kinds, independents, dependents)`.

**`kinds`**
`Dict{Symbol,Symbol}` mapping every variable to one of `:scalar_float`,
`:scalar_int`, `:array_float`, `:array_int`. Inferred from usage by
`shape_infer`, never from a type annotation.

**Kind, shape**
Used interchangeably in the source for a variable's inferred category.
"Shape" never means array dimensions in STADE.

**Statement, statement list**
The frozen statement shape: `:assign`, `:for`, or `:if`. A statement list
is `Vector{NamedTuple}`. `:while` is deliberately unsupported.

**Stage prefix**
The two-to-four-letter prefix every function name carries, such as `snap_`
or `agen_`. It replaces namespacing, because the file has no submodules. A
cross-prefix name collision is a bug.

**Root kernel**
In a multi-kernel file, the kernel no other kernel calls. `inl_*` inlines
everything into it, and it is the one STADE differentiates.

**Inlining**
Splicing a callee's body into its call site. `inl_*` does this on raw
`Expr` before parsing, so every later stage sees one flat function.

**`lin_node`, `lin_plan`**
The derivative tree. A node is a `:leaf`, a variable read or literal, or
an `:op`, a rebuilt call with its partials and children. `lin_plan`
mirrors the statement list with a tree attached to each `:assign`.

**Trip count**
The number of iterations a loop runs, written `div(hi - lo, step) + 1`.
`cgen_trip_count` builds the raw form and `agen_size_trip_count` builds a
zero-clamped form for use inside size sums.

**Zero-trip loop**
A loop whose bound has fallen at or below its start, so it runs zero
times. Six separate STADE analyses have mishandled this shape and produced
silently wrong gradients. `validate_zerotrip.jl` exists to force it.

**Retire, retired**
A loop bound that shrinks across passes until the loop stops running.
Multigrid coarsening is the canonical source of retired bounds.

**Ragged**
A loop whose trip count varies across executions of the same loop, because
its bound is reassigned by an ancestor. The opposite of rectangular.

## V.3 Reverse-mode memory vocabulary

**Snapshot**
A saved copy of a value that the forward sweep is about to destroy and the
backward sweep will need. STADE's term for what other AD literature calls
a tape entry.

**Snapshot site**
The record `(kind, array, at)` naming one place a snapshot happens. The
four kinds are `:value`, `:array`, `:branch`, and `:tripcount`.

**Stack**
The vector a snapshot kind's values live in, named `<var>_stack`,
`branch_stack`, or `tripcount_stack`. Allocated by `initstacks_*`.

**Tape**
The classical AD name for the same storage. STADE's source prefers
"stack". The two mean the same thing here.

**Push, pop**
Writing a snapshot during the forward sweep, and reading it back during
the backward sweep. Under `keep_push_pop = false` both become indexed
array accesses, and the words survive as the names of the operations.

**TBR analysis**
To-be-recorded analysis. The classical name for deciding which values a
reverse sweep needs. STADE's `snap_*` stage is the equivalent, and the
source calls it "the TBR-equivalent check".

**`value_needed`**
The whole-variable layer of TBR. A variable is value-needed when its value
feeds some local partial derivative anywhere in the kernel.

**Site-level TBR**
The refinement of `value_needed` to a per-write decision. It is
unconditional, not flag-gated. Site-level decisions must always be a
subset of the whole-variable set.

**Site key**
`agen_site_key(body, idx[, bv])`, a structural identity for one snapshot
site, built from the body object's identity and the statement index. Push
and pop sites are matched by this key and **never** by a running counter,
because the two sweeps visit sites in different orders.

**Exempt variable**
A value-needed variable that still needs no stack, because it is written
once, outside any loop, with no earlier read. `agen_exempt_vars` computes
the set.

**Block-boundary push**
One push at the entry of a nested block, covering a scalar that block
writes and outer code reads, replacing one push per iteration. It reduces
stack traffic and, more importantly, keeps a loop splittable for the GPU
stage.

**Boundary kill**
The retirement of the individual sites a block-boundary push replaces.
`snap_boundary_kill_vars` and `agen_boundary_kill_vars` must agree exactly
or push and pop counts desynchronize.

**Branch flag**
The integer 1 or 0 a `:branch` snapshot stores, recording which arm of an
`if` the forward sweep took. The backward sweep replays the record instead
of re-evaluating the condition. Under `keep_push_pop = true` it is pushed after the arm's body.

**Unsafe integer variable**
An `Int64` variable that is evolving state rather than a recomputable
value. Seeded by self-reference and closed under dependency. Members are
never hoisted or recomputed.

**Dead loop-entry scalar**
A scalar whose value from the previous iteration reaches the top of a
block but is always overwritten before any read. `norm_*` inserts an
explicit reset for it, so the GPU stage does not mistake the block for
loop-carried.

**`ectx`**
The emission context `NamedTuple` threaded through `agen_forward_body` and
`agen_backward_body`, carrying `keep_push_pop`, `loop_ctx`, `layout`,
`push_pop`, and `ii_plan`. Any new snapshot-exclusion mechanism must go
through `agen_ii_override_ectx`, because `agen_push_pop_source` reads
`ectx.push_pop` and modifying `value_needed` alone is silently ignored.

**`loop_ctx`**
The stack of enclosing loop frames at an emission point, outermost first.
Each frame carries `var`, `lo`, `hi`, and `step`.

**Stack mode, indexed mode**
The two storage strategies. Stack mode is `keep_push_pop = true`, growable
vectors with `push!`/`pop!`. Indexed mode is `keep_push_pop = false`,
pre-sized vectors with closed-form indices. Only indexed mode is a GPU
target.

**Local position**
The 1-based offset of one occurrence within its own loop nest, built by
`agen_local_position`. The outermost frame is the fastest-varying digit.

**Stride**
The product of trip counts of every loop frame more nested than a given
frame. It is that frame's stride among the inner frames.

**Local multiplicity**
The product of all enclosing frames' trip counts, so the total number of
slots one occurrence needs.

**Base offset**
The running sum of earlier occurrences' multiplicities on the same stack.
A site's index is `base_offset + local_position`.

**Tier A**
A stack whose index is computable in closed form from kernel arguments and
the site's own loop nest.

**Tier B**
A stack whose index is not, because some loop's bound is reassigned inside
an ancestor loop. Resolved into prefix, total, and value tables rather
than refused.

**Ragged block**
The unit Tier B resolution works on: one ancestor loop whose iterations
each contribute a different number of slots.

**Prefix table**
`prefix_<stack>_<block>`, holding each ancestor iteration's starting
offset into the stack.

**Total**
`__tot_<stack>_<block>`, the sum of all iterations' contributions, so the
stack's full size.

**Value table**
`val_<scalar>_<block>`, holding each ancestor iteration's value of a
block-local scalar that an offset or size formula reads. Required because
a bare in-scope read is unsafe: reverse-order emission can place a lookup
before the scalar's own recompute.

**Tainted stack**
A stack no block could resolve. It falls back to growable `push!`/`pop!`
regardless of the flag. Taint is per stack and never per occurrence.

**`initstacks_*`**
The generated companion function that allocates every stack and table and
returns them as a tuple. Its body must have no free variable outside its
own parameter list. That invariant is guarded.

## V.4 Loop-fusion vocabulary

**II-loop, iteration-independent loop**
A loop whose iterations do not interact, so each iteration's derivative
can be computed inside that same iteration. Named after Tapenade's
`$AD II-LOOP` directive, where the user asserts the property. STADE proves
it instead.

**`fuse_ii_loops`**
The flag enabling fusion. Off by default. When on, `snap_ii_plan` and
`agen_ii_plan` each build a plan independently and
`stade_ii_plan_check` asserts they match.

**`ii_plan`**
`Dict{site_key => :independent | :reduction | :mixed | :recompute}`. A
loop absent from the plan is unclassified and keeps its snapshots.

**`vn_local`**
The value-needed local scalars in a candidate loop's body. Fusion has no
purpose when this set is empty, which is why most corpus kernels are
unaffected by the flag.

**`vn_red`, `vn_ind`**
The reduction-accumulator and independent parts of `vn_local`. Each half
is checked against its own safety condition, so a mixed loop is not
refused wholesale.

**`:independent`**
The strongest classification. The forward loop is replaced by one fused,
un-reversed loop that does forward and backward work together.

**`:reduction`**
The loop keeps its ordinary forward form with the accumulator excluded
from pushes, and the backward position re-executes the body.

**`:mixed`**
Both halves present. It must never be split across forward and backward
positions.

**`:recompute`**
Nothing moves. Snapshots are replaced by re-execution. This is the only
classification safe for a loop with an escaping array write.

**Escaping array write**
A write to an array inside the loop whose value is read after the loop. It
rules out the three fusing kinds, because they would move that array's
adjoint to the forward position.

**Escape**
More generally, a read of a loop-local value that happens outside the
loop. Escape detection tracks program order, because a fresh overwrite in
an unrelated later region kills the dependency and a flat read-anywhere
test would wrongly flag it.

**Live-in**
A scalar that carries a value into the loop from before it. A live-in
scalar cannot be rebuilt by a recompute, so the ordinary restore machinery
must supply it. `ii_recomputable`'s rule is live-in, not "assigned
elsewhere".

**Wraparound pass**
Walking a repeating body's statements from after the target, then from the
beginning up to the target. It models the loop back edge. It is mandatory
in both `ii_array_intact` and `ii_body_has_escaping_array_write`.

**Post-order walk**
The classification order. Nested loops are classified before their
enclosing loop, so the enclosing loop can see that they are covered.
Reversing this silently disables nested classification.

**Covered**
A write already handled by some classification, so no separate stack entry
is needed. `agen_ii_covered_write_check` decides it, and its covered-kind
tuple must list every kind.

## V.5 GPU vocabulary

**Offload**
Moving a loop from the host to the device. The measure of success is
**loops offloaded**, never device-kernel count, because adjacent
splittable loops merge and a lower kernel count can mean more offloaded.

**Device kernel**
A generated function that runs one loop iteration per GPU thread, named
`cuda_kernel_<owner>_<n>!` or `jacc_kernel_<owner>_<n>!`.

**Launch**
The host-side call that starts a device kernel, built from the backend's
launch macro with computed thread and block counts.

**Thread variable**
The loop variable a split loop's iterations map onto, recovered from the
thread index at the top of the device kernel.

**`thread_dep`**
The set of variables that depend on the thread variable, possibly through
a chain of same-body scalar bindings. It is a real occurs-check, tracked
per variable and removed on a reassignment that breaks the chain.

**Injective, `injective_dep`**
A stricter version of `thread_dep`. A chain stays injective only while
every hop is pure arithmetic on already-injective symbols with no array
read. `div`, `mod`, `rem`, `fld`, `cld`, `÷`, and `%` destroy injectivity
by construction, because they map several thread indices onto one result.

**Thread-invariant write**
A write whose index does not depend on the thread variable at all. Every
thread targets the same slot. An accumulation becomes an atomic add. A
plain replacement is refused outright.

**Atomic**
A hardware-serialized read-modify-write, emitted as `CUDA.@atomic` or the
backend equivalent, used to make a racing accumulation correct.

**`reduction_threshold`**
A GPU keyword (default 32768). A matched reduction loop gets both
lowerings and a run-time test on its trip count: below the threshold the
synthesized atomic kernel runs, at or above it one idiomatic reduction
call. It replaced `keep_all_atomic`, removed in v0.3.0.

**Warp aggregation** (`warp_atomics`)
CUDA only. An array-element atomic add is emitted as a call to a
generated helper (`__stade_wa_add!`). With all 32 lanes active and one
shared index it adds the lane values by a shuffle tree and lane 0 issues
the single atomic; otherwise it issues the plain atomic. The summation
order changes, so the last bits of a result differ.

**Atomic hoisting** (`hoist_atomics`)
All GPU backends (default on; `false` restores the old output exactly). In a
device loop, an atomic add whose index is the same on every iteration is
replaced by an add into a local accumulator, plus one atomic after the loop.
A site qualifies only when its index has no array read, no variable the loop
assigns and is not the loop variable; every use of its array in the loop is such
a site; it is not inside a nested `for`; and the loop has at most 16 sites. A
flag set in the loop guards the flush, so a loop that runs zero times flushes
nothing (an index can be 0 exactly then). The order of the float sum changes.

**Kernel finishing passes** (`inbounds`, `dead_scalars`)
All GPU backends (CUDA, AMDGPU, Metal, JACC), `stade_gpu`, `stade_cuda`, `stade_jacc`, the `_file` and the `validate` forms; both default `true`.
`inbounds = false, dead_scalars = false` gives exactly the v0.4.31 text (hash-identical on the 700 plans of the corpus and the kit).
The passes run last, on the kernels only: first `dead_scalars`, then (CUDA) any variant that is built from the kernel, then `inbounds`.
`cgen_finish_kernels(kernels; inbounds, dead_scalars)` applies them to a list (JACC uses it); `cgen_dead_scalars(kernel, refs_ok)` and
`cgen_inbounds_wrap(kernel)` are the two passes.

`dead_scalars`: a backward liveness walk per kernel. `cgen_dead_walk` keeps the set of scalars read later in the thread. A plain
assignment `v = rhs` whose `v` is not live and whose `rhs` is pure is dropped and adds no reads. A `for` loop is iterated to its least
fixpoint, so a carried `s = s + x` that nothing reads is dead (the dead accumulation in the adjoint of `mlp3`); a branch unions its arms,
and a branch without `else` also keeps what is live after it. A statement of any other form is opaque: it keeps every symbol it mentions live
and kills nothing. A call is pure only if it is in `cgen_dead_pure_calls()`; an array read is pure only when `refs_ok` is true, which is
`inbounds`, because with bounds checks on a deleted read would delete the error it can raise.

`inbounds`: wraps the whole body in `@inbounds begin ... end`, the thread guard (`if __tid > n_iter; return nothing; end`) inside the block.
Cost: a wrong index is a silent wrong read or write instead of an exception. Pass `inbounds = false` to debug a kernel.
Measured on a V100: geometric mean 1.18 (primal) and 1.06 (adjoint) over 39 cases; `dead_scalars` alone 1.00. Three cases are slower
(`ufv_scatter_step` 4e6 adjoint 0.83, 1e6 adjoint 0.94; `transformer_block` d512 primal 0.94); the cause is not known.
`test/validate_inbounds.jl` (19 sources, corpus pass, 11 sabotage cases) tests both passes. The text-inspecting validators pass
`inbounds = false, dead_scalars = false`; `validate_ownership` runs with `OWN_FINISH=checked` (default: dead on, `@inbounds` off), `full` or `off`.

**Fresh gradient** (`fresh_gradient`, `fresh_check`)
CUDA only (`stade_gpu`, `stade_cuda`, the `_file` and the `validate` forms). Both default `false`, and `false` gives exactly the text without them.
`fresh_gradient = true` turns the store `g[idx] = g[idx] + e` into `g[idx] = e` for an adjoint array `g` of the host function that gets one write per element per call.
It saves one read pass over the array. The rewrite is made only when `cgen_fresh_gradient` proves all of these on the text: `g` and its primal are arguments
of the host and `g` goes to one launch group; every mention of `g` in the host is in that group, which is a top-level statement (not in a host loop); in the kernel and
in each private variant `g` has exactly one store, `g[idx] = g[idx] + e`, with no other mention; no enclosing loop is a `while` and the index is affine in every
enclosing `for` variable with a coefficient that cannot be zero. The plan reports the flagged arrays in `plan.fresh` and the generated file lists them in its header.
Contract: the caller passes `g` zeroed and makes one adjoint call per reset. The CPU adjoint still accumulates, so the two contracts differ for a flagged array, and a caller
that breaks the contract gets wrong gradients with no error. Measured on a V100 with `primal_outputs = false`: `mlp3` 79M gap to JAX 1.41 to 1.12, `mlp3_push` 79M 1.64 to 1.46;
a few percent on the stencil kernels; none on `ufv_gather_step`.
`fresh_check = true` (needs `fresh_gradient`) puts one check per flagged array at the start of the host function, `cgen_fresh_check(host, flagged)`:
`if !(Base.isempty(g)) && Base.maximum(Base.abs, g) != 0; error(...); end`. It raises on any non-zero value and on a NaN. It catches a gradient that was not reset, and a second call
without a reset (the first call leaves `g` non-zero unless its result is zero). The `isempty` guard is needed on the device: `maximum(abs, CuArray{Float64}(undef, 0))` is `-Inf`;
on the CPU it is 0, so a CPU test cannot see the guard. The check runs after all other GPU passes, so no pass sees it. It costs one reduction and one host synchronization per
flagged array per call (0.3 to 1.1 ms for the six arrays of `mlp3` at 3M to 79M on a V100): use it for testing, not for timing.
`test/validate_fresh_gradient.jl` tests both (14 cases, CPU shim, sabotage cases); the V100 negative path is in the kit (`h16_fresh_check`).

**Coalesced split twin** (`split_coalesce`, default `true`, v0.4.60 candidate)
The split twin of `split_reduce` puts 32 outputs on `threadIdx().x` and `L` lanes on `threadIdx().y`. When the lane loop runs along unit-stride memory and the outputs are strided, a warp reads 32 far-apart addresses.
`cgen_split_unit_refs(items)` is true when every array reference in every lane loop has coefficient +1 or -1 in the loop variable (coefficient 0 is fine, at least one reference is non-zero, no index reads a scalar assigned in the loop body).
Then `cgen_split_kernel` builds the transposed layout: 32 lanes on `x`, `L` outputs on `y`, `cld(n_iter, L)` blocks. Any other loop keeps the old layout. `split_coalesce = false` gives the v0.4.59 text.
V100, `transformer_block` adjoint: d2048 82.9 to 77.0 ms, `b_18_s` 5.97 to 0.67 ms. Among the 14 bench kernels only the transformer changes; 13 corpus kernels change text. Tests: `test/validate_split.jl`, `validate_split_real.jl` (run it with `OWN_SPLIT=4`).

**cuBLAS offload** (`cublas`, default `2^26` from v0.4.62, `0` = off)
CUDA only. `cublas = W` (W > 0) replaces the tile twin of an adjoint product by one `CUDA.CUBLAS.gemm!` call (beta = 1) when M * N * K >= W. `cgen_cublas_plan(d, W)` reads the descriptor of `cgen_adjoint_contraction`:
the three index expressions must be affine in their two variables with coefficients free of the loop variables (`cgen_cublas_affine`), each operand needs a literal unit stride in one index (`cgen_cublas_operand`: unit row stride is 'N', unit column stride is 'T'),
and a target with unit stride in the columns swaps the operands (C^T = B^T A^T). The statement is `if guard; gemm!(...); else <tile twin>; end`; the guard tests M, N, K > 0, the threshold, that every view fits in its array and that each leading dimension is at least the stored rows.
Three kinds of product are offloaded. (1) An adjoint product (`cgen_cublas_plan`). (2) The forward product that an adjoint kernel recomputes (the stage `fstage`): with `cublas > 0` its scratch array holds the sum of the products alone and the first kernel adds the start value (`acc = acc + scratch[idx]`); `cgen_cublas_stage_plan`. (3) A plain forward product (`cgen_cublas_forward`, `cgen_cublas_forward_plan`): `scratch = CUDA.zeros`, one gemm, then the plain kernel with its loop replaced (`_fa!`). Only a `+` sum of one product qualifies for (2) and (3). A batch, a head in the column, a sum of two products or a convolution keeps the tile twin. `cublas = 0` gives the text without the keyword (checked on the 14 bench kernels). The CPU shim has a `gemm!` stand-in. The result agrees with the tile twin to about 1e-14 (the sum order differs).
V100, `transformer_block` adjoint with `split_coalesce` (16 gemm calls): d512 4.01 to 3.60 ms, d1024 23.93 to 21.28, d2048 76.91 to 62.33; W = 2^26 and 2^28 give the same times from d512 up. Tests: `test/validate_cublas.jl`.

**v0.4.61 additions.** (1) Scratch arrays under `cublas > 0`: the scratch of a forward product that a gemm computes (`fcub`) is `CuArray{Float64}(undef, M * N)` and the gemm runs with beta = 0.0 (`cgen_cublas_core(...; beta)`); the view covers the whole array by construction. The seed scratch `__ct_g` of an adjoint is undefined (the first kernel writes all of it). The stage scratch keeps `CUDA.zeros` and beta = 1.0 because its size is not proven equal to M * N. The CPU shim fills undefined float arrays with NaN so a read of an unwritten element shows. (2) `cgen_split_kernel` leaves out loops with an empty body, and its `reads_after` counts a scalar as read after an item only when a later item reads it before assigning it (a loop that may not run assigns nothing). Before this the adjoint of `ufv_gather_step` got no split twin. The twin is a per-kernel opt-in for short inner loops (`split_reduce = 8, split_min_inner = 4, split_max_out = 10^8`): it helps a gather adjoint with scattered atomics and hurts `mlp3` and `mpnn_gather`. Tests: `validate_split.jl` (4 units, 3 sabotage), `validate_cublas.jl` (2 text checks, 2 sabotage).

**Split reduction** (`split_reduce`, `split_min_inner`, `split_max_out`)
CUDA only (the keywords are accepted, and ignored, by the other backends' `stade_gpu` calls). `split_reduce = L` (default 16; 0 or 1 is off) builds a
second kernel `<name>_s!` beside a plain kernel that has the shape below, and the host launches it instead of the plain kernel when a test holds.
The motivating case is the weight gradient of a dense layer: one thread per output, each running a long inner loop over the input, which uses
a V100 at a few percent. The twin gives each output `L` lanes: a block of `32 x L` threads, 32 outputs on `threadIdx().x` and the lanes on
`threadIdx().y`. `split_reduce = 0` gives exactly the text without it (with `inbounds = false, dead_scalars = false` also exactly v0.4.31: 700 of 700
plans hash-identical; with the finishing passes at their defaults, exactly v0.4.32).

*Shape.* The kernel is one thread per output (`if __tid > n_iter` guard) whose body is a list of items: a scalar assignment; an *accumulate-only loop*
whose body is scalar assignments, at least one an accumulator `s = s + t`, `s = t + s` or `s = s - t`; a top-level store or atomic add; or a *loop with
stores* whose body is scalar assignments and stores or atomic adds. Anything else (a branch in a loop, a carried scalar that is not a sum, a bound
that depends on the output) leaves the kernel without a twin.

*Mechanism.* In an accumulate-only loop each lane takes iterations `lo + (ly-1), lo + (ly-1) + step*L, ...` and sums its own partial; the partials go to
dynamic shared memory (`CuDynamicSharedArray`, `8 * 32 * L * nslots` bytes), a barrier follows, and every lane adds the `L` partials in the same order,
so all lanes hold the same total. A top-level store runs on lane 1 only. A loop with stores is partitioned over the lanes the same way (each lane stores
at its own iterations, atomic adds go through unchanged). A barrier (`sync_threads()`) separates a group of items that read what another group wrote. Threads past
`n_iter` are clamped to `n_iter` so that every load stays in bounds and every thread reaches every barrier; their stores are guarded. The sum is formed
in another order, so the last bits differ.

*Soundness conditions* (each refused case is a unit of `test/validate_split.jl`): an accumulator is read by no other statement of its loop and starts from a
non-integer scalar assigned before the loop; a temporary is defined before use and dead after the loop; an array stored in a loop appears nowhere else,
only at one index, affine in the loop variable with a stride that is a kernel argument, which the host tests to be nonzero; an array that gets atomic adds is never read.

*Launch test* (the plain kernel runs otherwise): the number of outputs is in `1:split_max_out` (default 32768), the longest inner trip count is at
least `split_min_inner` (default 256), every stride is nonzero, and the block of `32 x L` threads fits the register limit of the compiled twin
(`CUDA.maxthreads` of a `launch = false` build, read before the launch; `L = 32` does not fit `mlp3`: 72 registers).

*Measured* on a V100 (adjoint, `fuse_ii_loops = true`, medians): `mlp3` primal and adjoint 14 and 10.9 times faster at 3M parameters (0.891 to 0.0635 ms, 3.27 to 0.301 ms), 11.9 and 9.0 at 13M, 5.9 and 4.65 at 79M (4.32 to 0.734 ms, 16.27 to 3.50 ms). Lanes 4, 8, 16 at 79M: adjoint 5.24, 3.70, 3.50 ms. `mpnn_gather`, `unet2` and `transformer_block` are unchanged within 2% with the
defaults. With the twin forced on every launch (`split_min_inner = 0`, `split_max_out = 10^9`) they are slower (transformer d1024 adjoint 427 to 552 ms at 16 lanes,
`mpnn_gather` 4.0 to 5.9 ms at 4 lanes; 16 lanes do not fit `mpnn_gather`), which is why the two limits exist; with `split_max_out` unlimited and the default `split_min_inner` the transformer
is 25% slower, with `split_max_out = 32768` it is not. `test/validate_split.jl` (17 sources, 8 that split and 9 that must not, 2 register-limit checks, 15 sabotage cases) and `OWN_SPLIT=L` for `validate_ownership` (forces
the twin on, `split_min_inner = 0`) test the transformation on the CPU shim, which models the blocks of `32 x L` threads, the barriers and the dynamic shared memory
and reports a conflict between threads no barrier orders.

**Gather form of affine stencil adjoints** (`gather_stencil`)
All GPU backends. The keyword is a level: `0` or `false` restores the v0.4.27 output exactly, `1` gives the gather form alone (the v0.4.28 to v0.4.30 output, byte for byte), `2` adds the zero-fold described below, and `true` (the default) means level 5 (the horizontal fusion). Level 6 (framed grids, see the entry v0.8.35 at the end) is opt-in: `gather_stencil = 6`. The
adjoint of `y[i] = f(x[i-1], x[i], x[i+1])` scatters: iteration `i` adds to
`xb[i-1]`, `xb[i]` and `xb[i+1]`, so threads collide and every add is atomic.
The rewrite, run on the ingested adjoint before any other GPU pass, turns such a
`for` loop into two: a *gather* loop in which thread `j` owns `xb[j]` and sums the
terms of the iterations `j - c` (one block per offset `c`, each guarded to the
iteration range, each replaying the scalars its term needs at the shifted
index), writing `xb[j]` once; and the *residual* loop with everything else,
dropped when it only holds generated temporaries. A loop qualifies when
its step is +1 or -1; its body is plain assignments (no branch, nested loop or
stack operation); every index of a receiving array is the loop variable plus a
constant; no scalar is read before it is defined in the iteration; the
receiving arrays are only accumulated into and never read; every other array
written is owned (touched only at the loop variable) and is kept in a scalar in
the replay; there are at most 8 offsets and at most 24 replayed statements per
offset. Loops that carry a value (a running scalar adjoint, an in-place sweep),
stride-2 or mirrored indices, and loops that read the receiving array stay as
they were. The sum is formed in another order, so the last bits differ.
`test/validate_gather_stencil.jl` runs the rewritten code on the host against
the original for n from 0 to 20, runs the adjoint and the HVP of the whole
corpus through the finite-difference oracles with the rewrite applied, and
sabotage-tests each guard and refusal. `test/validate_write_overlap.jl` checks the
property a gathered kernel has in place of atomics: exactly one plain write to the
receiving array, at the thread's own index, and no access at any other index; its
checks of the atomic repair of a scatter run with `gather_stencil = false`.

*Zero-fold* (level 2). The adjoint of a time-stepping loop zeroes each received array after
it has been used (`o = ub[i]; ub[i] = 0.0`), which the gather rewrite leaves in its residual
loop, and that loop is a launch of its own. `cgen_gather_fold_pair` moves such a residual `R`
into the gather loop `G` that follows it, as a guarded prologue (`if jv >= amin; if jv <= amax;
<body of R at jv>`): each thread zeroes its own element and then adds its terms. The
fold needs all of these: `R` is an owned loop (step +1 or -1, assignments only, every array
reference at exactly the loop variable, no carried scalar, no stack operation) that writes at
least one array; no scalar of `R` is read after `R` (`ii_escapes_nested` is empty); `G` is a
gather loop (`__gj_` variable, step 1) that touches every array `R` writes only at `G`'s own
variable; the range of `R` lies inside the range of `G` (an affine comparison that accepts a
constant difference only); and the two loops are adjacent in one statement list. A residual
cannot fold into the gather *before* it, because neighbour threads still read the old values.
So in `heat1d_multi` the zero of `ub` folds into the next gather and the zero of `vb` (the last
one of the time step, with no gather after it) stays a launch: 4 backward launches become 3 per
step. Dead temporaries of the folded statements are removed by backward liveness and the
remaining scalars get the suffix `_z<tag>`; the renaming is defence in depth, since the escape
test already guarantees no clash, so no sabotage case can see it. The folded loop is
bit-identical to the unfolded pair (the unit checks compare them with `isequal`).

**Coarsened kernel variant** (`coarsen`, `coarsen_min`, `coarsen_fill`, `coarsen_occ`)
CUDA only, opt-in (`coarsen = 1`, the default, emits exactly the v0.4.28 code; 700 CUDA and
JACC plans hash identical). With `coarsen = K` (2 to 4) a kernel whose atomic adds can
be merged also gets a *variant* `<name>_c!` beside the plain kernel; the host launches
the variant only when a run-time test passes, so the plain kernel is never edited. In the
variant one thread runs K iterations of the offloaded loop, 32 apart (the lanes of a warp
still read consecutive elements), and the copies are jammed: an inner `for` or `if`
whose header or condition does not mention a per-copy scalar becomes one shared loop or
branch, and an atomic add whose address is thread-invariant (`:inv`) or depends on the
thread only through a division by a thread-invariant value above 32 (`:key`) is summed
over the copies in registers and issued once when the K addresses agree at run time
(one add per copy when they do not). Anything else is replicated per copy. The last warp
group, where a lane may hold fewer than K iterations, runs its iterations one at a time
through the original body. Only the order of a sum changes. The body is refused (no
variant) for: a `return`, a name starting with `__jm`, a scalar that is also a loop
variable, called as a function, a kernel argument, or read before it is assigned, a body
over 4000 nodes, and a body with no mergeable site under a loop. The host test is
`D >= coarsen_min && n_iter >= coarsen_fill`: `D` is the number of threads that add to one
address (the trip count for an `:inv` site, the divisor for a `:key` site, written in
kernel arguments with the body's invariant scalars substituted; a site whose count
cannot be written that way contributes nothing; several sites take the maximum), and
`n_iter` is the plain trip count. A launch that privatizes (`shared_private`) keeps the
private kernel first. `coarsen_min = 0` turns every test off and builds a variant
wherever one can be built (the validators use it). Evidence (Tesla V100, adjoints,
`fuse_ii_loops = true`): `unet2` takes 45.66, 46.94 and 54.00 ms at c16_n256, c64_n64 and
c128_n32 without the variant and 37.32, 39.34 and 44.51 ms with `coarsen = 2` and the
default thresholds (-18%, -16%, -18%); the per-kernel profile shows what the thresholds
are for: a backward kernel with `D = 64` and 32768 threads got 21% slower, one with
12288 threads 30% slower, and every kernel with `D >= 256` and at least 65536 threads got
15 to 35% faster. `mlp3` (2048 threads) and `mpnn_gather` (`D = 16`) build a variant that
the tests decline (times identical to the plain kernel); forced, they take +28% and
+112%. **Occupancy gate (v0.4.30, `coarsen_occ = 0.6`)**: the transformer lost 17% in v0.4.29 because
the variant takes 1.6 to 2 times the registers (88 against 48 for `b_12`), so 2 blocks of 256
threads fit on an SM where 5 did. Measured on a V100 with one job that read `CUDA.registers`,
the local memory and the block limit of the plain kernel, the variant and a variant without
the register merge: no kernel spills (32 bytes of local memory everywhere), the merge helps in
every kernel (variant faster than the no-merge variant), and the ratio of blocks per SM by
registers (65536 per SM, 256-thread blocks, registers rounded up to 8), variant over plain,
separates all 15 kernels measured: 0.50 or less gave +17 to +39% (transformer `b_12`, `b_13`,
`b_16`, `b_17`, `b_20`), 0.60 or more gave -1 to -35% (transformer `b_19` -1%, every `unet2`
kernel). Merged share, register count alone and body size do not. So when `coarsen_occ > 0` the
host condition ends with a `let` that compiles both kernels with `@cuda launch=false`, reads
`CUDA.registers` of each and requires `100 * blocks(variant) >= 100 * coarsen_occ *
blocks(plain)` (`cgen_coarsen_occ_gate`); it runs last, so a launch that the thread-count tests
decline probes nothing (`mlp3` probes 0 times), and the probe costs a few microseconds per
launch otherwise. `coarsen_occ = 0` removes the gate and gives the v0.4.29 output. With the
gate (`coarsen = 2`, defaults): `unet2` 45.60, 46.90, 53.99 -> 37.40, 39.33, 44.58 ms (-18, -16,
-17%), transformer 38.18 -> 38.20 ms (d512_T512) and 439.4 -> 435.1 ms (d1024_T1024), `mlp3` and
`mpnn_gather` unchanged. Two families on one GPU model: treat 0.6 as measured, not proven, and
time your own kernel before turning `coarsen` on. The 65536-register file is hard-coded. A K of 3
was slower than 2 in the spike (register pressure). A plain owner-computes rewrite (one thread
per received element) also lost. `test/validate_coarsen.jl`: unit
kernels, shim execution at K = 2, 3, 4 in two thread orders with zero-trip and ragged
sizes, "forced launches only variants, unreachable threshold launches only plain
kernels", the gate on 11 register pairs (the shim models `launch=false` and `CUDA.registers`),
corpus byte-identity of every plain kernel, and sabotage of every guard, the merge, the
selector and the gate. `validate_ownership` runs with `OWN_COARSEN=2` (forced variants
of every corpus plan against the CPU adjoint).

**Block-private accumulators** (`shared_private`)
CUDA only (default on; `false` restores the old output exactly, an integer sets
the threads-per-element ratio, 0 turns the launch tests off). A kernel whose
atomic accumulations go to a few small arrays is emitted twice: unchanged, and
as a `_p` variant in which each block adds into a shared-memory copy and issues
one global atomic per element at the end. An array qualifies when the kernel
only accumulates into it, every index is thread-invariant or depends on the
thread through `mod` by an invariant, some index varies in the kernel, and it
is a kernel argument. The host launches the variant only when every
qualifying array fits 8192 bytes, there are at least 32 threads per element,
and an array accumulated under no loop has four block threads per element.
One array that does not fit keeps the whole kernel on the original. A warp-helper
site keeps the helper on the private array. The CPU ownership shim has no shared
memory, so `validate_ownership` runs with `shared_private = false`.

**Sync-free reduction** (`sync_free_reduce`)
CUDA only. The large-trip branch of an array-element reduction is a
device-side broadcast add on a one-element view, with no scalar copied to
the host.
This branch is not capturable in a CUDA graph (the dims reduction of
CUDA.jl fails during capture). A captured call needs
`reduction_threshold = typemax(Int)`, which always takes the atomic kernel.

**Array privacy**
The proof that a written array's whole access pattern is confined to a
private, non-overlapping per-iteration region, so concurrent iterations
cannot collide. It is an additive proof layered on top of the pairwise
write-versus-read index check, which cannot by itself tell disjoint
assembled slices apart from a real value recurrence.

**Use-before-def**
A read of a locally-assigned scalar before its own definition inside the
loop body. It signals a cross-iteration dependency and disqualifies the
loop, unless the convergent-constant proof recovers it.

**Convergent constant**
A local scalar that provably ends every path at the same literal. When
that literal also matches the value known coming into the loop, induction
makes every iteration start there, so injecting it as the device kernel's
first statement reproduces sequential semantics.

**`known_consts`**
The map of variables known to hold a specific literal on entry to a loop,
carried from a preceding top-level literal assignment and threaded down
through nesting levels.

**`reduce_vars`, boxing**
Free scalar variables a device kernel accumulates into. `cgen_emit` boxes
each into a one-element device array before any launch, so the
accumulation can become an atomic add against index 1.

**`gpu_backend`**
The vendor record holding a suffix, launch macro, thread and block keyword
names, thread-index expression, atomic macro, `allowscalar` macro,
preamble, default precision, and precision lock. Adding a launch-macro
vendor means writing one such function.

**`allowscalar`**
A GPU library's escape hatch permitting a host-side scalar index into a
device array. CUDA, AMDGPU, and Metal have one. JACC does not, which is
why `jgen_*` synthesizes a `range=1` kernel for a reduction writeback.

**Precision lock**
A backend's declaration that it supports only one float precision. Metal
locks. JACC does not lock, because the vendor is chosen after generation
and STADE cannot know which one runs.

## V.6 Validation vocabulary

**Corpus**
`test/val-corpus/`, holding 46 primal kernels. Every syntactic shape the
analyses can encounter should have a kernel here. A shape absent from the
corpus is a path that never executes, and an unexecuted path is where
defects survive.

**Baseline**
A YAML file of random integer arguments and float values for one kernel,
written once and reused, so a validation run is reproducible.

**Dot-product identity**
`<Yb, J*Xd> == <J'*Yb, Xd>`. The exact oracle, agreeing to about `1e-15`
with no epsilon.

**Floor, ceiling**
The two coverage-test shapes. `validate_ii_coverage.jl` records a floor
per kernel: classifying more passes with a note, classifying fewer fails.
`validate_offload.jl` records a ceiling on loops left on the host, the
same idea mirrored. Both exist because the correctness oracles are silent
about coverage.

**Sabotage test**
Deliberately breaking a guard to confirm it fails. A guard never seen to
fail is one you do not know you have.

---

# Part VI. Working on STADE

## VI.1 Getting Julia

Julia is not on apt, and JuliaLang's binary host is not reachable from
this environment. The project mirrors the official 1.10.11 LTS tarball as
a GitHub release asset.

```bash
curl -sL https://github.com/luciano-drozda/julia-tar/releases/download/julia-1.10.11/julia-1.10.11-linux-x86_64.tar.gz -o /home/claude/julia.tar.gz
echo "fb49c6b174600cd2051e37ba3f7330f8acf06dd00bce609bab6611387fdb37bf  /home/claude/julia.tar.gz" | sha256sum -c -
tar -xzf /home/claude/julia.tar.gz -C /home/claude/
export PATH="/home/claude/julia-1.10.11/bin:$PATH"
```

The sha256 matches the official JuliaLang checksum. If the check fails,
stop. Treat the tarball as untrusted and report it. Re-verify if the URL
or the tag ever changes.

## VI.2 Generating something by hand

```bash
export PATH="/home/claude/julia-1.10.11/bin:$PATH"
cd STADE.jl
julia -e '
include("src/STADE.jl")
STADE.stade_adjoint_file("test/val-corpus/geomrecur.jl", "/tmp/g_b.jl";
                         keep_push_pop = false, fuse_ii_loops = true)
println(read("/tmp/g_b.jl", String))
'
```

Read the output. That habit catches more defects than any aggregate
counter, and Part III exists to make the output readable.

## VI.3 Running the tests

```bash
cd test

julia validate_corpus.jl                 # all four oracles, default flags
julia validate_corpus.jl affine_loss.jl  # one kernel
julia validate_corpus_flags.jl           # all four flag combinations
julia validate_ii_coverage.jl            # fusion coverage floor
julia validate_offload.jl                # GPU coverage ceiling, no GPU needed
julia validate_zerotrip.jl               # integer draws that include zero
julia validate_gpu_arglayout.jl          # adjoint/HVP call layout, no GPU needed
julia validate_gpu_stack_compare.jl      # stack comparison in the parity script, no GPU needed
julia validate_if_nesting.jl             # nested ifs, branch scalars, nested retiring writes, early-stage size terms, with sabotage
julia validate_elision_coverage.jl       # snapshot-elision branches, no GPU needed
julia validate_gpu_truth.jl              # BigFloat truth criterion of the parity script, no GPU needed, with sabotage
julia validate_int_state.jl              # integer-state restores: values, refusals, with sabotage
julia fuzz_int_state.jl 1 300            # differential fuzzer for integer-state kernels
julia validate_jacc_split.jl             # JACC split twin: units, coalesced layout, launch spec, fallback, with sabotage, no GPU needed
julia validate_jacc_warp.jl              # JACC warp atomics: structure over the corpus, with sabotage, no GPU needed
julia validate_contraction_gate.jl         # route gate of adjoint contraction groups: CUDA and JACC cases, rule, 3 sabotage cases (v0.10.0)
julia validate_seed_private.jl             # block-private seed kernel of adjoint contraction groups (v0.10.0)
julia validate_jacc_contraction.jl        # JACC contraction tile twin: units, launch geometry, argument limit, 25 sabotage cases, no GPU needed
julia validate_jacc_dead_pops.jl         # JACC dead stores and tile fill: units, file driver, fill gate, 8 sabotage cases, no GPU needed
julia sab_phase_map.jl OUT.tsv LOG...    # rebuild test/sabotage_phases.tsv from a SAB_MAP=1 SAB_NOFF=1 sabotage run (v0.4.74)
julia validate_corpus_gpu.jl             # live device parity -- needs a real GPU
```

`validate_zerotrip.jl` deletes the `.yaml` baselines it wrote. It draws every
integer from `[0, 2]`, and `.yaml` is gitignored, so leaving them behind would
hand the next script a corpus in which nearly every loop is empty. GPU parity
keeps its own `.gpu.yaml` namespace for the same reason.

Run the corpus in halves. `validate_corpus.jl` accepts kernel names as
arguments. Backgrounded runs get reaped in this environment.

**Pass the flags you generated with through to the validator**, not only
to generation. The validator's defaults otherwise check a different mode's
math than the one under test, and the flagged path goes unexercised.

## VI.4 The development discipline

These come from `skill-stade-dev`. They are the accumulated cost of past
defects.

1. Write adversarial test kernels **before** implementing.
2. A minimal synthetic case passing is not sufficient. Validate on the
   corpus.
3. Check generated code directly, not just `ok = true`.
4. Run the corpus after every change, with matching flags.
5. Add a permanent regression test using the exact shape that caught the
   defect.
6. When a guard test breaks, the gate is wrong, not the test.
7. Sabotage-test every new guard.
8. **Measure the property, not a proxy.** Device-kernel count is not
   offload coverage. A liveness walker that cannot kill is not liveness. A
   single-kernel fingerprint is not default-path drift. Print the per-item
   detail beside any aggregate and check they agree.
9. Verify a mechanism before you write it down in a comment. A confidently
   wrong comment is worse than no comment.
10. Keep a corpus kernel for every syntactic shape the analyses can
    encounter. When you add a mechanism, enumerate the shapes it can meet
    and check that one of each is represented.

## VI.5 Self-check before returning STADE code

- [ ] No `module`, `struct`, `@enum`, top-level `const`, or shared state
- [ ] Correct stage prefix on every function, and no filesystem access
      outside `io_*`
- [ ] `NamedTuple`s match the frozen shapes, no `:while`, no ad hoc keys
- [ ] Plain `Expr`, `Symbol`, `Number`, never a custom type
- [ ] Only documented upstream shapes as inputs
- [ ] No caller-supplied independents or dependents
- [ ] Comments one line, only where the code is not self-explanatory
- [ ] No corpus kernel named in `STADE.jl`
- [ ] Derivative-stage loop-nest analysis walks actual `for` structure, with no synthetic
      nests reconstructed from body-level `div`/`mod` (GPU stages: see rule 10 in skill-stade-dev.md for the allowed flat-index recognizers)
- [ ] Duplicated `snap_*`/`agen_*` pairs edited identically, and the
      `stade_*_check` assertions pass
- [ ] Tier B index expressions pure, block-local scalars through value
      tables
- [ ] `initstacks_*` has no free variable outside its parameter list
- [ ] Any `keep_push_pop = false` claim went through
      `stade_validate_*_file` with the flag explicitly passed

## VI.6 Two notes on the current source

Two details differ from the letter of `skill-stade-dev`. Both are worth
knowing before you read the file.

**There is one `module STADE` block**, at line 110, closing at line 8598.
Hard rule 1 says no module blocks. The wrapper exists for packaging, and
there are no nested modules inside it. Treat the rule as forbidding
*internal* modules.

**There is a `norm_` prefix** that the skill's prefix list does not
mention. It holds four functions and runs from `stade_adjoint` and
`stade_hvp`. Section IV.7 describes it. Add it to your mental prefix list.

## VI.7 Prefix reference

| Prefix | Stage | Section |
|---|---|---|
| `inl_` | Inline multi-kernel call graphs | IV.2 |
| `parse_` | Validate and convert to `(sig, body)` | IV.3 |
| `shape_` | Infer variable kinds | IV.4 |
| `der_` | Local derivative rule table | IV.5 |
| `emit_` | Shared `Expr` builders | II.4 |
| `act_` | Activity analysis | IV.6 |
| `norm_` | Dead loop-entry resets | IV.7 |
| `snap_` | Snapshot planning, TBR | IV.8 |
| `lin_` | Derivative trees | IV.9 |
| `tgen_` | Tangent codegen | IV.10 |
| `agen_` | Adjoint codegen and `initstacks_` | IV.11 |
| `ii_` | Loop-fusion eligibility | IV.13 |
| `hvp_` | Forward-over-reverse codegen | IV.14 |
| `cgen_` | CUDA / AMDGPU / Metal codegen | IV.15 |
| `jgen_` | JACC codegen | IV.16 |
| `val_` | Correctness oracles | IV.17 |
| `io_` | File access, the only such stage | IV.1 |
| `stade_` | Public API and cross-checks | II.3 |

## VI.8 Where to start

Three entry points, in rising order of difficulty.

**Add a derivative rule.** Write `der_partials_<name>`, add the
tangent/adjoint pair, add the `der_table` entry, add the symbol to
`parse_intrinsic_whitelist`, and add a corpus kernel that calls it. This
touches one stage and teaches you the rule table.

**Improve tangent codegen.** `tgen_*` is under 100 lines and has no
memory model. Anything you break there fails loudly in the tangent oracle.

**Work on the snapshot analysis.** This is where the real difficulty
lives. Before you change anything in `snap_*` or `agen_*`, read section
IV.8, then read `stade_site_level_tbr_check`, then write a kernel that
exercises the shape you care about and confirm the current code handles it
wrongly. Only then change the code, and change both copies of any
duplicated pair.

**v0.4.62 change.** `cublas` defaults to `2^26` (it was `0`). Among the 14 bench kernels only `transformer_block`, `mpnn_gather` and `unet2` generate different text; only the transformer changes speed (V100 adjoint: d512 4.0 to 3.5 ms, d1024 26 to 22, d2048 84 to 67; mpnn_gather and unet2 within 1%). A product below `M*N*K = 2^26` keeps the tile twin. `cublas = 0` is the v0.4.61 text. The sum order changes, so results agree to about 1e-13, not bitwise.

**v0.4.63: row-block twin** (`row_block`, CUDA, default `0` = off; `row_block = M` also sets the smallest inner length `N`).
A flat kernel of the shape `idx = 1 + (__tid - 1)` (or `lo + (__tid - 1) * -1`), `r = idx - 1`, `i = div(r, N) + 1`, `j = mod(r, N) + 1`, then scalar statements, plain stores and atomic sites whose target index uses `i` and nothing derived from `j`, gets a twin `<name>_r!`. `cgen_rowblock_kernel` matches the shape exactly (see dev rule 10: the GPU stages may recognize it, the derivative stages may not) and `cgen_rowblock_apply` wraps each launch: `if N >= M && n_iter > 0 && mod(n_iter, N) == 0 && div(n_iter, N) >= 64 [&& n_iter == lo]` runs the twin with 256 threads and `div(n_iter, N)` blocks, else the plain launch. In the twin a block walks its row (`j = tid, tid + 256, ...`), each accumulation sums into a register, two shuffle stages and one shared array of 32 per accumulation reduce the block, and one thread adds the total with the same atomic form as the plain kernel. The array of an atomic site may appear nowhere else in the kernel; at most 4 sites; Float64 only. Among the 14 bench kernels and the 161 corpus kernels, only mlp3_push (adjoint and HVP) and the corpus kernel matvec_loss change. V100, mlp3_push adjoint median: 3M 0.212 to 0.207 ms, 13M 0.519 to 0.489, 79M 3.111 to 2.605. Tests: `test/validate_rowblock.jl` (units, launch text, 13 sabotage cases); the device result is checked by the parity jobs against the CPU (grad_relerr 1e-14, the same as the plain kernel).

**v0.4.64: dead_stack and live shadow stacks.** `cgen_dead_stack_apply` no longer compacts a stack `x` whose shadow `x_d` a kernel still reads or writes. The HVP host allocates `x_d` with `length(x)` and the shadow keeps the old indices, so a compacted `x` gave an out-of-range shadow write. With the default `inbounds = true` the dead shadow reads are deleted, the shadow is untouched and the plan does not change. With `inbounds = false` (checked mode, which the ownership shim uses) the dead reads stay, the shadow stays live and `x` keeps its size. Found on conv_b* and unet2 HVP by `test/validate_own_kit.jl`; `test/validate_dead_stack_shadow.jl` holds the regression test and its sabotage case.
`test/validate_own_kit.jl` runs one kit kernel (adjoint and HVP) through the ownership shim with `bench_inputs`. `validate_ownership.jl` with the random baseline cannot draw a physical state for euler2d_step and swe2d_step (sqrt of a negative), so it errored before checking anything; those were the "13 ownership failures". `OWN_TRACE=1` prints the stack of an error in `validate_ownership`.
`validate_dead_stack_real.jl` counted the stores of the tile twins (`_t!`) in the plain-kernel comparison; it counts the plain kernels only.

**v0.4.65: `split_gather` (default 4) and the column-block twin (`col_block`, default `0` = off).**
`split_gather`: `cgen_split_gather_loop` marks a lane loop as a gather when one of its array references is indexed through a scalar that the body reads from an array (`j = nbr[..]`, then `phi[j]`), directly or through other such scalars. A kernel with such a loop gets the split twin when `1 <= n_iter <= 10^8` and the gather trip is at least `split_gather`, in addition to the ordinary condition (`n_iter <= split_max_out`, inner trip `>= split_min_inner`). A contiguous inner loop is not a gather (a scalar read from an array that is only a value does not count), so mlp3 and mpnn_gather keep their text. When the longest trip of such a kernel is at most `split_fallback` lanes, the twin with `split_fallback` lanes goes first. V100 ufv_gather_step adjoint: 1e6 1.886 to 1.394 ms, 4e6 11.38 to 9.86 (T95A); mlp3, mpnn_gather unchanged. `split_gather = 0` is the v0.4.64 text. Why a gather: its iterations are dependent loads with no data between them, so lanes hide latency even with 4 iterations; for a contiguous loop the lanes only add a barrier (mpnn_gather doubled when every loop was split, T93).
`col_block = M`: the push form `z[j] += w[idx] * v[i]` in a flat kernel (`i = div(idx - 1, N) + 1`, `j = mod(idx - 1, N) + 1`, target exactly `j`, ascending from 1) gets a twin `<name>_k!` (`cgen_colblock_kernel`, `cgen_colblock_apply`; same structure as the row-block twin, dev rule 10 conditions (a) to (e)). Block (32 columns, 8 row lanes), tile of 128 rows, grid `(cld(N, 32), cld(rows, 128))`; a thread sums its rows in a register, the 8 lanes add up in shared memory in a fixed order, one thread per column adds the tile. Launched only if `N >= M`, `mod(n_iter, N) == 0`, `64 <= rows <= 65535 * 128`; otherwise the plain launch. Float64 only, at most 4 accumulations. Reason: the forward layers were 1.5 times slower than the weight read needs and depended on where `z` sits in memory (T9101, T9202, T9203); the twin gives 250 us for every placement (T9204). Tests: `test/validate_colblock.jl` (units, text, launch, 21 sabotage cases); device parity T98A.

**v0.4.66: carry fold (`gather_stencil` level 4, now what `true` means; 3 gives the v0.4.65 text).**
`cgen_gather_carry` (applied by `cgen_gather_carry_body` after the zero-fold) folds the zeroing loop that ends a sequential loop into the gather loop that starts the next iteration. Shape: a `for` loop with step other than 0 whose first statement is a gather loop `G` and whose last statement is a loop `R` that `cgen_gather_fold_pair` accepts (own-element statements only). `R` at the end of iteration t is `R` at the start of iteration t + 1, so `G` gets the folded statements behind the flag `__zfN = min(abs(t - start), 1)` (0 in the first iteration, when `R` did not run before it), and `R` runs once after the loop inside `if start <= end` (`>=` for a negative step), because the loop leaves `R` done. Conditions: the bounds of the loop and everything `R` reads (but its own locals and its variable) are not assigned in the body before `R` and are not the loop variable. Ingest hoists an array read in a loop bound into a scalar (`__bnd_k`), so a bound with an array reference cannot reach the function and has no guard. A statement that does not change keeps its identity in the walk, which `ii_escapes_nested` needs to find `R.body` in `root`. Among the 22 bench kernels only `heat1d_multi` and `heat1d_multi_t2` change (CUDA and JACC); `heat1d_multi_t2` changes text but not time (its main loop is ten launches, most of them one-trip boundary loops). `test/validate_carry.jl` (units against the original on the host, text checks, 12 sabotage cases). Also repaired 8 stale sabotage anchors of `validate_gather_stencil.jl` (they described code from before `gkey`/`allc` and matched nothing).

**v0.4.67: horizontal fusion (`gather_stencil` level 5, now what `true` means; 4 gives the v0.4.66 text).**
`cgen_hfuse_body` fuses a maximal run of adjacent loops that do not depend on each other and cover abutting ranges (`for i = 2:2`, `for i = n-1:n-1`, `for i = 3:n-2` over one array become one loop `2:n-1` with a branch chain per original range). Loop facts (`cgen_hfuse_loop_info`): step 1, assignments only, writes only `A[var]`, no array in a bound, local scalars defined before use and not in the bounds. Independence (`cgen_hfuse_independent`): an array any loop of the run writes is read by no other loop, and by its own loop only at its own index. The ranges must abut as an affine identity (`hfuse_abuts`: high end + 1 = low end, so there is no idle thread and no overlap); `cgen_hfuse_order` finds the order of position. A local scalar that anything after the loops reads blocks the fusion (`ii_escapes_nested`, as in the zero-fold). The fused loop sits behind `if min(hi_k + 1 - lo_k, ...) >= 0` (with a negative trip count abutting ranges overlap or leave a gap) and the original loops are the other arm. The run is extended loop by loop while the loops stay independent, so the six loops of a `heat1d_multi_t2` trip become two fused loops. Only `heat1d_multi_t2` changes among the 22 bench kernels (adjoint and HVP, CUDA and JACC). The backward sweep of that kernel is not touched: its loops depend on each other through `ub` and `vb`. `test/validate_hfuse.jl` (units against the original on the host for n = 0..12, text checks, 14 sabotage cases).

**v0.4.68: the dead-store pass no longer keeps a store because of an inner-loop sum.** With `primal_outputs = false`, `agen_prune_dead_primal` kept the store of an array when it read a scalar accumulated in a loop nested in a loop that also accumulates into an array (`agen_dse_inner_acc!` and its helpers, added in v0.4.56). The reason was that the lane split of the gradient loop then depended on that scalar. Since v0.4.65 `split_gather` splits the loop without it, so the guard only kept a second full read of the weight matrix in the adjoint of the output layer of `mlp3`. It is removed with its helpers (`agen_dse_has_array_acc`, `agen_dse_self_scalars!`, `agen_dse_acc_stored!`) and its two sabotage cases; the unit "a tanh layer then a linear output layer" now expects the store to be dropped. Of the 22 bench kernels only `mlp3` and `mpnn_gather` change text with `primal_outputs = false` (the second loses one dead store).

**v0.4.69: `row_block` and `col_block` default to 256 (were 0).** Both keywords keep their meaning (the smallest inner length `N` for which the twin is launched; `0` turns the twin off, which gives the v0.4.68 text). Reason: with the defaults of v0.4.68 the opt-in gains of mlp3_push (`row_block`: 79M 3.11 to 2.61 ms; `col_block`: a further 22 %, 8 % and 9 % at 3M, 13M and 79M) were invisible to anyone who did not know the keywords. Both twins are CUDA-only, Float64-only, matched on an exact kernel shape, and every launch tests its sizes at run time and otherwise runs the plain kernel. Text survey before the change: adjoint, adjoint with `primal_outputs = false` and HVP of the 22 bench kernels and the 161 corpus kernels, CUDA and JACC, generated with both defaults and with both set to 0: only mlp3_push and the corpus kernel matvec_loss change (CUDA only; JACC and all other files are byte-identical). `validate_rowblock.jl` and `validate_colblock.jl` now compare the keyword at 256 with the keyword at 0 and check that the omitted keyword equals 256.

**v0.4.70: scratch arrays of the contraction twins are freed at once.** `cgen_contraction_apply` allocated a scratch `CuArray` at each launch site (`__cfs_<kernel>` for a cuBLAS forward product, `__ct_g`, `__ct_g2` and the forward-stage scratch for an adjoint group) and left it to the garbage collector. Since the cuBLAS default (v0.4.62) the arrays of all contractions of one call were live together: transformer_block, V100, adjoint peak 338/1879/4161 MB (v0.4.61, or `cublas = 0`) against 415/2124/4641 MB (v0.4.62 to v0.4.69). `cgen_free_scratch(sc)` emits `CUDA.unsafe_free!(sc)` after the last kernel or gemm that reads the array, in the forward body and at the end of the adjoint group body. The free is stream-ordered, so queued kernels still read the array, and the CUDA.jl pool reuses the block for the next contraction. Adjoint peak after: 348/1554/3500 MB, adjoint time unchanged. The fallback branch (plain kernel) allocates nothing. `validate_cublas.jl` checks the frees in the unit phase and has two sabotage cases (slice 21:22); `ownership_shim.jl` gets `CUDA.unsafe_free!` (logged in `FREED`). The test `validate_carry.jl` keeps its fresh modules alive and turns the collector off around the eval, the same Julia 1.11 crash guard as `validate_hfuse.jl`.

**v0.8.35: framed stencils (`gather_stencil` level 6, opt-in; `true` stays 5, the v0.4.67 text; see the V100 result at the end of this entry).**
Level 6 gathers the adjoint of a *framed* 2D or 3D stencil: a loop over the interior cells of a flat grid with row length `ld`, where the cell index is `p = o + j * ld + i + 1` (plus `k * ld2` in 3D) with run-time `o` and `ld`, and the receiving arrays are read at `p` plus constant shifts. `cgen_gather_framed_loop` writes a gather loop `__gf_<tag>` over the memory elements of the box. The thread owns element `q`, decodes its digits with `mod` and `div` by `ld`, and tests each offset against the box (one test per digit). The proofs: the digit window needs `ld >= E + (dmax - dmin)`, which `cgen_gather_ge` checks on the outer definitions; the loop starts at 1, steps by 1 or -1 and covers the whole box; the cell index is one raw polynomial; no coordinate is reassigned; the gathered array is never read; other written arrays are owned at `p`. The rest of the loop stays as the residual `__gr_<tag>`.
Stage B (`STADE_GATHER_FRAMED_FOLD=0` turns it off) folds a later or next-pass residual into a framed gather loop (the zero-fold and the carry fold for framed loops). The conditions: equal geometry, same cell polynomial, the cell lies inside the digit windows and the lexicographic range of the offsets, no other thread reads an array that the residual writes, and no scalar of the residual is read later. The folded block is wrapped in the cell conditions. `STADE_GATHER_RATIO` and `STADE_GATHER_CAP` keep their meaning; the cost gate also applies here (a replay that costs more than the scatter is refused).
Corpus: `framed_jacobi2d.jl` and `framed_jacobi3d.jl`. `test/validate_gather_framed.jl` has 33 units against the original on the host, 12 fold units, switch units, the corpus phase (adjoint and HVP, with and without fusion, with the oracles) and about 37 sabotage cases. In the mg2d adjoint, level 6 gathers 37 framed loops. 22 residual loops remain. Seven non-relaxation loops are refused by the cost gate, and the transfer loops are out of scope. The GPU text dump of the corpus (2454 sections) is byte-identical to level 5 except for the new framed kernels.
v0.8.38 repaired a defect of the fold of v0.8.35: the folded residual recomputed its cell index `p` through `mod` and `div`, so the device gate saw two indices of one array and left the loop on the host. The multigrid adjoint kept 30 framed gather loops on the host, and one call took about 60 s at the tiny size (benchmark job 2112816 hit its 30-minute limit). Now a scalar of the residual that is its cell index is replaced by the address of the thread (`q` plus a constant shift). `test/validate_gather_framed.jl` has an offload phase that counts framed gather loops left on the host on the two framed kernels, on the multigrid kernel and on the CUDA file of the benchmark kit (`primal_outputs = false`, `fresh_gradient = true`, `gather_stencil = 6`). The corpus kernels did not show the defect before the multigrid kernel did.
V100 result of level 6 on the multigrid adjoint (`mg2d_poisson`, Float32, jobs 2112865 and 2112867, `benchmarks/stade_vs_jax/results/mg2d_framed_gather_2026-12-06/README.md`): the adjoint at n2047 takes 14.20 ms at level 5, 13.58 ms at level 6 without the fold (`STADE_GATHER_FRAMED_FOLD=0`) and 13.97 ms with it. At n1023 and n511 level 6 is slower (+2.7 to +5.6 % and +7.5 to +25 %). So `true` stays at level 5.
