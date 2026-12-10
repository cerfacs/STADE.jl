include(joinpath(@__DIR__, "sabotage_run.jl"))
# ==================== validate_gather_framed.jl =====================
# Checks the gather form of a scatter loop over a framed grid (gather_stencil level 6, cgen_gather_framed_loop).
# A framed grid keeps its cells in a flat array. The loop runs over the interior cells (a flattened box, coordinates from mod and div), and a cell has the linear
# index `p = o + j * ld + i + 1` (plus `k * ld2` in 3D) with run-time offset o and row length ld. The frame is the ring of cells around the box.
#   - units: scatter loops whose targets are `p` plus a shift of whole rows and columns (5 and 9 points, 7 points in 3D, wider frames, a box that is not a square,
#     a descending loop, a loop with the index scalars assigned twice) run before and after the rewrite on random arrays for n from 0 to 8 and two offsets; the frame
#     cells receive terms too, so every cell of every array is compared
#   - refusals: loops that look like a framed scatter and are not (a row length that is not provably wide enough, a term at the loop variable, a read of the gathered
#     array, a shift that is not a whole stride, a transposed index, a loop that does not start at 1); each must come back with no gather loop and the same result
#   - SABOTAGE: edits of the new code, each of which one check must catch.
#   - corpus: every kernel of the corpus, adjoint and HVP, with and without fusion, goes through the oracles with level 6 applied; the two framed kernels must be rewritten
#   julia validate_gather_framed.jl        units, corpus, sabotage
isdefined(Main, :STADE) || include(joinpath(@__DIR__, "..", "src", "STADE.jl"))
using Random

# the loops of a body whose variable starts with `prefix` (a plain loop: a recursive generator here crashed Julia 1.10.11)
function gf_count(body, prefix::String)
    n = 0
    for s in body
        s.kind == :for && startswith(string(s.var), prefix) && (n += 1)
        if s.kind == :for || s.kind == :while
            n += gf_count(s.body, prefix)
        elseif s.kind == :if
            n += gf_count(s.then, prefix) + gf_count(s.els, prefix)
        end
    end
    return n
end
gf_count_framed(body) = gf_count(body, "__gf_")

# every source is a function f(ub, vb, wb, nf, off): two arrays of cells, the box size and the offset of the grid in the arrays
# the grid is n1 x m1 interior cells with a frame of `fw` cells (ld1 = n1 + 2 * fw)
gf_head(fw = 1, m = "n1", pre = "") = """function f(ub, vb, wb, nf, off)
    n1 = nf
    m1 = $(m)
    ld1 = n1 + $(2 * fw)
    o1 = off
$(pre)"""
# the 2D loop with the coordinates, the cell index, and a body
gf_loop2(head, body; fw = 1, m = "n1", pidx = "o1 + j * ld1 + i + 1", pre = "") = gf_head(fw, m, pre) * """    for $(head)
        i = mod(idx - 1, n1) + 1
        j = div(idx - 1, n1) + 1
        p = $(pidx)
$(body)
    end
    return nothing
end"""

const GF_J = """        c = vb[p]
        vb[p] = 0.0
        d = 0.2 * c
        ub[p] = ub[p] + d
        ub[p - 1] = ub[p - 1] + d
        ub[p + 1] = ub[p + 1] + d
        ub[p - ld1] = ub[p - ld1] + d
        ub[p + ld1] = ub[p + ld1] + d"""

# the adjoint of a weighted Jacobi sweep, as STADE writes it for the multigrid kernel (index scalars, a second array that accumulates at the cell)
const GF_ADJ = """    n1 = nf
    ld1 = n1 + 2
    o1 = off
    for idx = n1 * n1:-1:1
        t0 = idx - 1
        i = mod(t0, n1) + 1
        j = div(t0, n1) + 1
        p = o1 + j * ld1 + i + 1
        old = vb[p]
        vb[p] = 0.0
        cs = 0.2 * old
        ub[p] = ub[p] + cs
        ub[p - 1] = ub[p - 1] + cs
        ub[p + 1] = ub[p + 1] + cs
        ub[p - ld1] = ub[p - ld1] + cs
        ub[p + ld1] = ub[p + ld1] + cs
        vb[p] = vb[p] + 3.0 * cs
    end"""

# the box of the 3D loop: coordinates and the cell index with a plane stride
gf_loop3(body; pidx = "o1 + k * ld2 + j * ld1 + i + 1", head = "idx = 1:n1 * nn", ld2 = "ld1 * ld1") = """function f(ub, vb, wb, nf, off)
    n1 = nf
    nn = n1 * n1
    ld1 = n1 + 2
    ld2 = $(ld2)
    o1 = off
    for $(head)
        i = mod(idx - 1, n1) + 1
        j = mod(div(idx - 1, n1), n1) + 1
        k = div(idx - 1, nn) + 1
        p = $(pidx)
$(body)
    end
    return nothing
end"""

# (label, expected number of framed gather loops, source[, true to run with the default cost gate])
const GF_UNIT_RAW = [
    ("5 points, the cell and four neighbours, an owned array that is zeroed", 1, gf_loop2("idx = 1:n1 * n1", GF_J)),
    ("the loop descends", 1, gf_loop2("idx = n1 * n1:-1:1", GF_J)),
    ("9 points, the diagonals included", 1, gf_loop2("idx = 1:n1 * n1", """        c = vb[p]
        ub[p - ld1 - 1] = ub[p - ld1 - 1] + c
        ub[p - ld1] = ub[p - ld1] + 2.0 * c
        ub[p - ld1 + 1] = ub[p - ld1 + 1] + c
        ub[p - 1] = ub[p - 1] + 2.0 * c
        ub[p] = ub[p] + 4.0 * c
        ub[p + 1] = ub[p + 1] + 2.0 * c
        ub[p + ld1 - 1] = ub[p + ld1 - 1] + c
        ub[p + ld1] = ub[p + ld1] + 2.0 * c
        ub[p + ld1 + 1] = ub[p + ld1 + 1] + c""")),
    ("shifts of two cells, a frame two cells wide", 1, gf_loop2("idx = 1:n1 * n1", """        c = vb[p]
        ub[p - 2 * ld1] = ub[p - 2 * ld1] + c
        ub[p - 2] = ub[p - 2] + 0.5 * c
        ub[p + 2] = ub[p + 2] + 0.25 * c
        ub[p + ld1 * 2] = ub[p + ld1 * 2] + 2.0 * c
        ub[p + ld1 - 1] = ub[p + ld1 - 1] + 3.0 * c"""; fw = 2)),
    ("a box that is not a square", 1, gf_loop2("idx = 1:n1 * m1", GF_J; m = "n1 + 2")),
    ("two arrays that receive, one with a one-sided stencil, a third array only read", 1, gf_loop2("idx = 1:n1 * n1", """        c = wb[p]
        ub[p + 1] = ub[p + 1] + c
        ub[p - ld1] = ub[p - ld1] + 2.0 * c
        vb[p - 1] = vb[p - 1] + 0.5 * c
        vb[p + ld1] = vb[p + ld1] + c""")),
    ("the cell index in a different order of terms", 1, gf_loop2("idx = 1:n1 * n1", GF_J; pidx = "1 + i + ld1 * j + o1")),
    ("the cell index with (j - 1) and an offset that holds the frame", 1, gf_loop2("idx = 1:n1 * n1", GF_J; pidx = "o1 + (j - 1) * ld1 + i + ld1 + 1")),
    ("the adjoint of a Jacobi sweep, index scalars, an array that also accumulates at the cell", 1, "function f(ub, vb, wb, nf, off)\n" * GF_ADJ * "\n    return nothing\nend"),
    ("the index scalars assigned twice (a forward and a backward part)", 1, """function f(ub, vb, wb, nf, off)
    n1 = nf
    ld1 = n1 + 2
    o1 = off
    for idx = 1:n1 * n1
        t0 = idx - 1
        t1 = mod(t0, n1) + 1
        i = t1
        t2 = div(t0, n1) + 1
        j = t2
        p = o1 + j * ld1 + i + 1
        res = 2.0 * vb[p] + 1.5
        i = t1
        j = t2
        p = o1 + j * ld1 + i + 1
        old = vb[p]
        vb[p] = 0.0
        ub[p] = ub[p] + 4.0 * old
        ub[p - 1] = ub[p - 1] + (-old)
        ub[p + 1] = ub[p + 1] + (-old)
        ub[p - ld1] = ub[p - ld1] + (-old)
        ub[p + ld1] = ub[p + ld1] + (-old)
    end
    return nothing
end"""),
    ("7 points in 3D with a plane stride", 1, gf_loop3("""        c = vb[p]
        vb[p] = 0.0
        ub[p] = ub[p] + 6.0 * c
        ub[p - 1] = ub[p - 1] + (-c)
        ub[p + 1] = ub[p + 1] + (-c)
        ub[p - ld1] = ub[p - ld1] + (-c)
        ub[p + ld1] = ub[p + ld1] + (-c)
        ub[p - ld2] = ub[p - ld2] + (-c)
        ub[p + ld2] = ub[p + ld2] + (-c)""")),
    ("3D, the loop descends, a diagonal in two directions", 1, gf_loop3("""        c = vb[p]
        ub[p - ld2 - ld1] = ub[p - ld2 - ld1] + c
        ub[p + ld2 + 1] = ub[p + ld2 + 1] + 2.0 * c
        ub[p - 1] = ub[p - 1] + 3.0 * c
        ub[p + 1] = ub[p + 1] + 0.5 * c
        ub[p - ld1] = ub[p - ld1] + 4.0 * c
        ub[p + ld1] = ub[p + ld1] + 0.25 * c
        ub[p] = ub[p] + c"""; head = "idx = n1 * nn:-1:1")),
    # refusals: the loop comes back with no framed gather loop
    ("a row length that cannot be proved from the definitions is refused", 0, replace(gf_loop2("idx = 1:n1 * n1", GF_J), "    ld1 = n1 + 2\n" => "    ld1 = n1 + 2 + div(off, off + 1)\n")),
    ("a row length of n + 1 is too narrow for a shift of one column", 0, gf_loop2("idx = 1:n1 * n1", GF_J; fw = 0)),
    ("a term at the loop variable is refused", 0, gf_loop2("idx = 1:n1 * n1", GF_J * "\n        ub[idx] = ub[idx] + c")),
    ("the gathered array is also read", 0, gf_loop2("idx = 1:n1 * n1", GF_J * "\n        vb[p] = vb[p] + ub[p + 1]")),
    ("a shift that is not a whole stride is refused", 0, gf_loop2("idx = 1:n1 * n1", """        c = vb[p]
        ub[p + n1] = ub[p + n1] + c
        ub[p - 1] = ub[p - 1] + c""")),
    ("a transposed cell index is refused", 0, gf_loop2("idx = 1:n1 * n1", GF_J; pidx = "o1 + i * ld1 + j + 1")),
    ("a loop that starts at 2 is refused", 0, gf_loop2("idx = 2:n1 * n1", GF_J)),
    ("a loop that stops before the end of the box is refused", 0, gf_loop2("idx = 1:n1 * n1 - 1", GF_J)),
    ("a last coordinate that wraps with mod accepts a loop of the box length", 1, gf_head() * """    for idx = 1:n1 * n1
        i = mod(idx - 1, n1) + 1
        j = mod(div(idx - 1, n1), n1) + 1
        p = o1 + j * ld1 + i + 1
""" * GF_J * """
    end
    return nothing
end"""),
    ("a loop that runs twice around a box with a wrapped last coordinate is refused", 0, gf_head() * """    for idx = 1:2 * n1 * n1
        i = mod(idx - 1, n1) + 1
        j = mod(div(idx - 1, n1), n1) + 1
        p = o1 + j * ld1 + i + 1
""" * GF_J * """
    end
    return nothing
end"""),
    ("a loop that stops before the end of a box with a wrapped last coordinate is refused", 0, gf_head() * """    for idx = 1:n1 * n1 - n1
        i = mod(idx - 1, n1) + 1
        j = mod(div(idx - 1, n1), n1) + 1
        p = o1 + j * ld1 + i + 1
""" * GF_J * """
    end
    return nothing
end"""),
    ("a stride of two columns in the cell index is refused", 0, gf_loop2("idx = 1:n1 * n1", GF_J; pidx = "o1 + j * ld1 + 2 * i + 1")),
    ("a second gathered array at a transposed cell index is refused", 0, gf_loop2("idx = 1:n1 * n1", GF_J * "\n" * """        wb[o1 + i * ld1 + j + 1] = wb[o1 + i * ld1 + j + 1] + c
        wb[o1 + i * ld1 + j + 2] = wb[o1 + i * ld1 + j + 2] + c""")),
    ("another array written at a cell that is not p is refused", 0, gf_loop2("idx = 1:n1 * n1", GF_J * "\n        vb[p + 1] = c")),
    ("a carried scalar is refused", 0, gf_loop2("idx = 1:n1 * n1", """        s = s + vb[p]
        ub[p] = ub[p] + s
        ub[p + 1] = ub[p + 1] + s"""; pre = "    s = 0.0\n")),
    ("a cell index that adds the loop variable is refused", 0, gf_loop2("idx = 1:n1 * n1", GF_J; pidx = "o1 + j * ld1 + i + 1 + idx")),
    ("a zero multiple of the loop variable in the cell index changes nothing", 1, gf_loop2("idx = 1:n1 * n1", GF_J; pidx = "o1 + j * ld1 + i + 1 + 0 * idx")),
    ("only a shift of zero keeps the plain loop", 0, gf_loop2("idx = 1:n1 * n1", """        c = vb[p]
        ub[p] = ub[p] + c""")),
    ("a coordinate that is reassigned is refused", 0, gf_loop2("idx = 1:n1 * n1", "        i = i + 1\n" * GF_J)),
    ("a cell index assigned twice with different values is refused", 0, gf_loop2("idx = 1:n1 * n1", """        c = vb[p]
        ub[p] = ub[p] + c
        ub[p + 1] = ub[p + 1] + c
        p = o1 + j * ld1 + i + 2
        ub[p] = ub[p] + 2.0 * c
        ub[p - ld1] = ub[p - ld1] + c""")),
    ("a second cell index scalar (the left neighbour) read by the term", 1, gf_loop2("idx = 1:n1 * n1", """        pl = p - 1
        c = vb[pl] + 0.5 * wb[p]
        ub[p] = ub[p] + c
        ub[p + 1] = ub[p + 1] + 2.0 * c
        ub[p - ld1] = ub[p - ld1] + 3.0 * c
        ub[p + ld1] = ub[p + ld1] + c
        ub[p - 1] = ub[p - 1] + c""")),
    ("a row base scalar that is not a cell index, used by the term", 1, gf_head() * """    for idx = 1:n1 * n1
        i = mod(idx - 1, n1) + 1
        j = div(idx - 1, n1) + 1
        rowb = o1 + j * ld1
        p = rowb + i + 1
        c = vb[p] + 0.001 * rowb
        ub[p] = ub[p] + c
        ub[p + 1] = ub[p + 1] + 2.0 * c
        ub[p - ld1] = ub[p - ld1] + 3.0 * c
        ub[p + ld1] = ub[p + ld1] + c
        ub[p - 1] = ub[p - 1] + c
    end
    return nothing
end"""),
    ("the term holds the loop variable", 1, gf_loop2("idx = 1:n1 * n1", """        c = vb[p] + 0.001 * idx
        ub[p] = ub[p] + c
        ub[p + 1] = ub[p + 1] + 2.0 * c
        ub[p - ld1] = ub[p - ld1] + 3.0 * c
        ub[p + ld1] = ub[p + ld1] + c
        ub[p - 1] = ub[p - 1] + c""")),
    ("an owned array at a transposed cell index is refused", 0, gf_loop2("idx = 1:n1 * n1", """        c = vb[o1 + i * ld1 + j + 1]
        vb[o1 + i * ld1 + j + 1] = 0.0
        ub[p] = ub[p] + c
        ub[p + 1] = ub[p + 1] + 2.0 * c
        ub[p - ld1] = ub[p - ld1] + 3.0 * c
        ub[p + ld1] = ub[p + ld1] + c
        ub[p - 1] = ub[p - 1] + c""")),
    ("coordinates that are decoded from the loop variable without the minus one are refused", 0, gf_head() * """    for idx = 1:n1 * n1
        i = mod(idx, n1) + 1
        j = div(idx, n1) + 1
        p = o1 + j * ld1 + i + 1
        c = vb[p]
        ub[p] = ub[p] + c
        ub[p + 1] = ub[p + 1] + 2.0 * c
        ub[p - ld1] = ub[p - ld1] + 3.0 * c
        ub[p + ld1] = ub[p + ld1] + c
        ub[p - 1] = ub[p - 1] + c
    end
    return nothing
end"""),
    # the cost gate: the replay of a Jacobi sweep is cheaper than six atomic adds, a chain of sines replayed at two offsets is not
    ("the 5-point Jacobi sweep passes the default cost gate", 1, gf_loop2("idx = 1:n1 * n1", GF_J), true),
    ("a replay that costs more than the scatter is refused by the default cost gate", 0, gf_loop2("idx = 1:n1 * n1", """        c = wb[p]
        d1 = sin(c)
        d2 = sin(d1)
        d3 = sin(d2)
        ub[p + 1] = ub[p + 1] + d3
        ub[p - 1] = ub[p - 1] + d3"""), true),
]
const GF_UNIT = [length(u) == 4 ? u : (u..., false) for u in GF_UNIT_RAW]

# ---- the zero-fold: a chain of two sweeps, the zeroing loop of the first goes into the gather loop of the second ----
gf_swap(t) = replace(replace(replace(t, "ub" => "@@"), "vb" => "ub"), "@@" => "vb")
# one loop over the cells of a 2D box: the coordinates, the cell index, a body
gf_floop(head, body; pidx = "o1 + j * ld1 + i + 1") = """    for $(head)
        i = mod(idx - 1, n1) + 1
        j = div(idx - 1, n1) + 1
        p = $(pidx)
$(body)
    end
"""
gf_floop3(head, body; pidx = "o1 + k * ld2 + j * ld1 + i + 1") = """    for $(head)
        i = mod(idx - 1, n1) + 1
        j = mod(div(idx - 1, n1), n1) + 1
        k = div(idx - 1, nn) + 1
        p = $(pidx)
$(body)
    end
"""
gf_indent(t) = join(["    " * l for l in split(t, "\n"; keepempty = false)], "\n") * "\n"
gf_timeloop(loops) = "    for s = 1:3\n" * gf_indent(join(loops)) * "    end\n"
gf_chain(loops; pre = "", post = "", m = "n1") = gf_head(1, m, pre) * join(loops) * post * "    return nothing\nend"
gf_chain3(loops) = "function f(ub, vb, wb, nf, off)\n    n1 = nf\n    nn = n1 * n1\n    ld1 = n1 + 2\n    ld2 = ld1 * ld1\n    o1 = off\n" * join(loops) * "    return nothing\nend"
const GF_A = GF_J
const GF_B = gf_swap(GF_J)
const GF_H = "idx = 1:n1 * n1"
const GF_J3 = """        c = vb[p]
        vb[p] = 0.0
        d = 0.1 * c
        ub[p] = ub[p] + d
        ub[p - 1] = ub[p - 1] + d
        ub[p + 1] = ub[p + 1] + d
        ub[p - ld1] = ub[p - ld1] + d
        ub[p + ld1] = ub[p + ld1] + d
        ub[p - ld2] = ub[p - ld2] + d
        ub[p + ld2] = ub[p + ld2] + d"""

# (label, framed gather loops, residual loops left, source)
const GF_FOLD = [
    ("two sweeps: the zeroing of the first goes into the second", 2, 1, gf_chain([gf_floop(GF_H, GF_A), gf_floop(GF_H, GF_B)]), ["__gw_"], ["p_z"]),
    ("three sweeps", 3, 1, gf_chain([gf_floop(GF_H, GF_A), gf_floop(GF_H, GF_B), gf_floop(GF_H, GF_A)]), ["__gw_"], String[]),
    ("the second loop descends", 2, 1, gf_chain([gf_floop(GF_H, GF_A), gf_floop("idx = n1 * n1:-1:1", GF_B)]), ["__gw_"], String[]),
    ("3D, two sweeps", 2, 1, gf_chain3([gf_floop3("idx = 1:n1 * nn", GF_J3), gf_floop3("idx = 1:n1 * nn", gf_swap(GF_J3))]), ["__gw_"], String[]),
    ("a loop of sweeps: the zeroing that ends the loop goes into the first gather loop of the next pass", 2, 1, gf_chain([gf_timeloop([gf_floop(GF_H, GF_A), gf_floop(GF_H, GF_B)])]), ["__gw_", "__zf"], String[]),
    ("the zeroed array is touched at an index written out in the loop (coordinates in the index, not the cell scalar)", 2, 1, gf_chain([gf_floop(GF_H, """        c = vb[o1 + j * ld1 + i + 1]
        vb[o1 + j * ld1 + i + 1] = 0.0
        d = 0.2 * c
        ub[p] = ub[p] + d
        ub[p - 1] = ub[p - 1] + d
        ub[p + 1] = ub[p + 1] + d
        ub[p - ld1] = ub[p - ld1] + d
        ub[p + ld1] = ub[p + ld1] + d"""), gf_floop(GF_H, GF_B)]), ["__gw_"], String[]),
    ("the zeroed array is touched at the cell below (a shifted cell index scalar)", 2, 1, gf_chain([gf_floop(GF_H, """        pn = p + ld1
        c = vb[pn]
        vb[pn] = 0.0
        d = 0.2 * c
        ub[p] = ub[p] + d
        ub[p - 1] = ub[p - 1] + d
        ub[p + 1] = ub[p + 1] + d
        ub[p - ld1] = ub[p - ld1] + d
        ub[p + ld1] = ub[p + ld1] + d"""), gf_floop(GF_H, """        pn = p + ld1
        c = ub[p]
        ub[p] = 0.0
        d = 0.2 * c
        vb[p] = vb[p] + d
        vb[p - 1] = vb[p - 1] + d
        vb[p + 1] = vb[p + 1] + d
        vb[p - ld1] = vb[p - ld1] + d
        vb[p + ld1] = vb[p + ld1] + d""")]), ["__gw_"], ["pn_z"]),
    ("the zeroed array is touched one cell to the left of the second loop's cell", 2, 1, gf_chain([gf_floop(GF_H, """        pn = p - 1
        c = vb[pn]
        vb[pn] = 0.0
        d = 0.2 * c
        ub[p] = ub[p] + d
        ub[p - 1] = ub[p - 1] + d
        ub[p + 1] = ub[p + 1] + d
        ub[p - ld1] = ub[p - ld1] + d
        ub[p + ld1] = ub[p + ld1] + d"""), gf_floop(GF_H, """        pn = p - 1
        c = ub[p]
        ub[p] = 0.0
        d = 0.2 * c
        vb[p] = vb[p] + d
        vb[p - 1] = vb[p - 1] + d
        vb[p + 1] = vb[p + 1] + d
        vb[p - ld1] = vb[p - ld1] + d
        vb[p + ld1] = vb[p + ld1] + d""")]), ["__gw_"], ["pn_z"]),
    ("the second loop reads, at other cells, an array that the first zeroes", 2, 2, gf_chain([gf_floop(GF_H, GF_A * "\n        wb[p] = 0.0"), gf_floop(GF_H, """        c = ub[p] + wb[p]
        ub[p] = 0.0
        d = 0.2 * c
        vb[p] = vb[p] + d
        vb[p - 1] = vb[p - 1] + d
        vb[p + 1] = vb[p + 1] + d
        vb[p - ld1] = vb[p - ld1] + d
        vb[p + ld1] = vb[p + ld1] + d""")]), String[], ["__gw_"]),
    ("the second loop covers another box", 2, 2, gf_chain([gf_floop(GF_H, GF_A), gf_floop("idx = 1:n1 * m1", GF_B)]; m = "n1 + 2"), String[], ["__gw_"]),
    ("the second loop has another cell index", 2, 2, gf_chain([gf_floop(GF_H, GF_A), gf_floop(GF_H, GF_B; pidx = "o1 + j * ld1 + i + 2")]), String[], ["__gw_"]),
    ("a scalar of the zeroing loop is read after the loops", 2, 2, gf_chain([gf_floop(GF_H, GF_A * "\n        e = 0.5 * c"), gf_floop(GF_H, GF_B)]; pre = "    e = 0.0\n", post = "    wb[1] = e\n"), String[], ["__gw_"]),
    ("the zeroing loop touches two cells", 2, 2, gf_chain([gf_floop(GF_H, GF_A * "\n        wb[p + 1] = 0.0"), gf_floop(GF_H, GF_B)]), String[], ["__gw_"]),
    ("the cell lies outside the digits of the terms", 2, 2, gf_chain([gf_floop(GF_H, GF_A), gf_floop(GF_H, """        c = ub[p]
        ub[p] = 0.0
        vb[p - ld1 - 1] = vb[p - ld1 - 1] + c
        vb[p + ld1 - 1] = vb[p + ld1 - 1] + 2.0 * c""")]), String[], ["__gw_"]),
    ("the cell lies below the range of the threads", 2, 2, gf_chain([gf_floop(GF_H, GF_A), gf_floop(GF_H, """        c = ub[p]
        ub[p] = 0.0
        vb[p + ld1] = vb[p + ld1] + c
        vb[p + 1] = vb[p + 1] + 2.0 * c""")]), String[], ["__gw_"]),
]

# the original and the rewritten function on the same random arrays; returns (framed gather loops, largest difference)
# the cost gate is set by the caller (STADE_GATHER_RATIO): off for the structural units, on for the units that test it
# one module for every generated function (a module for every unit made the run crash now and then, in 1 run of 4, inside Julia 1.10.11)
const GF_MOD = Module()
const GF_COUNT = Ref(0)
function gf_run(gk; level = 6, ns = (0, 1, 2, 3, 4, 5, 8), three = false)
    g = Base.invokelatest(STADE.cgen_gather_stencil, gk, level)
    GF_COUNT[] += 1
    f0 = Core.eval(GF_MOD, STADE.cgen_gather_function_expr(merge(gk, (name = Symbol("f0_", GF_COUNT[]),))))
    f1 = Core.eval(GF_MOD, STADE.cgen_gather_function_expr(merge(g, (name = Symbol("f1_", GF_COUNT[]),))))
    rng = Random.Xoshiro(STADE.val_stable_seed(string(gk.name, level, three)))
    worst = 0.0
    for n in ns
        w = n + 8
        off = 3 * w * w + 5
        len = off + 3 * (three ? w * w * w : w * w) + 5
        for o in (off, off + 7)
            base = [STADE.val_randn(rng, len) for _ in 1:3]
            a0 = Any[copy(base[1]), copy(base[2]), copy(base[3]), n, o]
            a1 = Any[copy(base[1]), copy(base[2]), copy(base[3]), n, o]
            Base.invokelatest(f0, a0[1], a0[2], a0[3], n, o)
            Base.invokelatest(f1, a1[1], a1[2], a1[3], n, o)
            for k in 1:3
                worst = max(worst, maximum(abs.(a0[k] .- a1[k])))
            end
        end
    end
    return gf_count_framed(g.body), worst, gf_count(g.body, "__gr_"), string(STADE.cgen_gather_function_expr(g))
end

# one unit: (passed, message). There is no try block around the run: a try block above a call of a generated function crashed Julia 1.10.11 (a segfault in the call).
function gf_one(label, want, src, gate)
    ENV["STADE_GATHER_RATIO"] = gate ? "0.8" : "1000"
    gk = STADE.cgen_ingest(Meta.parse(src))
    loops, worst, _, _ = gf_run(gk; three = occursin("ld2", src))
    return (loops == want && worst <= 1e-12, "$(label): $(loops) framed gather loop(s) (want $(want)), max difference $(worst)")
end

# a fold unit: (label, framed gather loops, residual loops that are left, source); the residual loops that a fold takes into a gather loop are not left
# `has` and `hasnot` are texts that the rewritten function has to contain and must not contain: `__gw_` is the cell of a folded zeroing loop, `__zf` the flag of a carried fold
function gf_fold_one(label, want, want_res, src, has, hasnot)
    ENV["STADE_GATHER_RATIO"] = "1000"
    gk = STADE.cgen_ingest(Meta.parse(src))
    loops, worst, res, txt = gf_run(gk; three = occursin("ld2", src))
    ok = loops == want && res == want_res && worst <= 1e-12 && all(h -> occursin(h, txt), has) && !any(h -> occursin(h, txt), hasnot)
    return (ok, "$(label): $(loops) framed gather loop(s) (want $(want)), $(res) residual loop(s) (want $(want_res)), folded $(occursin("__gw_", txt)), carried $(occursin("__zf", txt)), max difference $(worst)")
end

function gf_unit_checks()
    bad = 0
    for (label, want, src, gate) in GF_UNIT
        ok, msg = gf_one(label, want, src, gate)
        println(rpad(ok ? "ok" : "FAIL", 6), msg)
        flush(stdout)
        ok || (bad += 1)
    end
    for (label, want, want_res, src, has, hasnot) in GF_FOLD
        ok, msg = gf_fold_one(label, want, want_res, src, has, hasnot)
        println(rpad(ok ? "ok" : "FAIL", 6), msg)
        flush(stdout)
        ok || (bad += 1)
    end
    # the switch that keeps the residual loops apart: the first two units of the fold list, with the switch on
    ENV["STADE_GATHER_FRAMED_FOLD"] = "0"
    for (label, want, want_res, src, has, hasnot) in GF_FOLD[1:2]
        ok, msg = gf_fold_one("the switch is off, " * label, want, want, src, String[], ["__gw_"])
        println(rpad(ok ? "ok" : "FAIL", 6), msg)
        flush(stdout)
        ok || (bad += 1)
    end
    delete!(ENV, "STADE_GATHER_FRAMED_FOLD")
    delete!(ENV, "STADE_GATHER_RATIO")
    return bad
end

# every kernel of the corpus, adjoint and HVP, with and without fusion: the code rewritten at level 6 must pass the oracles. Returns (ok, framed loops added by level 6)
function gf_kernel_check(path::String, fuse::Bool, mode::Symbol, scratch::String)
    name = splitext(basename(path))[1]
    primal_expr = STADE.io_read_corpus_entry(path)
    kernel = STADE.parse_kernel(primal_expr)
    yp = joinpath(scratch, name * ".yaml")
    Random.seed!(STADE.val_stable_seed(name))
    isfile(yp) || STADE.stade_generate_baseline_file(path; yaml_path = yp)
    baseline = STADE.io_read_baseline_yaml(yp)
    STADE.val_coerce_int_arrays!(kernel, baseline.values)
    adj = STADE.stade_adjoint(primal_expr; keep_push_pop = false, fuse_ii_loops = fuse)
    stack_arg_names = Symbol[a for a in adj.initstacks.args[1].args[2:end]]
    nfr = Ref(0)
    function rewrite(e)
        gk = STADE.cgen_ingest(e)
        gk2 = STADE.cgen_gather_stencil(gk, 6)
        nfr[] += gf_count_framed(gk2.body)
        return STADE.cgen_gather_function_expr(gk2)
    end
    adj2 = merge(adj, (adjoint = rewrite(adj.adjoint),))
    if mode == :adjoint
        r = STADE.val_validate_adjoint(kernel, primal_expr, adj2, baseline; trials = 3, epsilon = 1e-6, rtol = 1e-3, stack_arg_names = stack_arg_names)
    else
        hv = STADE.stade_hvp(primal_expr; keep_push_pop = false, fuse_ii_loops = fuse)
        hv2 = merge(hv, (hvp = rewrite(hv.hvp),))
        r = STADE.val_validate_hvp(kernel, primal_expr, adj2, hv2, baseline; trials = 3, epsilon = 1e-6, rtol = 1e-3, stack_arg_names = stack_arg_names)
    end
    return r.ok, nfr[]
end

# the loops of a host expression whose variable starts with `prefix` (these are the loops that did not reach the device)
function gf_host_loops(e, prefix::String)
    e isa Expr || return 0
    n = (e.head == :for && e.args[1] isa Expr && e.args[1].head == :(=) && startswith(string(e.args[1].args[1]), prefix)) ? 1 : 0
    for a in e.args
        n += gf_host_loops(a, prefix)
    end
    return n
end

# the framed gather loops that stay on the host after the GPU conversion of the adjoint or the HVP (the host runs them one scalar device read at a time)
function gf_offload_check(path::String, mode::Symbol, fuse::Bool, scratch::String)
    gen = mode == :adjoint ? STADE.stade_adjoint_file : STADE.stade_hvp_file
    out = joinpath(scratch, splitext(basename(path))[1] * (mode == :adjoint ? "_b.jl" : "_hv.jl"))
    gen(path, out; keep_push_pop = false, fuse_ii_loops = fuse)
    host = 0
    total = 0
    for e in STADE.io_read_kernel_bundle(out)
        g = STADE.stade_gpu(e, STADE.cgen_backend_cuda(); inbounds = false, dead_scalars = false, split_reduce = 0, contraction = 0, gather_stencil = 6)
        host += gf_host_loops(g.host, "__gf_")
        total += sum(Int[occursin("__gf_", string(k)) for k in g.kernels]; init = 0)
    end
    return host, total
end

# the same count on the CUDA file that the benchmark kit makes (primal_outputs = false, fresh_gradient = true, the whole GPU pipeline with its default passes)
function gf_offload_file_check(path::String, mode::Symbol, scratch::String)
    base = joinpath(scratch, splitext(basename(path))[1] * "_k")
    gen = mode == :adjoint ? STADE.stade_adjoint_file : STADE.stade_hvp_file
    mode == :adjoint ? gen(path, base * "_b.jl"; keep_push_pop = false, fuse_ii_loops = true, primal_outputs = false) :
                       gen(path, base * "_b.jl"; keep_push_pop = false, fuse_ii_loops = true)
    STADE.stade_cuda_file(base * "_b.jl", base * "_c.jl"; fresh_gradient = true, gather_stencil = 6)
    host = 0
    dev = 0
    for e in Meta.parseall(read(base * "_c.jl", String)).args
        (e isa Expr && e.head == :function) || continue
        nm = string(e.args[1] isa Expr && e.args[1].head == :call ? e.args[1].args[1] : "")
        if startswith(nm, "cuda_kernel")
            occursin("__gf_", string(e)) && (dev += 1)
        else
            host += gf_host_loops(e, "__gf_")
        end
    end
    return host, dev
end

function gf_offload_checks(dir::String)
    bad = 0
    check(ok, msg) = (println(rpad(ok ? "ok" : "FAIL", 6), msg); flush(stdout); ok || (bad += 1))
    paths = String[joinpath(dir, k * ".jl") for k in GF_MUST]
    mg = joinpath(@__DIR__, "..", "benchmarks", "stade_vs_jax", "kernels", "solvers", "mg2d_poisson.jl")
    isfile(mg) && push!(paths, mg)
    mktempdir() do scratch
        for pth in paths, mode in (:adjoint, :hvp), fuse in (false, true)
            name = splitext(basename(pth))[1]
            host, dev = gf_offload_check(pth, mode, fuse, scratch)
            check(host == 0 && dev > 0, "$(rpad(name, 28)) [$(mode), fuse=$(Int(fuse))] framed gather loops on the host: $(host) (want 0), kernels with one: $(dev) (want > 0)")
        end
        for pth in paths, mode in (:adjoint, :hvp)
            name = splitext(basename(pth))[1]
            host, dev = gf_offload_file_check(pth, mode, scratch)
            check(host == 0 && dev > 0, "$(rpad(name, 28)) [$(mode), CUDA file of the kit] framed gather loops on the host: $(host) (want 0), kernels with one: $(dev) (want > 0)")
        end
    end
    return bad
end

# the kernels whose adjoint must have a framed gather loop
const GF_MUST = ["framed_jacobi2d", "framed_jacobi3d"]

function gf_corpus_checks(dir::String; names = nothing, fuses = (false, true), modes = (:adjoint, :hvp))
    bad = 0
    check(ok, msg) = (println(rpad(ok ? "ok" : "FAIL", 6), msg); flush(stdout); ok || (bad += 1))
    files = sort(filter(f -> endswith(f, ".jl") && !any(endswith(f, x) for x in ("_b.jl", "_d.jl", "_hv.jl")), readdir(dir)))
    names === nothing || (files = [f for f in files if splitext(f)[1] in names])
    rewritten = Dict{String,Int}()
    mktempdir() do scratch
        for f in files
            name = splitext(f)[1]
            for fuse in fuses, mode in modes
                ok, n = try
                    gf_kernel_check(joinpath(dir, f), fuse, mode, scratch)
                catch e
                    println("  !! ", name, " ", first(split(sprint(showerror, e), "\n"))[1:min(end, 160)])
                    (false, 0)
                end
                rewritten[name] = max(get(rewritten, name, 0), n)
                check(ok, "$(rpad(name, 28)) [$(mode), fuse=$(Int(fuse))] oracles pass, $(n) framed loop(s)")
            end
        end
    end
    for k in GF_MUST
        (names === nothing || k in names) || continue
        check(get(rewritten, k, 0) > 0, "$(k): the framed rewrite fires ($(get(rewritten, k, 0)) loops)")
    end
    return bad
end

# the level: `true` is 5 (no framed loop), 6 gives the framed loop
function gf_level_checks()
    bad = 0
    check(ok, msg) = (println(rpad(ok ? "ok" : "FAIL", 6), msg); flush(stdout); ok || (bad += 1))
    gk = STADE.cgen_ingest(Meta.parse(gf_loop2("idx = 1:n1 * n1", GF_J)))
    n5 = gf_count_framed(STADE.cgen_gather_stencil(gk, true).body)
    n6 = gf_count_framed(STADE.cgen_gather_stencil(gk, 6).body)
    n7 = gf_count_framed(STADE.cgen_gather_stencil(gk, 5).body)
    check(n5 == 0 && n7 == 0 && n6 == 1, "gather_stencil = true is level 5 (framed loops $(n5), want 0; level 5: $(n7), want 0; level 6: $(n6), want 1)")
    return bad
end

function validate_gather_framed(; phases = (:units, :corpus, :offload, :sabotage), slice = 1:typemax(Int), dir = joinpath(@__DIR__, "val-corpus"), names = nothing)
    bad = 0
    if :units in phases
        println("-- units")
        bad += gf_unit_checks()
        bad += gf_level_checks()
    end
    if :corpus in phases
        println("-- corpus")
        bad += gf_corpus_checks(dir; names)
    end
    if :offload in phases
        println("-- offload")
        bad += gf_offload_checks(dir)
    end
    if :sabotage in phases
        println("-- sabotage")
        text = read(joinpath(abspath(joinpath(@__DIR__, "..")), "src", "STADE.jl"), String)
        cases = [
            ("true means level 6", "lv = level === true ? 5 :", "lv = level === true ? 6 :"),
            ("the loop may start above 1", "    (amin == 1) || return nothing\n    odefs = ctx.odefs\n", "    odefs = ctx.odefs\n"),
            ("the box is not compared with the loop length", "    fac(amax) == sort(total) || return nothing\n    catom = ", "    catom = "),
            ("a scalar assigned twice differently is taken as stable", "cs = Any[canon(d) for d in defs[e]]\n                (all(!isnothing, cs) && all(==(cs[1]), cs)) && (r = cs[1])\n            end\n            delete!(busy, e)\n            return memo[e] = r\n        end\n        e isa Expr || return e\n        args = Any[canon(a)", "cs = Any[canon(d) for d in defs[e]]\n                (all(!isnothing, cs)) && (r = cs[1])\n            end\n            delete!(busy, e)\n            return memo[e] = r\n        end\n        e isa Expr || return e\n        args = Any[canon(a)"),
            ("a coordinate decoded without the minus one", "            a == V1 && return (1, x.args[3])\n", "            return (1, x.args[3])\n"),
            ("the row length is not proved", "        cgen_gather_ge(expand(Lr), expand(add(E, dmax[c] + bpos[c] + 1))) || return nothing\n", ""),
            ("the digit window does not start at 0", "    bpos = [-(1 + dmin[c]) for c in 1:nc]\n", "    bpos = [0 for c in 1:nc]\n"),
            ("a gathered array may be read", "            (isempty(r) && all(x -> x[2], w)) || return nothing\n", ""),
            ("the loop variable in a cell index", "        any(m -> var in m, keys(sn[2])) && return nothing\n", ""),
            ("the address of the folded cell forgets the shift of its key", "            key[3] != 0 && (shp[Symbol[]] = key[3])\n            key[2] != 0 && (shp[Symbol[Lr]] = key[2])\n            key[1] != 0 && (shp[Symbol[Lr, Lr]] = key[1])\n", ""),
            ("the address of the folded cell forgets the polynomial of the first target", "qexp = qplus(cgen_poly_add(cgen_poly_add(pp.raw[2], base_r, -1), shp, -1))", "qexp = qplus(cgen_poly_add(pp.raw[2], shp, -1))"),
            ("the cell index of the fold is not replaced by the address", "stmts = NamedTuple[merge(s, (lhs = cgen_subst_expr(s.lhs, sub), rhs = cgen_subst_expr(s.rhs, sub))) for s in stmts if !(s.lhs isa Symbol && haskey(sub, s.lhs))]", "stmts = stmts"),
            ("a shift that is not a whole stride", "            else\n                return nothing\n            end\n        end\n        return (dk, dj, di)\n", "            end\n        end\n        return (dk, dj, di)\n"),
            ("the strides of the first target are not compared", "    mnorm[1] == Dict{Vector{Symbol},Int}(Symbol[] => 1) || return nothing\n", ""),
            ("a target with other strides", "        same_cell(tpol[k]) || return nothing\n", ""),
            ("an owned array with other strides", "        same_cell(own_idx[arr]) || return nothing\n", ""),
            ("every scalar is taken as a cell index", "        (p !== nothing && same_cell(p)) && (special[nm] = p.raw[2]; spoly[nm] = p)\n", "        p !== nothing && (special[nm] = p.raw[2]; spoly[nm] = p)\n"),
            ("the lower bound of a digit is strict", "push!(conds, call(:>=, dsym[c], 1 + sh))", "push!(conds, call(:>, dsym[c], 1 + sh))"),
            ("the upper bound of a digit is strict", "E === nothing || push!(conds, call(:<=, dsym[c], add(E, sh)))", "E === nothing || push!(conds, call(:<, dsym[c], add(E, sh)))"),
            ("the last coordinate is not bounded by the loop length", "        cinfo[order[nc]][2] === nothing && push!(conds, call(:<=, wexpr, amax))\n", ""),
            ("an offset skips its first test", "        for cnd in reverse(conds)\n", "        for cnd in reverse(conds[2:end])\n"),
            ("the position in the loop has no minus one", "wterms = Any[add(dsym[c], -(bpos[c] + dpos(key, c) + 1)) for c in 1:nc]", "wterms = Any[add(dsym[c], -(bpos[c] + dpos(key, c))) for c in 1:nc]"),
            ("the shift of the digit has the wrong sign", "cand = Any[add(dsym[c], -(bpos[c] + dpos(key, c))) for c in 1:nc]", "cand = Any[add(dsym[c], -(bpos[c] - dpos(key, c))) for c in 1:nc]"),
            ("the bias of the digits is not added", "    upoly = cgen_poly_add(bias, base_r, -1)\n", "    upoly = cgen_poly_add(Dict{Vector{Symbol},Int}(), base_r, -1)\n"),
            ("the range starts at the largest shift", "lo = cgen_poly_expr(cgen_poly_add(tpol[rep[offsets[1]]].raw[2]", "lo = cgen_poly_expr(cgen_poly_add(tpol[rep[offsets[end]]].raw[2]"),
            ("the range ends at the smallest shift", "hi = call(:+, cgen_poly_expr(tpol[rep[offsets[end]]].raw[2]),", "hi = call(:+, cgen_poly_expr(tpol[rep[offsets[1]]].raw[2]),"),
            ("the extent of the last coordinate divides by an unguarded stride", "call(:div, call(:-, amax, 1), call(:max, Sl, 1))", "call(:div, call(:-, amax, 1), Sl)"),
            ("the cost gate is removed", "    worth || return nothing\n    # the range of memory", "    # the range of memory"),
            ("the fold ignores the switch", "        cgen_gather_framed_fold_enabled() || return nothing\n", ""),
            ("the fold does not compare the cells of the two loops", "        rc.geo == geo || return nothing\n", ""),
            ("the fold takes any cell index scalar", "            spoly[nm].raw == rc.praw && (pp = spoly[nm]; break)\n", "            (pp = spoly[nm]; break)\n"),
            ("the fold does not test the digit windows", "        all(c -> dmin[c] <= dpos(key, c) <= dmax[c], 1:nc) || return nothing\n", ""),
            ("the fold does not test the range of the threads", "        (offsets[1] <= key <= offsets[end]) || return nothing\n", ""),
            ("the fold lets other threads read what the residual writes", "            (arr in rc.written && !(length(idxs) == 1 && idxs[1] === q)) && return nothing\n", ""),
            ("the fold takes a scalar that is read later", "        isempty(stale) || return nothing\n        r = fold(R, rc)", "        r = fold(R, rc)"),
            ("the residual may touch cells that differ", "single = refs_ok && length(unique(praws)) == 1", "single = refs_ok && !isempty(praws)"),
            ("the carried fold has no flag", "        guard === nothing || (blk = NamedTuple[(kind = :if, cond = guard, then = blk, els = NamedTuple[])])\n", ""),
            ("the folded statements drop the cell index", "        s.lhs isa Expr && union!(live, intersect(cgen_read_vars(Expr(:tuple, s.lhs.args[2:end]...)), scalars))\n", ""),
            ("the folded statements run outside the box", "        return (fold_at, wrap_conds(blk, cell_conds(key, wexpr)))\n", "        return (fold_at, blk)\n"),
            ("the fold puts the cell at the shift of the first term", "        key = skey(pp.norm[2])\n", "        key = offsets[1]\n"),
            ("the atomics are free in the scatter work", "    worth = cgen_gather_worth(gather_work, body_work, length(terms))\n    worth || return nothing\n    # the range of memory", "    worth = cgen_gather_worth(gather_work, body_work, 0)\n    worth || return nothing\n    # the range of memory"),
        ]
        mktempdir() do tmp
            for (label, old, new) in cases[intersect(eachindex(cases), slice)]
                n = length(findall(old, text))
                if n != 1
                    println("FAIL  sabotage \"$label\": anchor found $n times"); bad += 1
                    continue
                end
                if get(ENV, "SAB_ANCHORS_ONLY", "") == "1"
                    println("ok    anchor \"$label\": found once")
                    continue
                end
                path = joinpath(tmp, "STADE_sab.jl")
                write(path, replace(text, old => new; count = 1))
                script = """
                    include($(repr(path)))
                    cd($(repr(@__DIR__)))
                    include($(repr(joinpath(@__DIR__, "validate_gather_framed.jl"))))
                    n = sab_phase_sum($(repr("validate_gather_framed.jl")), $(repr(label)), [gf_unit_checks, gf_level_checks])
                    println("RESULT ", n)
                """
                out = sab_read(script)
                m = match(r"RESULT (\d+)", out)
                caught = out == "ERR" || m === nothing || parse(Int, m.captures[1]) > 0
                println(rpad(caught ? "ok" : "FAIL", 6), "sabotage \"$label\": ", caught ? "a check fails" : "NOT CAUGHT")
                caught || (bad += 1)
            end
        end
    end
    println("\n", bad == 0 ? "all framed gather checks passed" : "*** $bad framed gather check(s) failed ***")
    return bad
end
abspath(PROGRAM_FILE) == abspath(joinpath(@__DIR__, "validate_gather_framed.jl")) && validate_gather_framed(; phases = (:units, :corpus, :offload, :sabotage))
