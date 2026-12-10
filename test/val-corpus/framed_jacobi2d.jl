# framed_jacobi2d(u, f, t, o, n, nsweep)
#
# Weighted Jacobi sweeps on a grid that keeps its cells in a flat array with a frame of one cell around the interior (the layout of a multigrid kernel).
# The interior is n x n cells, run as one flat loop; the cell (i, j) has the index p = o + j * (n + 2) + i + 1 with a run-time offset o.
# The frame cells hold the boundary values and are never written. The adjoint of the sweep scatters into the four neighbours of the cell (p plus or minus a column or a row).
#
# u: current iterate, cells of the framed grid at offset o (the frame holds the boundary values)
# f: right-hand side, same layout
# t: result of one sweep, same layout; copied back to u after each sweep
# o: offset of the grid in the arrays
# n: number of interior cells in a row (and in a column)
# nsweep: number of sweeps
function framed_jacobi2d(u, f, t, o, n, nsweep)
    ld = n + 2
    # weight of the right-hand side, from the grid size only (no active scalar)
    hh = 1.0 / (ld * ld)
    for s = 1:nsweep
        # one sweep of the interior cells
        for idx = 1:n * n
            i = mod(idx - 1, n) + 1
            j = div(idx - 1, n) + 1
            p = o + j * ld + i + 1
            t[p] = 0.2 * (hh * f[p] + u[p - 1] + u[p + 1] + u[p - ld] + u[p + ld] + u[p])
        end
        # the result becomes the iterate; the frame is untouched
        for idx = 1:n * n
            i = mod(idx - 1, n) + 1
            j = div(idx - 1, n) + 1
            p = o + j * ld + i + 1
            u[p] = t[p]
        end
    end
    return nothing
end
