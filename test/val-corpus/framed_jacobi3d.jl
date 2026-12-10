# framed_jacobi3d(u, f, t, o, n, nsweep)
#
# Weighted Jacobi sweeps on a 3D grid that keeps its cells in a flat array with a frame of one cell around the interior (the layout of a multigrid kernel).
# The interior is n x n x n cells, run as one flat loop; the cell (i, j, k) has the index p = o + k * (n + 2)^2 + j * (n + 2) + i + 1 with a run-time offset o.
# The frame cells hold the boundary values and are never written. The adjoint of the sweep scatters into the six neighbours of the cell (p plus or minus a column, a row or a plane).
#
# u: current iterate, cells of the framed grid at offset o (the frame holds the boundary values)
# f: right-hand side, same layout
# t: result of one sweep, same layout; copied back to u after each sweep
# o: offset of the grid in the arrays
# n: number of interior cells along each side
# nsweep: number of sweeps
function framed_jacobi3d(u, f, t, o, n, nsweep)
    ld = n + 2
    ld2 = ld * ld
    # weight of the right-hand side, from the grid size only (no active scalar)
    hh = 1.0 / (ld2 * ld)
    for s = 1:nsweep
        # one sweep of the interior cells
        for idx = 1:n * n * n
            i = mod(idx - 1, n) + 1
            j = mod(div(idx - 1, n), n) + 1
            k = div(idx - 1, n * n) + 1
            p = o + k * ld2 + j * ld + i + 1
            t[p] = (hh * f[p] + u[p - 1] + u[p + 1] + u[p - ld] + u[p + ld] + u[p - ld2] + u[p + ld2] + u[p]) / 7.0
        end
        # the result becomes the iterate; the frame is untouched
        for idx = 1:n * n * n
            i = mod(idx - 1, n) + 1
            j = mod(div(idx - 1, n), n) + 1
            k = div(idx - 1, n * n) + 1
            p = o + k * ld2 + j * ld + i + 1
            u[p] = t[p]
        end
    end
    return nothing
end
