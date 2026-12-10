# fp_gs_levels4
# The Gauss-Seidel solve of fp_gs_levels3 with one more loop: each pass runs nl levels, each level nc cycles, each cycle ns sweeps, each sweep in place and in order over the points. The guard stops the solve when the squared change summed over a pass is at most tol, at most maxit passes: a counted loop with a guard whose body nests four loops. The result is a weighted sum of u, in s[1].
# u: iterate, updated in place; f: right-hand side; wt: weights of the result; tol: tolerance; n: interior points; nl: levels per pass; nc: cycles per level; ns: sweeps per cycle; maxit: cap on the passes; s: length-1 result
function fp_gs_levels4(u, f, wt, tol, n, nl, nc, ns, maxit, s)
    rn = 1.0
    for kk = 1:maxit
        if rn > tol
            rn = 0.0
            for lv = 1:nl
                for cy = 1:nc
                    for sw = 1:ns
                        for i = 2:n + 1
                            un = (f[i] + u[i - 1] + u[i + 1]) / 2.5
                            rn = rn + (un - u[i]) * (un - u[i])
                            u[i] = un
                        end
                    end
                end
            end
        end
    end
    t = 0.0
    for i2 = 1:n + 2
        t = t + wt[i2] * u[i2]
    end
    s[1] = t
    return nothing
end
