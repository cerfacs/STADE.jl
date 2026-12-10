# fp_gs_levels3
# Gauss-Seidel sweeps for the tridiagonal system -u_{i-1} + 2.5 u_i - u_{i+1} = f_i (ends fixed at their given values), repeated in nested loops: each pass of the solve runs nl levels, each level ns sweeps, each sweep in place and in order over the points. The solve stops when the squared change of the last sweep of a pass is at most tol (the sum of the squares of all sweeps of the pass), at most maxit passes: a counted loop with a guard whose body nests three loops. The result is a weighted sum of u, in s[1].
# u: iterate, updated in place; f: right-hand side; wt: weights of the result; tol: tolerance; n: interior points; nl: levels per pass; ns: sweeps per level; maxit: cap on the passes; s: length-1 result
function fp_gs_levels3(u, f, wt, tol, n, nl, ns, maxit, s)
    rn = 1.0
    for kk = 1:maxit
        if rn > tol
            rn = 0.0
            # levels, then sweeps, then points: each loop carries the iterate to the next
            for lv = 1:nl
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
    t = 0.0
    for i2 = 1:n + 2
        t = t + wt[i2] * u[i2]
    end
    s[1] = t
    return nothing
end
