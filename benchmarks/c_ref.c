/*
 * Strict IEEE-754 single-threaded C reference for slv-cuda benchmark workload:
 *   1) 2D ADI Craig-Sneyd PDE (Heston European Call on non-uniform sinh x/v grids + Rannacher start-up)
 *   2) 3-Asset Correlated Heston Worst-of Autocallable Phoenix Note Monte Carlo (QE-Andersen + Reverse-Mode AAD)
 * Compiled with: clang -O3 -mcpu=native -Wall -Wextra -Werror -lm (NO -ffast-math).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double norm_cdf(double x) {
    return 0.5 * erfc(-x * 0.70710678118654752440);
}

static void thomas_solve(
    int n,
    const double *a,
    const double *b,
    const double *c,
    const double *rhs,
    double *x,
    double *cp,
    double *dp
) {
    cp[0] = c[0] / b[0];
    dp[0] = rhs[0] / b[0];
    for (int i = 1; i < n; ++i) {
        double inv = 1.0 / (b[i] - a[i] * cp[i - 1]);
        cp[i] = (i + 1 < n) ? c[i] * inv : 0.0;
        dp[i] = (rhs[i] - a[i] * dp[i - 1]) * inv;
    }
    x[n - 1] = dp[n - 1];
    for (int i = n - 2; i >= 0; --i) {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
}

typedef struct {
    double d1_m, d1_0, d1_p;
    double d2_m, d2_0, d2_p;
} Stencil1D;

static void build_stencils(int n, const double *g, Stencil1D *st) {
    for (int i = 0; i < n; ++i) {
        if (i == 0) {
            double h1 = g[1] - g[0];
            st[i] = (Stencil1D){0.0, -1.0 / h1, 1.0 / h1, 0.0, 0.0, 0.0};
        } else if (i == n - 1) {
            double h0 = g[n - 1] - g[n - 2];
            st[i] = (Stencil1D){-1.0 / h0, 1.0 / h0, 0.0, 0.0, 0.0, 0.0};
        } else {
            double hm = g[i] - g[i - 1];
            double hp = g[i + 1] - g[i];
            double sum = hm + hp;
            st[i] = (Stencil1D){
                -hp / (hm * sum),
                (hp - hm) / (hm * hp),
                hm / (hp * sum),
                2.0 / (hm * sum),
                -2.0 / (hm * hp),
                2.0 / (hp * sum)
            };
        }
    }
}

static void eval_cubic_spline(int n, const double *xs, const double *ys, double x, double *val, double *d1, double *d2) {
    double *h = (double *)malloc((size_t)(n - 1) * sizeof(double));
    double *ta = (double *)calloc((size_t)n, sizeof(double));
    double *tb = (double *)malloc((size_t)n * sizeof(double));
    double *tc = (double *)calloc((size_t)n, sizeof(double));
    double *rhs = (double *)calloc((size_t)n, sizeof(double));
    double *c = (double *)calloc((size_t)n, sizeof(double));
    double *cp = (double *)calloc((size_t)n, sizeof(double));
    double *dp = (double *)calloc((size_t)n, sizeof(double));
    for (int i = 0; i < n; ++i) tb[i] = 1.0;
    for (int i = 0; i < n - 1; ++i) h[i] = xs[i + 1] - xs[i];
    for (int i = 1; i < n - 1; ++i) {
        ta[i] = h[i - 1];
        tb[i] = 2.0 * (h[i - 1] + h[i]);
        tc[i] = h[i];
        rhs[i] = 3.0 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1]);
    }
    thomas_solve(n, ta, tb, tc, rhs, c, cp, dp);
    int idx = n - 2;
    for (int i = 0; i < n - 1; ++i) {
        if (x <= xs[i + 1]) {
            idx = i;
            break;
        }
    }
    if (x < xs[0]) idx = 0;
    double hi = h[idx];
    double b_i = (ys[idx + 1] - ys[idx]) / hi - hi * (2.0 * c[idx] + c[idx + 1]) / 3.0;
    double d_i = (c[idx + 1] - c[idx]) / (3.0 * hi);
    double dx = x - xs[idx];
    *val = ys[idx] + dx * (b_i + dx * (c[idx] + dx * d_i));
    *d1 = b_i + dx * (2.0 * c[idx] + 3.0 * d_i * dx);
    *d2 = 2.0 * c[idx] + 6.0 * d_i * dx;
    free(h); free(ta); free(tb); free(tc); free(rhs); free(c); free(cp); free(dp);
}

static void run_pde_craig_sneyd(
    double spot, double strike, double r, double q,
    double v0, double kappa, double theta, double xi, double rho,
    double expiry, int nx, int nv, int nt, int rannacher,
    double *out_price, double *out_delta
) {
    double x0 = log(spot);
    double xk = log(strike);
    double std_scale = fmax(sqrt(fmax(v0, theta) * expiry), 0.20);
    double half = 5.0 * std_scale;
    if (half < 1.6) half = 1.6;
    if (half > 3.2) half = 3.2;
    double x_min = fmin(x0, xk) - half;
    double x_max = fmax(x0, xk) + half;

    double *x_grid = (double *)malloc((size_t)nx * sizeof(double));
    double *s_grid = (double *)malloc((size_t)nx * sizeof(double));
    double *v_grid = (double *)malloc((size_t)nv * sizeof(double));
    Stencil1D *xs = (Stencil1D *)malloc((size_t)nx * sizeof(Stencil1D));
    Stencil1D *vs = (Stencil1D *)malloc((size_t)nv * sizeof(Stencil1D));

    double scale_x = 0.18 * (x_max - x_min);
    double focus = xk;
    double c1 = asinh((x_min - focus) / scale_x);
    double c2 = asinh((x_max - focus) / scale_x);
    for (int i = 0; i < nx; ++i) {
        double u = (double)i / (double)(nx - 1);
        x_grid[i] = focus + scale_x * sinh(c1 + u * (c2 - c1));
    }
    x_grid[0] = x_min;
    x_grid[nx - 1] = x_max;
    for (int i = 0; i < nx; ++i) s_grid[i] = exp(x_grid[i]);

    double v_max = fmax(fmax(v0, theta) + 6.0 * xi * sqrt(expiry), 1.5);
    double dv_scale = fmin(fmax(v0 * 0.4, 0.01), 0.15);
    double c_max = asinh(v_max / dv_scale);
    for (int j = 0; j < nv; ++j) {
        double eta = (double)j / (double)(nv - 1);
        v_grid[j] = dv_scale * sinh(eta * c_max);
    }
    v_grid[0] = 0.0;
    v_grid[nv - 1] = v_max;

    build_stencils(nx, x_grid, xs);
    build_stencils(nv, v_grid, vs);

    int n_tot = nx * nv;
    double *u = (double *)malloc((size_t)n_tot * sizeof(double));
    double *u_next = (double *)malloc((size_t)n_tot * sizeof(double));
    double *a0_u = (double *)calloc((size_t)n_tot, sizeof(double));
    double *a1_u = (double *)calloc((size_t)n_tot, sizeof(double));
    double *a2_u = (double *)calloc((size_t)n_tot, sizeof(double));
    double *a0_y2 = (double *)calloc((size_t)n_tot, sizeof(double));
    double *y0 = (double *)malloc((size_t)n_tot * sizeof(double));
    double *y1 = (double *)malloc((size_t)n_tot * sizeof(double));
    double *y2 = (double *)malloc((size_t)n_tot * sizeof(double));
    double *rhs_x = (double *)malloc((size_t)n_tot * sizeof(double));

    int max_dim = nx > nv ? nx : nv;
    double *ta = (double *)malloc((size_t)max_dim * sizeof(double));
    double *tb = (double *)malloc((size_t)max_dim * sizeof(double));
    double *tc = (double *)malloc((size_t)max_dim * sizeof(double));
    double *tr = (double *)malloc((size_t)max_dim * sizeof(double));
    double *tsol = (double *)malloc((size_t)max_dim * sizeof(double));
    double *tcp = (double *)malloc((size_t)max_dim * sizeof(double));
    double *tdp = (double *)malloc((size_t)max_dim * sizeof(double));

    for (int i = 0; i < nx; ++i) {
        double val = fmax(s_grid[i] - strike, 0.0);
        if (i > 0 && i < nx - 1) {
            double xa = 0.5 * (x_grid[i - 1] + x_grid[i]);
            double xb = 0.5 * (x_grid[i] + x_grid[i + 1]);
            if (xa < xk && xk < xb) {
                double lo = fmax(xk, xa);
                val = ((exp(xb) - exp(lo)) - strike * (xb - lo)) / (xb - xa);
            }
        }
        for (int j = 0; j < nv; ++j) u[i * nv + j] = val;
    }

    double base_dt = expiry / (double)nt;
    int total_steps = nt + rannacher;
    double rho_xi = rho * xi;
    double xi2 = xi * xi;

    for (int s_idx = 0; s_idx < total_steps; ++s_idx) {
        int is_ran = s_idx < 2 * rannacher;
        double dt = is_ran ? 0.5 * base_dt : base_dt;

        /* eval A0 */
        memset(a0_u, 0, (size_t)n_tot * sizeof(double));
        for (int i = 1; i < nx - 1; ++i) {
            Stencil1D sx = xs[i];
            for (int j = 1; j < nv - 1; ++j) {
                Stencil1D sv = vs[j];
                double dm = sv.d1_m * u[(i - 1) * nv + j - 1] + sv.d1_0 * u[(i - 1) * nv + j] + sv.d1_p * u[(i - 1) * nv + j + 1];
                double d0 = sv.d1_m * u[i * nv + j - 1] + sv.d1_0 * u[i * nv + j] + sv.d1_p * u[i * nv + j + 1];
                double dp = sv.d1_m * u[(i + 1) * nv + j - 1] + sv.d1_0 * u[(i + 1) * nv + j] + sv.d1_p * u[(i + 1) * nv + j + 1];
                a0_u[i * nv + j] = rho_xi * v_grid[j] * (sx.d1_m * dm + sx.d1_0 * d0 + sx.d1_p * dp);
            }
        }

        if (is_ran) {
            for (int idx = 0; idx < n_tot; ++idx) y0[idx] = u[idx] + dt * a0_u[idx];
            /* solve x implicit */
            for (int j = 0; j < nv; ++j) {
                double vj = v_grid[j];
                for (int i = 0; i < nx; ++i) {
                    Stencil1D sx = xs[i];
                    if (i == 0) {
                        ta[0] = 0.0; tb[0] = 1.0 - dt * ((r - q) * sx.d1_0 - 0.5 * r); tc[0] = -dt * ((r - q) * sx.d1_p); tr[0] = y0[j];
                    } else if (i == nx - 1) {
                        ta[i] = -dt * ((r - q) * sx.d1_m); tb[i] = 1.0 - dt * ((r - q) * sx.d1_0 - 0.5 * r); tc[i] = 0.0; tr[i] = y0[i * nv + j];
                    } else {
                        double a = 0.5 * vj; double b = r - q - a;
                        ta[i] = -dt * (a * sx.d2_m + b * sx.d1_m);
                        tb[i] = 1.0 - dt * (a * sx.d2_0 + b * sx.d1_0 - 0.5 * r);
                        tc[i] = -dt * (a * sx.d2_p + b * sx.d1_p);
                        tr[i] = y0[i * nv + j];
                    }
                }
                thomas_solve(nx, ta, tb, tc, tr, tsol, tcp, tdp);
                for (int i = 0; i < nx; ++i) y1[i * nv + j] = tsol[i];
            }
            /* solve v implicit */
            for (int i = 0; i < nx; ++i) {
                for (int j = 0; j < nv; ++j) {
                    Stencil1D sv = vs[j];
                    double vj = v_grid[j];
                    if (j == 0) {
                        ta[0] = 0.0; tb[0] = 1.0 - dt * (kappa * theta * sv.d1_0 - 0.5 * r); tc[0] = -dt * (kappa * theta * sv.d1_p); tr[0] = y1[i * nv];
                    } else if (j == nv - 1) {
                        ta[j] = 0.0; tb[j] = 1.0 + dt * 0.5 * r; tc[j] = 0.0; tr[j] = y1[i * nv + j];
                    } else {
                        double a = 0.5 * xi2 * vj; double b = kappa * (theta - vj);
                        ta[j] = -dt * (a * sv.d2_m + b * sv.d1_m);
                        tb[j] = 1.0 - dt * (a * sv.d2_0 + b * sv.d1_0 - 0.5 * r);
                        tc[j] = -dt * (a * sv.d2_p + b * sv.d1_p);
                        tr[j] = y1[i * nv + j];
                    }
                }
                thomas_solve(nv, ta, tb, tc, tr, tsol, tcp, tdp);
                for (int j = 0; j < nv; ++j) u_next[i * nv + j] = tsol[j];
            }
        } else {
            double theta_adi = 0.5;
            double adt = theta_adi * dt;
            /* eval A1 and A2 */
            for (int i = 0; i < nx; ++i) {
                Stencil1D sx = xs[i];
                for (int j = 0; j < nv; ++j) {
                    double vj = v_grid[j];
                    if (i == 0) {
                        a1_u[j] = (r - q) * (sx.d1_0 * u[j] + sx.d1_p * u[nv + j]) - 0.5 * r * u[j];
                    } else if (i == nx - 1) {
                        a1_u[i * nv + j] = (r - q) * (sx.d1_m * u[(nx - 2) * nv + j] + sx.d1_0 * u[(nx - 1) * nv + j]) - 0.5 * r * u[i * nv + j];
                    } else {
                        double a = 0.5 * vj; double b = r - q - a;
                        double d1 = sx.d1_m * u[(i - 1) * nv + j] + sx.d1_0 * u[i * nv + j] + sx.d1_p * u[(i + 1) * nv + j];
                        double d2 = sx.d2_m * u[(i - 1) * nv + j] + sx.d2_0 * u[i * nv + j] + sx.d2_p * u[(i + 1) * nv + j];
                        a1_u[i * nv + j] = a * d2 + b * d1 - 0.5 * r * u[i * nv + j];
                    }
                    Stencil1D sv = vs[j];
                    if (j == 0) {
                        a2_u[i * nv] = kappa * theta * (sv.d1_0 * u[i * nv] + sv.d1_p * u[i * nv + 1]) - 0.5 * r * u[i * nv];
                    } else if (j == nv - 1) {
                        a2_u[i * nv + j] = -0.5 * r * u[i * nv + j];
                    } else {
                        double a = 0.5 * xi2 * vj; double b = kappa * (theta - vj);
                        double d1 = sv.d1_m * u[i * nv + j - 1] + sv.d1_0 * u[i * nv + j] + sv.d1_p * u[i * nv + j + 1];
                        double d2 = sv.d2_m * u[i * nv + j - 1] + sv.d2_0 * u[i * nv + j] + sv.d2_p * u[i * nv + j + 1];
                        a2_u[i * nv + j] = a * d2 + b * d1 - 0.5 * r * u[i * nv + j];
                    }
                }
            }
            for (int idx = 0; idx < n_tot; ++idx) {
                y0[idx] = u[idx] + dt * (a0_u[idx] + a1_u[idx] + a2_u[idx]);
                rhs_x[idx] = y0[idx] - adt * a1_u[idx];
            }
            for (int j = 0; j < nv; ++j) {
                double vj = v_grid[j];
                for (int i = 0; i < nx; ++i) {
                    Stencil1D sx = xs[i];
                    if (i == 0) {
                        ta[0] = 0.0; tb[0] = 1.0 - adt * ((r - q) * sx.d1_0 - 0.5 * r); tc[0] = -adt * ((r - q) * sx.d1_p); tr[0] = rhs_x[j];
                    } else if (i == nx - 1) {
                        ta[i] = -adt * ((r - q) * sx.d1_m); tb[i] = 1.0 - adt * ((r - q) * sx.d1_0 - 0.5 * r); tc[i] = 0.0; tr[i] = rhs_x[i * nv + j];
                    } else {
                        double a = 0.5 * vj; double b = r - q - a;
                        ta[i] = -adt * (a * sx.d2_m + b * sx.d1_m);
                        tb[i] = 1.0 - adt * (a * sx.d2_0 + b * sx.d1_0 - 0.5 * r);
                        tc[i] = -adt * (a * sx.d2_p + b * sx.d1_p);
                        tr[i] = rhs_x[i * nv + j];
                    }
                }
                thomas_solve(nx, ta, tb, tc, tr, tsol, tcp, tdp);
                for (int i = 0; i < nx; ++i) y1[i * nv + j] = tsol[i];
            }
            for (int idx = 0; idx < n_tot; ++idx) rhs_x[idx] = y1[idx] - adt * a2_u[idx];
            for (int i = 0; i < nx; ++i) {
                for (int j = 0; j < nv; ++j) {
                    Stencil1D sv = vs[j];
                    double vj = v_grid[j];
                    if (j == 0) {
                        ta[0] = 0.0; tb[0] = 1.0 - adt * (kappa * theta * sv.d1_0 - 0.5 * r); tc[0] = -adt * (kappa * theta * sv.d1_p); tr[0] = rhs_x[i * nv];
                    } else if (j == nv - 1) {
                        ta[j] = 0.0; tb[j] = 1.0 + adt * 0.5 * r; tc[j] = 0.0; tr[j] = rhs_x[i * nv + j];
                    } else {
                        double a = 0.5 * xi2 * vj; double b = kappa * (theta - vj);
                        ta[j] = -adt * (a * sv.d2_m + b * sv.d1_m);
                        tb[j] = 1.0 - adt * (a * sv.d2_0 + b * sv.d1_0 - 0.5 * r);
                        tc[j] = -adt * (a * sv.d2_p + b * sv.d1_p);
                        tr[j] = rhs_x[i * nv + j];
                    }
                }
                thomas_solve(nv, ta, tb, tc, tr, tsol, tcp, tdp);
                for (int j = 0; j < nv; ++j) y2[i * nv + j] = tsol[j];
            }
            memset(a0_y2, 0, (size_t)n_tot * sizeof(double));
            for (int i = 1; i < nx - 1; ++i) {
                Stencil1D sx = xs[i];
                for (int j = 1; j < nv - 1; ++j) {
                    Stencil1D sv = vs[j];
                    double dm = sv.d1_m * y2[(i - 1) * nv + j - 1] + sv.d1_0 * y2[(i - 1) * nv + j] + sv.d1_p * y2[(i - 1) * nv + j + 1];
                    double d0 = sv.d1_m * y2[i * nv + j - 1] + sv.d1_0 * y2[i * nv + j] + sv.d1_p * y2[i * nv + j + 1];
                    double dp = sv.d1_m * y2[(i + 1) * nv + j - 1] + sv.d1_0 * y2[(i + 1) * nv + j] + sv.d1_p * y2[(i + 1) * nv + j + 1];
                    a0_y2[i * nv + j] = rho_xi * v_grid[j] * (sx.d1_m * dm + sx.d1_0 * d0 + sx.d1_p * dp);
                }
            }
            for (int idx = 0; idx < n_tot; ++idx) {
                y0[idx] += 0.5 * dt * (a0_y2[idx] - a0_u[idx]);
                rhs_x[idx] = y0[idx] - adt * a1_u[idx];
            }
            for (int j = 0; j < nv; ++j) {
                double vj = v_grid[j];
                for (int i = 0; i < nx; ++i) {
                    Stencil1D sx = xs[i];
                    if (i == 0) {
                        ta[0] = 0.0; tb[0] = 1.0 - adt * ((r - q) * sx.d1_0 - 0.5 * r); tc[0] = -adt * ((r - q) * sx.d1_p); tr[0] = rhs_x[j];
                    } else if (i == nx - 1) {
                        ta[i] = -adt * ((r - q) * sx.d1_m); tb[i] = 1.0 - adt * ((r - q) * sx.d1_0 - 0.5 * r); tc[i] = 0.0; tr[i] = rhs_x[i * nv + j];
                    } else {
                        double a = 0.5 * vj; double b = r - q - a;
                        ta[i] = -adt * (a * sx.d2_m + b * sx.d1_m);
                        tb[i] = 1.0 - adt * (a * sx.d2_0 + b * sx.d1_0 - 0.5 * r);
                        tc[i] = -adt * (a * sx.d2_p + b * sx.d1_p);
                        tr[i] = rhs_x[i * nv + j];
                    }
                }
                thomas_solve(nx, ta, tb, tc, tr, tsol, tcp, tdp);
                for (int i = 0; i < nx; ++i) y1[i * nv + j] = tsol[i];
            }
            for (int idx = 0; idx < n_tot; ++idx) rhs_x[idx] = y1[idx] - adt * a2_u[idx];
            for (int i = 0; i < nx; ++i) {
                for (int j = 0; j < nv; ++j) {
                    Stencil1D sv = vs[j];
                    double vj = v_grid[j];
                    if (j == 0) {
                        ta[0] = 0.0; tb[0] = 1.0 - adt * (kappa * theta * sv.d1_0 - 0.5 * r); tc[0] = -adt * (kappa * theta * sv.d1_p); tr[0] = rhs_x[i * nv];
                    } else if (j == nv - 1) {
                        ta[j] = 0.0; tb[j] = 1.0 + adt * 0.5 * r; tc[j] = 0.0; tr[j] = rhs_x[i * nv + j];
                    } else {
                        double a = 0.5 * xi2 * vj; double b = kappa * (theta - vj);
                        ta[j] = -adt * (a * sv.d2_m + b * sv.d1_m);
                        tb[j] = 1.0 - adt * (a * sv.d2_0 + b * sv.d1_0 - 0.5 * r);
                        tc[j] = -adt * (a * sv.d2_p + b * sv.d1_p);
                        tr[j] = rhs_x[i * nv + j];
                    }
                }
                thomas_solve(nv, ta, tb, tc, tr, tsol, tcp, tdp);
                for (int j = 0; j < nv; ++j) u_next[i * nv + j] = tsol[j];
            }
        }
        double *tmp = u; u = u_next; u_next = tmp;
    }

    double *p_vs = (double *)malloc((size_t)nv * sizeof(double));
    double *dx_vs = (double *)malloc((size_t)nv * sizeof(double));
    double *slice_j = (double *)malloc((size_t)nx * sizeof(double));
    for (int j = 0; j < nv; ++j) {
        double d2_dummy = 0.0;
        for (int i = 0; i < nx; ++i) slice_j[i] = u[i * nv + j];
        eval_cubic_spline(nx, x_grid, slice_j, x0, &p_vs[j], &dx_vs[j], &d2_dummy);
    }
    double p_val = 0.0, d_v0_dummy = 0.0, d2_v_dummy = 0.0, du_dx = 0.0, du_dx_d1 = 0.0, du_dx_d2 = 0.0;
    eval_cubic_spline(nv, v_grid, p_vs, v0, &p_val, &d_v0_dummy, &d2_v_dummy);
    eval_cubic_spline(nv, v_grid, dx_vs, v0, &du_dx, &du_dx_d1, &du_dx_d2);
    *out_price = fmax(p_val, 0.0);
    *out_delta = du_dx / spot;

    free(p_vs); free(dx_vs); free(slice_j);
    free(x_grid); free(s_grid); free(v_grid); free(xs); free(vs);
    free(u); free(u_next); free(a0_u); free(a1_u); free(a2_u); free(a0_y2);
    free(y0); free(y1); free(y2); free(rhs_x);
    free(ta); free(tb); free(tc); free(tr); free(tsol); free(tcp); free(tdp);
}

typedef struct {
    uint64_t s[4];
} Xoshiro256;

static inline uint64_t splitmix64(uint64_t *seed) {
    *seed += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *seed;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void xoshiro_init(Xoshiro256 *rng, uint64_t seed) {
    rng->s[0] = splitmix64(&seed);
    rng->s[1] = splitmix64(&seed);
    rng->s[2] = splitmix64(&seed);
    rng->s[3] = splitmix64(&seed);
}

static inline uint64_t rotl(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t xoshiro_next(Xoshiro256 *rng) {
    uint64_t result = rotl(rng->s[0] + rng->s[3], 23) + rng->s[0];
    uint64_t t = rng->s[1] << 17;
    rng->s[2] ^= rng->s[0];
    rng->s[3] ^= rng->s[1];
    rng->s[1] ^= rng->s[2];
    rng->s[0] ^= rng->s[3];
    rng->s[2] ^= t;
    rng->s[3] = rotl(rng->s[3], 45);
    return result;
}

static inline double next_u_open(Xoshiro256 *rng) {
    double u = (double)(xoshiro_next(rng) >> 11) * (1.0 / (double)(1ULL << 53));
    if (u < 1e-12) u = 1e-12;
    if (u > 1.0 - 1e-12) u = 1.0 - 1e-12;
    return u;
}

static inline void next_normal_pair(Xoshiro256 *rng, double *z1, double *z2) {
    double u1 = next_u_open(rng);
    double u2 = next_u_open(rng);
    double r = sqrt(-2.0 * log(u1));
    double th = 2.0 * M_PI * u2;
    *z1 = r * cos(th);
    *z2 = r * sin(th);
}

static inline void qe_step(
    double v_old, double kappa, double theta, double xi, double rho,
    double r, double q, double dt, double z_v, double z_perp,
    double *v_next_out, double *drift_c, double *lin_t, double *quad_t
) {
    double v_pos = v_old > 0.0 ? v_old : 0.0;
    double ek = exp(-kappa * dt);
    double xi2 = xi * xi;
    double m_mean = theta + (v_pos - theta) * ek;
    double s2 = v_pos * xi2 * ek * (1.0 - ek) / kappa + theta * xi2 * (1.0 - ek) * (1.0 - ek) / (2.0 * kappa);
    double denom_m2 = m_mean * m_mean;
    if (denom_m2 < 1e-16) denom_m2 = 1e-16;
    double psi = s2 / denom_m2;

    double v_next = 0.0, a_val = 0.0, b2 = 0.0, p_zero = 0.0, beta = 0.0;
    if (psi <= 1.5) {
        double inv_psi = 2.0 / psi;
        b2 = inv_psi - 1.0 + sqrt(inv_psi * (inv_psi - 1.0));
        if (b2 < 0.0) b2 = 0.0;
        a_val = m_mean / (1.0 + b2);
        double tmp = sqrt(b2) + z_v;
        v_next = a_val * tmp * tmp;
    } else {
        p_zero = (psi - 1.0) / (psi + 1.0);
        beta = (1.0 - p_zero) / (m_mean > 1e-12 ? m_mean : 1e-12);
        double u = norm_cdf(z_v);
        if (u <= p_zero) {
            v_next = 0.0;
        } else {
            double rem = 1.0 - u;
            if (rem < 1e-12) rem = 1e-12;
            v_next = log((1.0 - p_zero) / rem) / beta;
        }
    }

    double c_rho = rho / xi;
    double l2_dt = 0.25 * dt;
    double k1_lin = c_rho * (0.5 * kappa * dt - 1.0);
    double k2_lin = c_rho * (0.5 * kappa * dt + 1.0);
    double k1 = k1_lin - l2_dt;
    double k2 = k2_lin - l2_dt;
    double k3 = 0.5 * dt * (1.0 - rho * rho);
    double k4 = k3;

    double big_a = k2 + 0.5 * k4;
    double k0_star;
    if (psi <= 1.5 && 2.0 * big_a * a_val < 0.98) {
        double d = 1.0 - 2.0 * big_a * a_val;
        k0_star = -(k1 + 0.5 * k3) * v_pos - ((big_a * a_val * b2) / d - 0.5 * log(d));
    } else if (psi > 1.5 && big_a < beta * 0.98) {
        double ea = p_zero + (1.0 - p_zero) * beta / (beta - big_a);
        if (ea < 1e-12) ea = 1e-12;
        k0_star = -(k1 + 0.5 * k3) * v_pos - log(ea);
    } else {
        k0_star = -c_rho * kappa * theta * dt;
    }

    double rad = k3 * v_pos + k4 * v_next;
    if (rad < 0.0) rad = 0.0;
    *v_next_out = v_next;
    *drift_c = (r - q) * dt + k0_star;
    *lin_t = k1_lin * v_pos + k2_lin * v_next + sqrt(rad) * z_perp;
    *quad_t = -l2_dt * (v_pos + v_next);
}

typedef struct {
    int lhs, rhs;
    double dl, dr;
} TapeNode;

typedef struct {
    double val;
    int id;
} AadVar;

#define TAPE_CAP 4096
static TapeNode g_nodes[TAPE_CAP];
static double g_adj[TAPE_CAP];
static int g_len = 0;

static inline int t_leaf(void) {
    int id = g_len++;
    g_nodes[id] = (TapeNode){id, id, 0.0, 0.0};
    return id;
}
static inline AadVar t_add(AadVar a, AadVar b) {
    int id = g_len++;
    g_nodes[id] = (TapeNode){a.id, b.id, 1.0, 1.0};
    return (AadVar){a.val + b.val, id};
}
static inline AadVar t_mul(AadVar a, AadVar b) {
    int id = g_len++;
    g_nodes[id] = (TapeNode){a.id, b.id, b.val, a.val};
    return (AadVar){a.val * b.val, id};
}
static inline AadVar t_scale(AadVar a, double c) {
    int id = g_len++;
    g_nodes[id] = (TapeNode){a.id, a.id, c, 0.0};
    return (AadVar){a.val * c, id};
}
static inline AadVar t_add_c(AadVar a, double c) {
    int id = g_len++;
    g_nodes[id] = (TapeNode){a.id, a.id, 1.0, 0.0};
    return (AadVar){a.val + c, id};
}
static inline AadVar t_exp(AadVar a) {
    double e = exp(a.val);
    int id = g_len++;
    g_nodes[id] = (TapeNode){a.id, a.id, e, 0.0};
    return (AadVar){e, id};
}
static inline AadVar t_max0(AadVar a) {
    if (a.val > 0.0) {
        int id = g_len++;
        g_nodes[id] = (TapeNode){a.id, a.id, 1.0, 0.0};
        return (AadVar){a.val, id};
    }
    return (AadVar){0.0, t_leaf()};
}
static inline AadVar t_min2(AadVar a, AadVar b) {
    if (a.val <= b.val) {
        int id = g_len++;
        g_nodes[id] = (TapeNode){a.id, a.id, 1.0, 0.0};
        return (AadVar){a.val, id};
    }
    int id = g_len++;
    g_nodes[id] = (TapeNode){b.id, b.id, 1.0, 0.0};
    return (AadVar){b.val, id};
}
static inline AadVar t_smooth_gt(AadVar x, double eps) {
    double z = x.val / eps;
    if (z < -40.0) z = -40.0;
    if (z > 40.0) z = 40.0;
    double sig = 1.0 / (1.0 + exp(-z));
    double ds = sig * (1.0 - sig) / eps;
    int id = g_len++;
    g_nodes[id] = (TapeNode){x.id, x.id, ds, 0.0};
    return (AadVar){sig, id};
}

static void eval_phoenix_pass(
    int n_paths, int n_steps, uint64_t seed,
    const double spots_ov[3], const double ref_spots[3],
    const double q_arr[3], const double v0_arr[3], const double kappa_arr[3],
    const double theta_arr[3], const double xi_arr[3], const double rho_arr[3],
    const double chol[3][3], double r,
    double *out_price, double *out_se, double out_deltas[3], double *out_vega0
) {
    int half = (n_paths + 1) / 2;
    double dt = 2.0 / (double)n_steps;
    int obs_flags[64] = {0};
    double obs_t[4] = {0.5, 1.0, 1.5, 2.0};
    for (int k = 0; k < 4; ++k) {
        int best = n_steps;
        double bdist = 1e9;
        for (int s = 1; s <= n_steps; ++s) {
            double d = fabs((double)s * dt - obs_t[k]);
            if (d < bdist) { bdist = d; best = s; }
        }
        obs_flags[best] = 1;
    }

    double *nbuf = (double *)malloc((size_t)(n_steps * 6) * sizeof(double));
    double sum_pv = 0.0, sum_pv2 = 0.0;
    double sum_d[3] = {0.0, 0.0, 0.0};
    double sum_v0 = 0.0;

    for (int p = 0; p < half; ++p) {
        Xoshiro256 rng;
        xoshiro_init(&rng, seed ^ ((uint64_t)p * 0x9e3779b97f4a7c15ULL));
        for (int idx = 0; idx < n_steps * 6; idx += 2) {
            next_normal_pair(&rng, &nbuf[idx], &nbuf[idx + 1]);
        }

        double pair_pv = 0.0;
        for (int si = 0; si < 2; ++si) {
            double sign = si == 0 ? 1.0 : -1.0;
            g_len = 0;
            AadVar s_var[3], sig0_var[3];
            int s0_id[3], sig0_id[3];
            double v_cur[3];
            for (int a = 0; a < 3; ++a) {
                s0_id[a] = t_leaf();
                sig0_id[a] = t_leaf();
                s_var[a] = (AadVar){spots_ov[a], s0_id[a]};
                sig0_var[a] = (AadVar){sqrt(v0_arr[a]), sig0_id[a]};
                v_cur[a] = v0_arr[a];
            }
            AadVar knocked_in = {0.0, t_leaf()};
            AadVar phoenix_pv = {0.0, t_leaf()};
            AadVar phoenix_alive = {1.0, t_leaf()};
            double unpaid_cpn = 0.0;

            int off = 0;
            for (int step = 1; step <= n_steps; ++step) {
                double t_curr = (double)step * dt;
                double zv[3], zi[3], zc[3];
                for (int a = 0; a < 3; ++a) {
                    zv[a] = sign * nbuf[off + 2 * a];
                    zi[a] = sign * nbuf[off + 2 * a + 1];
                }
                off += 6;
                for (int a = 0; a < 3; ++a) {
                    double acc = 0.0;
                    for (int b = 0; b <= a; ++b) acc += chol[a][b] * zi[b];
                    zc[a] = acc;
                }
                for (int a = 0; a < 3; ++a) {
                    double vn = 0.0, dc = 0.0, lt = 0.0, qt = 0.0;
                    qe_step(v_cur[a], kappa_arr[a], theta_arr[a], xi_arr[a], rho_arr[a],
                            r, q_arr[a], dt, zv[a], zc[a], &vn, &dc, &lt, &qt);
                    AadVar sc = t_scale(sig0_var[a], 1.0 / sqrt(v0_arr[a]));
                    AadVar sc2 = t_mul(sc, sc);
                    AadVar lv = t_scale(sc, lt);
                    AadVar qv = t_scale(sc2, qt);
                    AadVar ex = t_exp(t_add_c(t_add(lv, qv), dc));
                    s_var[a] = t_mul(s_var[a], ex);
                    v_cur[a] = vn;
                }

                if (obs_flags[step]) {
                    double df_t = exp(-r * t_curr);
                    AadVar worst = t_scale(s_var[0], 1.0 / ref_spots[0]);
                    for (int a = 1; a < 3; ++a) {
                        AadVar pa = t_scale(s_var[a], 1.0 / ref_spots[a]);
                        worst = t_min2(worst, pa);
                    }
                    double eps = 0.005;
                    AadVar ki_ind = t_smooth_gt(t_add_c(t_scale(worst, -1.0), 0.65), eps);
                    AadVar om_ki = t_add_c(t_scale(ki_ind, -1.0), 1.0);
                    AadVar om_pk = t_add_c(t_scale(knocked_in, -1.0), 1.0);
                    knocked_in = t_add_c(t_scale(t_mul(om_pk, om_ki), -1.0), 1.0);

                    AadVar cpn_ind = t_smooth_gt(t_add_c(worst, -0.75), eps);
                    unpaid_cpn += 1.0;
                    double mult = unpaid_cpn;
                    if (worst.val >= 0.75) unpaid_cpn = 0.0;
                    AadVar cpn_amt = t_scale(t_mul(phoenix_alive, cpn_ind), 100.0 * 0.03 * mult * df_t);
                    phoenix_pv = t_add(phoenix_pv, cpn_amt);

                    if (step < n_steps) {
                        AadVar ac_ind = t_smooth_gt(t_add_c(worst, -1.00), eps);
                        AadVar ac_red = t_scale(t_mul(phoenix_alive, ac_ind), 100.0 * df_t);
                        phoenix_pv = t_add(phoenix_pv, ac_red);
                        phoenix_alive = t_mul(phoenix_alive, t_add_c(t_scale(ac_ind, -1.0), 1.0));
                    } else {
                        AadVar put_loss = t_max0(t_add_c(t_scale(worst, -1.0), 1.00));
                        AadVar ki_loss = t_mul(knocked_in, put_loss);
                        AadVar red_frac = t_add_c(t_scale(ki_loss, -1.0), 1.0);
                        AadVar mat_pay = t_scale(t_mul(phoenix_alive, red_frac), 100.0 * df_t);
                        phoenix_pv = t_add(phoenix_pv, mat_pay);
                    }
                }
            }

            pair_pv += 0.5 * phoenix_pv.val;
            memset(g_adj, 0, (size_t)g_len * sizeof(double));
            g_adj[phoenix_pv.id] = 1.0;
            for (int id = phoenix_pv.id; id >= 0; --id) {
                double adj = g_adj[id];
                if (adj == 0.0) continue;
                TapeNode nd = g_nodes[id];
                if (nd.dl != 0.0) g_adj[nd.lhs] += adj * nd.dl;
                if (nd.dr != 0.0) g_adj[nd.rhs] += adj * nd.dr;
            }
            for (int a = 0; a < 3; ++a) sum_d[a] += 0.5 * g_adj[s0_id[a]];
            sum_v0 += 0.5 * g_adj[sig0_id[0]];
        }
        sum_pv += pair_pv;
        sum_pv2 += pair_pv * pair_pv;
    }
    free(nbuf);
    double nf = (double)half;
    *out_price = sum_pv / nf;
    double var = sum_pv2 / nf - (*out_price) * (*out_price);
    *out_se = sqrt(var > 0.0 ? var : 0.0) / sqrt(nf);
    for (int a = 0; a < 3; ++a) out_deltas[a] = sum_d[a] / nf;
    *out_vega0 = sum_v0 / nf;
}

int main(int argc, char **argv) {
    int n_paths = (argc > 1) ? atoi(argv[1]) : 32768;
    int n_steps = (argc > 2) ? atoi(argv[2]) : 48;

    double pde_price = 0.0, pde_delta = 0.0;
    run_pde_craig_sneyd(100.0, 100.0, 0.035, 0.015, 0.04, 2.0, 0.0484, 0.245, -0.60, 1.0, 121, 51, 80, 2, &pde_price, &pde_delta);

    const double ref_spots[3] = {100.0, 100.0, 100.0};
    const double q_arr[3] = {0.015, 0.010, 0.020};
    const double v0_arr[3] = {0.040, 0.050, 0.036};
    const double kappa_arr[3] = {2.0, 1.8, 2.2};
    const double theta_arr[3] = {0.0484, 0.0550, 0.0420};
    const double xi_arr[3] = {0.245, 0.224, 0.196};
    const double rho_arr[3] = {-0.60, -0.50, -0.55};
    double corr[3][3] = {{1.0, 0.65, 0.45}, {0.65, 1.0, 0.55}, {0.45, 0.55, 1.0}};
    double chol[3][3] = {{0}};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = corr[i][j];
            for (int k = 0; k < j; ++k) s -= chol[i][k] * chol[j][k];
            chol[i][j] = (i == j) ? sqrt(s) : s / chol[j][j];
        }
    }

    double price = 0.0, se = 0.0, deltas[3] = {0}, vega0 = 0.0;
    eval_phoenix_pass(n_paths, n_steps, 2026ULL, ref_spots, ref_spots, q_arr, v0_arr, kappa_arr, theta_arr, xi_arr, rho_arr, chol, 0.035, &price, &se, deltas, &vega0);

    double cg[3][3] = {{0}};
    for (int j = 0; j < 3; ++j) {
        double hj = 0.005 * ref_spots[j];
        double sup[3] = {ref_spots[0], ref_spots[1], ref_spots[2]};
        double sdn[3] = {ref_spots[0], ref_spots[1], ref_spots[2]};
        sup[j] += hj;
        sdn[j] -= hj;
        double pu, seu, du[3], vu, pd, sed, dd[3], vd;
        eval_phoenix_pass(n_paths, n_steps, 2026ULL, sup, ref_spots, q_arr, v0_arr, kappa_arr, theta_arr, xi_arr, rho_arr, chol, 0.035, &pu, &seu, du, &vu);
        eval_phoenix_pass(n_paths, n_steps, 2026ULL, sdn, ref_spots, q_arr, v0_arr, kappa_arr, theta_arr, xi_arr, rho_arr, chol, 0.035, &pd, &sed, dd, &vd);
        for (int i = 0; i < 3; ++i) cg[i][j] = (du[i] - dd[i]) / (2.0 * hj);
    }
    double cg01 = 0.5 * (cg[0][1] + cg[1][0]);

    printf(
        "{\n"
        "  \"pde_euro_cs_price\": %.10f,\n"
        "  \"pde_euro_cs_delta\": %.10f,\n"
        "  \"phoenix_price\": %.10f,\n"
        "  \"phoenix_std_error\": %.10f,\n"
        "  \"phoenix_delta0\": %.10f,\n"
        "  \"phoenix_delta1\": %.10f,\n"
        "  \"phoenix_delta2\": %.10f,\n"
        "  \"phoenix_vega0\": %.10f,\n"
        "  \"phoenix_cross_gamma_01\": %.10f\n"
        "}\n",
        pde_price, pde_delta, price, se, deltas[0], deltas[1], deltas[2], vega0, cg01
    );
    return 0;
}
