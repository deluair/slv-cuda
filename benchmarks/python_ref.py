#!/usr/bin/env python3
"""Vectorized NumPy reference for slv-cuda benchmark workload."""

import json
import math
import sys
from pathlib import Path

import numpy as np


def thomas_batch(a: np.ndarray, b: np.ndarray, c: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Batched Thomas solver along axis 0 for arrays of shape (n, m)."""
    n = b.shape[0]
    cp = np.empty_like(b)
    dp = np.empty_like(rhs)
    inv0 = 1.0 / b[0]
    cp[0] = c[0] * inv0
    dp[0] = rhs[0] * inv0
    for i in range(1, n):
        inv = 1.0 / (b[i] - a[i] * cp[i - 1])
        cp[i] = c[i] * inv if i + 1 < n else 0.0
        dp[i] = (rhs[i] - a[i] * dp[i - 1]) * inv
    x = np.empty_like(rhs)
    x[n - 1] = dp[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def build_stencils(g: np.ndarray) -> tuple[np.ndarray, ...]:
    n = len(g)
    d1_m = np.zeros(n)
    d1_0 = np.zeros(n)
    d1_p = np.zeros(n)
    d2_m = np.zeros(n)
    d2_0 = np.zeros(n)
    d2_p = np.zeros(n)
    h1 = g[1] - g[0]
    d1_0[0], d1_p[0] = -1.0 / h1, 1.0 / h1
    h0 = g[-1] - g[-2]
    d1_m[-1], d1_0[-1] = -1.0 / h0, 1.0 / h0
    hm = g[1:-1] - g[:-2]
    hp = g[2:] - g[1:-1]
    s = hm + hp
    d1_m[1:-1] = -hp / (hm * s)
    d1_0[1:-1] = (hp - hm) / (hm * hp)
    d1_p[1:-1] = hm / (hp * s)
    d2_m[1:-1] = 2.0 / (hm * s)
    d2_0[1:-1] = -2.0 / (hm * hp)
    d2_p[1:-1] = 2.0 / (hp * s)
    return d1_m, d1_0, d1_p, d2_m, d2_0, d2_p


def eval_cubic_spline(xs: np.ndarray, ys: np.ndarray, x: float) -> tuple[float, float]:
    n = len(xs)
    h = np.diff(xs)
    ta = np.zeros(n)
    tb = np.ones(n)
    tc = np.zeros(n)
    rhs = np.zeros(n)
    ta[1:-1] = h[:-1]
    tb[1:-1] = 2.0 * (h[:-1] + h[1:])
    tc[1:-1] = h[1:]
    rhs[1:-1] = 3.0 * ((ys[2:] - ys[1:-1]) / h[1:] - (ys[1:-1] - ys[:-2]) / h[:-1])
    c = thomas_batch(ta[:, None], tb[:, None], tc[:, None], rhs[:, None])[:, 0]
    idx = int(np.searchsorted(xs, x, side="right") - 1)
    idx = max(0, min(n - 2, idx))
    hi = h[idx]
    bi = (ys[idx + 1] - ys[idx]) / hi - hi * (2.0 * c[idx] + c[idx + 1]) / 3.0
    di = (c[idx + 1] - c[idx]) / (3.0 * hi)
    dx = x - xs[idx]
    val = float(ys[idx] + dx * (bi + dx * (c[idx] + dx * di)))
    d1 = float(bi + dx * (2.0 * c[idx] + 3.0 * di * dx))
    return val, d1


def run_pde_craig_sneyd(cfg: dict) -> tuple[float, float]:
    spot = float(cfg["spot"])
    strike = float(cfg["strike"])
    r = float(cfg["r"])
    q = float(cfg["q"])
    v0 = float(cfg["v0"])
    kappa = float(cfg["kappa"])
    theta = float(cfg["theta"])
    xi = float(cfg["xi"])
    rho = float(cfg["rho"])
    expiry = float(cfg["expiry"])
    nx = int(cfg["nx"])
    nv = int(cfg["nv"])
    nt = int(cfg["nt"])
    ran = int(cfg["rannacher_steps"])

    x0 = math.log(spot)
    xk = math.log(strike)
    std_scale = max(math.sqrt(max(v0, theta) * expiry), 0.20)
    half = min(max(5.0 * std_scale, 1.6), 3.2)
    x_min = min(x0, xk) - half
    x_max = max(x0, xk) + half

    scale_x = 0.18 * (x_max - x_min)
    c1 = math.asinh((x_min - xk) / scale_x)
    c2 = math.asinh((x_max - xk) / scale_x)
    x_grid = xk + scale_x * np.sinh(c1 + np.linspace(0.0, 1.0, nx) * (c2 - c1))
    x_grid[0], x_grid[-1] = x_min, x_max
    s_grid = np.exp(x_grid)

    v_max = max(max(v0, theta) + 6.0 * xi * math.sqrt(expiry), 1.5)
    dv_scale = min(max(v0 * 0.4, 0.01), 0.15)
    c_max = math.asinh(v_max / dv_scale)
    v_grid = dv_scale * np.sinh(np.linspace(0.0, 1.0, nv) * c_max)
    v_grid[0], v_grid[-1] = 0.0, v_max

    dx1_m, dx1_0, dx1_p, dx2_m, dx2_0, dx2_p = build_stencils(x_grid)
    dv1_m, dv1_0, dv1_p, dv2_m, dv2_0, dv2_p = build_stencils(v_grid)

    init_x = np.maximum(s_grid - strike, 0.0)
    for i in range(1, nx - 1):
        xa = 0.5 * (x_grid[i - 1] + x_grid[i])
        xb = 0.5 * (x_grid[i] + x_grid[i + 1])
        if xa < xk < xb:
            lo = max(xk, xa)
            init_x[i] = ((math.exp(xb) - math.exp(lo)) - strike * (xb - lo)) / (xb - xa)
    u = np.repeat(init_x[:, None], nv, axis=1)

    base_dt = expiry / nt
    rho_xi = rho * xi
    xi2 = xi * xi
    vj = v_grid[None, :]
    ax_int = 0.5 * vj
    bx_int = r - q - ax_int
    av_int = 0.5 * xi2 * vj[:, 1:-1]
    bv_int = kappa * (theta - vj[:, 1:-1])

    def eval_a0(mat: np.ndarray) -> np.ndarray:
        out = np.zeros_like(mat)
        dv_all = (
            dv1_m[1:-1] * mat[:, :-2]
            + dv1_0[1:-1] * mat[:, 1:-1]
            + dv1_p[1:-1] * mat[:, 2:]
        )
        out[1:-1, 1:-1] = (
            rho_xi
            * vj[:, 1:-1]
            * (
                dx1_m[1:-1, None] * dv_all[:-2, :]
                + dx1_0[1:-1, None] * dv_all[1:-1, :]
                + dx1_p[1:-1, None] * dv_all[2:, :]
            )
        )
        return out

    def eval_a1(mat: np.ndarray) -> np.ndarray:
        out = np.zeros_like(mat)
        out[0, :] = (r - q) * (dx1_0[0] * mat[0, :] + dx1_p[0] * mat[1, :]) - 0.5 * r * mat[0, :]
        out[-1, :] = (r - q) * (dx1_m[-1] * mat[-2, :] + dx1_0[-1] * mat[-1, :]) - 0.5 * r * mat[-1, :]
        d1 = dx1_m[1:-1, None] * mat[:-2, :] + dx1_0[1:-1, None] * mat[1:-1, :] + dx1_p[1:-1, None] * mat[2:, :]
        d2 = dx2_m[1:-1, None] * mat[:-2, :] + dx2_0[1:-1, None] * mat[1:-1, :] + dx2_p[1:-1, None] * mat[2:, :]
        out[1:-1, :] = ax_int * d2 + bx_int * d1 - 0.5 * r * mat[1:-1, :]
        return out

    def eval_a2(mat: np.ndarray) -> np.ndarray:
        out = np.zeros_like(mat)
        out[:, 0] = kappa * theta * (dv1_0[0] * mat[:, 0] + dv1_p[0] * mat[:, 1]) - 0.5 * r * mat[:, 0]
        out[:, -1] = -0.5 * r * mat[:, -1]
        d1 = dv1_m[1:-1] * mat[:, :-2] + dv1_0[1:-1] * mat[:, 1:-1] + dv1_p[1:-1] * mat[:, 2:]
        d2 = dv2_m[1:-1] * mat[:, :-2] + dv2_0[1:-1] * mat[:, 1:-1] + dv2_p[1:-1] * mat[:, 2:]
        out[:, 1:-1] = av_int * d2 + bv_int * d1 - 0.5 * r * mat[:, 1:-1]
        return out

    def solve_x(rhs: np.ndarray, adt: float) -> np.ndarray:
        ta = np.zeros((nx, nv))
        tb = np.empty((nx, nv))
        tc = np.zeros((nx, nv))
        tb[0, :] = 1.0 - adt * ((r - q) * dx1_0[0] - 0.5 * r)
        tc[0, :] = -adt * ((r - q) * dx1_p[0])
        ta[-1, :] = -adt * ((r - q) * dx1_m[-1])
        tb[-1, :] = 1.0 - adt * ((r - q) * dx1_0[-1] - 0.5 * r)
        ta[1:-1, :] = -adt * (ax_int * dx2_m[1:-1, None] + bx_int * dx1_m[1:-1, None])
        tb[1:-1, :] = 1.0 - adt * (ax_int * dx2_0[1:-1, None] + bx_int * dx1_0[1:-1, None] - 0.5 * r)
        tc[1:-1, :] = -adt * (ax_int * dx2_p[1:-1, None] + bx_int * dx1_p[1:-1, None])
        return thomas_batch(ta, tb, tc, rhs)

    def solve_v(rhs: np.ndarray, adt: float) -> np.ndarray:
        ta = np.zeros((nv, nx))
        tb = np.empty((nv, nx))
        tc = np.zeros((nv, nx))
        tb[0, :] = 1.0 - adt * (kappa * theta * dv1_0[0] - 0.5 * r)
        tc[0, :] = -adt * (kappa * theta * dv1_p[0])
        tb[-1, :] = 1.0 + adt * 0.5 * r
        ta[1:-1, :] = -adt * (av_int.T * dv2_m[1:-1, None] + bv_int.T * dv1_m[1:-1, None])
        tb[1:-1, :] = 1.0 - adt * (av_int.T * dv2_0[1:-1, None] + bv_int.T * dv1_0[1:-1, None] - 0.5 * r)
        tc[1:-1, :] = -adt * (av_int.T * dv2_p[1:-1, None] + bv_int.T * dv1_p[1:-1, None])
        return thomas_batch(ta, tb, tc, rhs.T).T

    for s_idx in range(nt + ran):
        is_ran = s_idx < 2 * ran
        dt = 0.5 * base_dt if is_ran else base_dt
        a0_u = eval_a0(u)
        if is_ran:
            y0 = u + dt * a0_u
            y1 = solve_x(y0, dt)
            u = solve_v(y1, dt)
        else:
            adt = 0.5 * dt
            a1_u = eval_a1(u)
            a2_u = eval_a2(u)
            y0 = u + dt * (a0_u + a1_u + a2_u)
            y1 = solve_x(y0 - adt * a1_u, adt)
            y2 = solve_v(y1 - adt * a2_u, adt)
            a0_y2 = eval_a0(y2)
            y0 = y0 + 0.5 * dt * (a0_y2 - a0_u)
            y1 = solve_x(y0 - adt * a1_u, adt)
            u = solve_v(y1 - adt * a2_u, adt)

    p_vs = np.empty(nv)
    dx_vs = np.empty(nv)
    for j in range(nv):
        p_vs[j], dx_vs[j] = eval_cubic_spline(x_grid, u[:, j], x0)
    price, _ = eval_cubic_spline(v_grid, p_vs, v0)
    du_dx, _ = eval_cubic_spline(v_grid, dx_vs, v0)
    return max(price, 0.0), du_dx / spot


def splitmix64_vec(seed: np.ndarray) -> np.ndarray:
    mask64 = np.uint64(0xFFFFFFFFFFFFFFFF)
    z = (seed + np.uint64(0x9E3779B97F4A7C15)) & mask64
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & mask64
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & mask64
    return (z ^ (z >> np.uint64(31))) & mask64


def gen_xoshiro_normals(half: int, n_steps: int, seed: int) -> np.ndarray:
    """Vectorized Xoshiro256++ + Box-Muller matching Rust/C bit-for-bit across (half, n_steps * 6)."""
    idx = np.arange(half, dtype=np.uint64)
    # Exact sequential SplitMix64 seeding matching Rust/C
    seeds = np.uint64(seed) ^ ((idx * np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF))
    c_inc = np.uint64(0x9E3779B97F4A7C15)
    s0 = splitmix64_vec(seeds)
    seeds = seeds + c_inc
    s1 = splitmix64_vec(seeds)
    seeds = seeds + c_inc
    s2 = splitmix64_vec(seeds)
    seeds = seeds + c_inc
    s3 = splitmix64_vec(seeds)

    inv2p53 = 1.0 / float(1 << 53)
    out = np.empty((half, n_steps * 6), dtype=np.float64)
    c17 = np.uint64(17)
    c23 = np.uint64(23)
    c41 = np.uint64(41)
    c45 = np.uint64(45)
    c19 = np.uint64(19)
    c11 = np.uint64(11)

    def next_u() -> np.ndarray:
        nonlocal s0, s1, s2, s3
        sum03 = s0 + s3
        res = ((sum03 << c23) | (sum03 >> c41)) + s0
        t = s1 << c17
        s2 ^= s0
        s3 ^= s1
        s1 ^= s2
        s0 ^= s3
        s2 ^= t
        s3 = (s3 << c45) | (s3 >> c19)
        u = (res >> c11).astype(np.float64) * inv2p53
        return np.clip(u, 1e-12, 1.0 - 1e-12)

    for col in range(0, n_steps * 6, 2):
        u1 = next_u()
        u2 = next_u()
        rad = np.sqrt(-2.0 * np.log(u1))
        th = (2.0 * math.pi) * u2
        out[:, col] = rad * np.cos(th)
        out[:, col + 1] = rad * np.sin(th)
    return out


def erfc_vec(x: np.ndarray) -> np.ndarray:
    """Pure vectorized erf/norm_cdf without scipy via Abramowitz-Stegun 7.1.26 (error < 1.5e-7) or math.erfc."""
    # Exact math.erfc via numpy frompyfunc or fast polynomial? Wait: math.erfc over 16384 elements is tiny only when psi > 1.5!
    return np.frompyfunc(math.erfc, 1, 1)(x).astype(np.float64)


def eval_phoenix_pass(
    n_paths: int,
    n_steps: int,
    seed: int,
    spots_ov: list[float],
    cfg: dict,
    chol: np.ndarray,
) -> tuple[float, float, list[float], float]:
    half = (n_paths + 1) // 2
    normals = gen_xoshiro_normals(half, n_steps, seed)
    dt = 2.0 / n_steps
    r = float(cfg["r"])
    eps = float(cfg["aad_smooth_eps"])
    assets = cfg["assets"]
    ref_spots = [float(a["spot"]) for a in assets]
    qs = [float(a["q"]) for a in assets]
    v0s = [float(a["v0"]) for a in assets]
    kappas = [float(a["kappa"]) for a in assets]
    thetas = [float(a["theta"]) for a in assets]
    xis = [float(a["xi"]) for a in assets]
    rhos = [float(a["rho"]) for a in assets]
    sqrt_v0 = [math.sqrt(v) for v in v0s]

    obs_flags = [False] * (n_steps + 1)
    for ot in cfg["obs_times"]:
        best = min(range(1, n_steps + 1), key=lambda s: abs(s * dt - ot))
        obs_flags[best] = True

    # Forward-mode AD with 4 tangents: [dS0, dS1, dS2, dSig0]
    pair_pv = np.zeros(half, dtype=np.float64)
    sum_d = [np.zeros(half, dtype=np.float64) for _ in range(3)]
    sum_v0 = np.zeros(half, dtype=np.float64)

    for sign in (1.0, -1.0):
        # Val and 4-component tangent (shape (half, 4))
        s_val = [np.full(half, spots_ov[a], dtype=np.float64) for a in range(3)]
        s_tan = [np.zeros((half, 4), dtype=np.float64) for _ in range(3)]
        for a in range(3):
            s_tan[a][:, a] = 1.0
        sig0_tan = np.zeros((3, 4), dtype=np.float64)
        sig0_tan[0, 3] = 1.0

        v_cur = [np.full(half, v0s[a], dtype=np.float64) for a in range(3)]
        ki_val = np.zeros(half, dtype=np.float64)
        ki_tan = np.zeros((half, 4), dtype=np.float64)
        pv_val = np.zeros(half, dtype=np.float64)
        pv_tan = np.zeros((half, 4), dtype=np.float64)
        alive_val = np.ones(half, dtype=np.float64)
        alive_tan = np.zeros((half, 4), dtype=np.float64)
        unpaid_cpn = np.zeros(half, dtype=np.float64)

        off = 0
        for step in range(1, n_steps + 1):
            t_curr = step * dt
            zv = [sign * normals[:, off + 2 * a] for a in range(3)]
            zi = [sign * normals[:, off + 2 * a + 1] for a in range(3)]
            off += 6
            zc = [
                chol[0, 0] * zi[0],
                chol[1, 0] * zi[0] + chol[1, 1] * zi[1],
                chol[2, 0] * zi[0] + chol[2, 1] * zi[1] + chol[2, 2] * zi[2],
            ]

            for a in range(3):
                v_pos = np.maximum(v_cur[a], 0.0)
                kap = kappas[a]
                th = thetas[a]
                xi = xis[a]
                rho = rhos[a]
                ek = math.exp(-kap * dt)
                xi2 = xi * xi
                m_mean = th + (v_pos - th) * ek
                s2 = v_pos * xi2 * ek * (1.0 - ek) / kap + th * xi2 * (1.0 - ek) ** 2 / (2.0 * kap)
                psi = s2 / np.maximum(m_mean * m_mean, 1e-16)

                low = psi <= 1.5
                v_next = np.empty_like(v_pos)
                a_val = np.zeros_like(v_pos)
                b2 = np.zeros_like(v_pos)
                p_zero = np.zeros_like(v_pos)
                beta = np.zeros_like(v_pos)

                if np.any(low):
                    inv_psi = 2.0 / psi[low]
                    b2_l = np.maximum(inv_psi - 1.0 + np.sqrt(inv_psi * (inv_psi - 1.0)), 0.0)
                    a_l = m_mean[low] / (1.0 + b2_l)
                    v_next[low] = a_l * (np.sqrt(b2_l) + zv[a][low]) ** 2
                    a_val[low] = a_l
                    b2[low] = b2_l
                if np.any(~low):
                    hi = ~low
                    pz = (psi[hi] - 1.0) / (psi[hi] + 1.0)
                    bt = (1.0 - pz) / np.maximum(m_mean[hi], 1e-12)
                    u = 0.5 * erfc_vec(-zv[a][hi] * 0.7071067811865475)
                    vn_h = np.where(u <= pz, 0.0, np.log((1.0 - pz) / np.maximum(1.0 - u, 1e-12)) / bt)
                    v_next[hi] = vn_h
                    p_zero[hi] = pz
                    beta[hi] = bt

                c_rho = rho / xi
                l2_dt = 0.25 * dt
                k1_lin = c_rho * (0.5 * kap * dt - 1.0)
                k2_lin = c_rho * (0.5 * kap * dt + 1.0)
                k1 = k1_lin - l2_dt
                k2 = k2_lin - l2_dt
                k3 = 0.5 * dt * (1.0 - rho * rho)
                k4 = k3
                big_a = k2 + 0.5 * k4

                k0_star = np.full_like(v_pos, -c_rho * kap * th * dt)
                mask1 = low & (2.0 * big_a * a_val < 0.98)
                if np.any(mask1):
                    d = 1.0 - 2.0 * big_a * a_val[mask1]
                    k0_star[mask1] = -(k1 + 0.5 * k3) * v_pos[mask1] - (
                        (big_a * a_val[mask1] * b2[mask1]) / d - 0.5 * np.log(d)
                    )
                mask2 = (~low) & (big_a < beta * 0.98)
                if np.any(mask2):
                    ea = p_zero[mask2] + (1.0 - p_zero[mask2]) * beta[mask2] / (beta[mask2] - big_a)
                    k0_star[mask2] = -(k1 + 0.5 * k3) * v_pos[mask2] - np.log(np.maximum(ea, 1e-12))

                lin_t = k1_lin * v_pos + k2_lin * v_next + np.sqrt(np.maximum(k3 * v_pos + k4 * v_next, 0.0)) * zc[a]
                quad_t = -l2_dt * (v_pos + v_next)
                dc = (r - qs[a]) * dt + k0_star
                ex = np.exp(dc + lin_t + quad_t)

                # Tangent of exp factor wrt sig0 (only asset 0 has sig0_tan != 0)
                s_tan[a] = s_tan[a] * ex[:, None]
                if a == 0:
                    d_ex_dsig0 = ex * (lin_t + 2.0 * quad_t) / sqrt_v0[0]
                    s_tan[0][:, 3] += s_val[0] * d_ex_dsig0
                s_val[a] = s_val[a] * ex
                v_cur[a] = v_next

            if obs_flags[step]:
                df_t = math.exp(-r * t_curr)
                w_val = s_val[0] / ref_spots[0]
                w_tan = s_tan[0] / ref_spots[0]
                for a in range(1, 3):
                    pa_val = s_val[a] / ref_spots[a]
                    pa_tan = s_tan[a] / ref_spots[a]
                    take_p = pa_val < w_val
                    w_val = np.where(take_p, pa_val, w_val)
                    w_tan = np.where(take_p[:, None], pa_tan, w_tan)

                def smooth_gt(x_v: np.ndarray, x_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                    z = np.clip(x_v / eps, -40.0, 40.0)
                    sig = 1.0 / (1.0 + np.exp(-z))
                    ds = (sig * (1.0 - sig) / eps)[:, None] * x_t
                    return sig, ds

                ki_v, ki_t = smooth_gt(0.65 - w_val, -w_tan)
                om_ki_v, om_ki_t = 1.0 - ki_v, -ki_t
                om_pk_v, om_pk_t = 1.0 - ki_val, -ki_tan
                surv_v = om_pk_v * om_ki_v
                surv_t = om_pk_v[:, None] * om_ki_t + om_ki_v[:, None] * om_pk_t
                ki_val = 1.0 - surv_v
                ki_tan = -surv_t

                cpn_v, cpn_t = smooth_gt(w_val - 0.75, w_tan)
                unpaid_cpn += 1.0
                mult = unpaid_cpn.copy()
                unpaid_cpn = np.where(w_val >= 0.75, 0.0, unpaid_cpn)
                scale_cpn = 100.0 * 0.03 * mult * df_t
                pv_val += scale_cpn * (alive_val * cpn_v)
                pv_tan += scale_cpn[:, None] * (alive_val[:, None] * cpn_t + cpn_v[:, None] * alive_tan)

                if step < n_steps:
                    ac_v, ac_t = smooth_gt(w_val - 1.00, w_tan)
                    ac_red_v = 100.0 * df_t * (alive_val * ac_v)
                    ac_red_t = (100.0 * df_t) * (alive_val[:, None] * ac_t + ac_v[:, None] * alive_tan)
                    pv_val += ac_red_v
                    pv_tan += ac_red_t
                    cont_v = 1.0 - ac_v
                    cont_t = -ac_t
                    new_alive_v = alive_val * cont_v
                    alive_tan = alive_val[:, None] * cont_t + cont_v[:, None] * alive_tan
                    alive_val = new_alive_v
                else:
                    raw_loss = 1.00 - w_val
                    put_v = np.maximum(raw_loss, 0.0)
                    put_t = np.where(raw_loss[:, None] > 0.0, -w_tan, 0.0)
                    kl_v = ki_val * put_v
                    kl_t = ki_val[:, None] * put_t + put_v[:, None] * ki_tan
                    red_v = 1.0 - kl_v
                    red_t = -kl_t
                    pv_val += (100.0 * df_t) * (alive_val * red_v)
                    pv_tan += (100.0 * df_t) * (alive_val[:, None] * red_t + red_v[:, None] * alive_tan)

        pair_pv += 0.5 * pv_val
        for a in range(3):
            sum_d[a] += 0.5 * pv_tan[:, a]
        sum_v0 += 0.5 * pv_tan[:, 3]

    price = float(np.mean(pair_pv))
    se = float(np.std(pair_pv, ddof=0) / math.sqrt(half))
    deltas = [float(np.mean(sum_d[a])) for a in range(3)]
    vega0 = float(np.mean(sum_v0))
    return price, se, deltas, vega0


def main() -> None:
    wl_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "workload.json"
    wl = json.loads(wl_path.read_text(encoding="utf-8"))

    pde_price, pde_delta = run_pde_craig_sneyd(wl["pde"])

    ph = wl["phoenix"]
    n_paths = int(ph["n_paths"])
    n_steps = int(ph["n_steps"])
    seed = int(ph["seed"])
    chol = np.linalg.cholesky(np.array(ph["spot_corr"], dtype=np.float64))
    ref_spots = [float(a["spot"]) for a in ph["assets"]]

    price, se, deltas, vega0 = eval_phoenix_pass(n_paths, n_steps, seed, ref_spots, ph, chol)

    cg = np.zeros((3, 3), dtype=np.float64)
    for j in range(3):
        hj = 0.005 * ref_spots[j]
        sup = list(ref_spots)
        sdn = list(ref_spots)
        sup[j] += hj
        sdn[j] -= hj
        _, _, du, _ = eval_phoenix_pass(n_paths, n_steps, seed, sup, ph, chol)
        _, _, dd, _ = eval_phoenix_pass(n_paths, n_steps, seed, sdn, ph, chol)
        for i in range(3):
            cg[i, j] = (du[i] - dd[i]) / (2.0 * hj)
    cg01 = 0.5 * (cg[0, 1] + cg[1, 0])

    out = {
        "pde_euro_cs_price": round(pde_price, 10),
        "pde_euro_cs_delta": round(pde_delta, 10),
        "phoenix_price": round(price, 10),
        "phoenix_std_error": round(se, 10),
        "phoenix_delta0": round(deltas[0], 10),
        "phoenix_delta1": round(deltas[1], 10),
        "phoenix_delta2": round(deltas[2], 10),
        "phoenix_vega0": round(vega0, 10),
        "phoenix_cross_gamma_01": round(float(cg01), 10),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
