"""Independent vectorized formulas and cross-checks of the raw chain."""

import numpy as np
from scipy.special import ndtr


def dupire(k, out, theta, slope, phi, dphi, rho):
    p = phi * k + rho
    disc = np.sqrt(p * p + (1 - rho * rho))
    w = 0.5 * theta * (1 + rho * phi * k + disc)
    wk = 0.5 * theta * phi * (rho + p / disc)
    wkk = 0.5 * theta * phi * phi * (1 - rho * rho) / (disc * disc * disc)
    wt = (w / theta + 0.5 * theta * k * dphi * (rho + p / disc)) * slope
    g = (1 - k * wk / (2 * w)) ** 2 - 0.25 * wk * wk * (1 / w + 0.25) + 0.5 * wkk
    if np.any(wt <= 0) or np.any(g <= 0):
        raise ValueError("invalid variance")
    np.sqrt(wt / g, out=out)


def phoenix(levels, out):
    n = levels.shape[1] - 252
    inv = 1 / levels[:, :n]
    paid = np.zeros(inv.shape, dtype=np.int32)
    hit = np.zeros_like(paid, dtype=bool)
    alive = np.ones_like(hit)
    for m in range(1, 13):
        ratios = levels[:, 21 * m : 21 * m + n] * inv
        w = np.minimum(
            np.minimum(ratios, np.roll(ratios, -1, axis=0)), np.roll(ratios, -2, axis=0)
        )
        paid[alive & (w >= 0.75)] = m
        hit |= w < 0.65
        alive &= w < 1
    out[:] = (np.where(alive & hit, w, 1.0) + 0.01 * paid).ravel()


def check_chain(chain, market):
    df = np.genfromtxt(chain, delimiter=",", names=True)
    d = df[(df["bid_c"] > 0) & (df["bid_p"] > 0)]
    assert len(df) == market["rows"] and len(d) == market["used"]
    s, t = market["spot"], market["expiry"]
    assert np.all(d["S0"] == s) and np.all(d["T"] == t)
    k = d["strike"]
    call = (d["bid_c"] + d["ask_c"]) / 2
    put = (d["bid_p"] + d["ask_p"]) / 2
    dq, dr = np.linalg.lstsq(
        np.column_stack([np.ones_like(k), -k / s]), (call - put) / s, rcond=None
    )[0]
    f = s * dq / dr
    assert abs(f - market["forward"]) < 1e-10
    sign = np.where(k < f, -1, 1)
    price = np.where(k < f, put, call)
    low, high = np.zeros_like(k), np.full_like(k, 6.0)
    for _ in range(60):
        vol = (low + high) / 2
        v = vol * np.sqrt(t)
        d1 = np.log(f / k) / v + v / 2
        pv = dr * sign * (f * ndtr(sign * d1) - k * ndtr(sign * (d1 - v)))
        low = np.where(pv < price, vol, low)
        high = np.where(pv >= price, vol, high)
    theta, rho, phi = [market[key] for key in ("theta", "rho", "phi")]
    z = phi * np.log(k / f)
    fitted = np.sqrt(
        theta * (1 + rho * z + np.sqrt((z + rho) ** 2 + 1 - rho * rho)) / (2 * t)
    )
    rmse = np.sqrt(np.mean((fitted - vol) ** 2))
    assert abs(rmse - market["iv_rmse"]) < 1e-10
    return {
        "forward_abs_diff": abs(f - market["forward"]),
        "iv_rmse_abs_diff": abs(rmse - market["iv_rmse"]),
    }


def check_uncertainty(pay, years, stats):
    x = pay.reshape(-1, len(years)).mean(axis=0)
    n = len(x)
    u = x - x.mean()
    h = (n - 1) / n
    hc0 = np.linalg.norm(u) / n
    np.testing.assert_allclose(
        stats["hc0_to_hc3"],
        [hc0, hc0 / np.sqrt(h), hc0 / np.sqrt(h), hc0 / h],
        rtol=0,
        atol=1e-12,
    )
    groups, idx, weights = np.unique(years, return_inverse=True, return_counts=True)
    g = len(groups)
    sums = np.bincount(idx, weights=u)
    leave_out = sums / (n - weights)
    cr = [
        np.linalg.norm(sums) / n * np.sqrt(g / (g - 1)),
        np.sqrt(sums @ leave_out / n),
        np.linalg.norm(leave_out) * np.sqrt((g - 1) / g),
    ]
    np.testing.assert_allclose(stats["crv1_to_crv3"], cr, rtol=0, atol=1e-12)
    # Bartlett weights equal the overlap of two rectangular windows.
    se = np.linalg.norm(np.convolve(u, np.ones(252))) / (n * np.sqrt(252))
    assert abs(se - stats["hac"]) < 1e-12 and abs(x.mean() - stats["mean"]) < 1e-12
    assert (
        stats["start_years"] == g and stats["starts"] == n and stats["hac_lags"] == 251
    )
    assert (
        np.isfinite(stats["circular_block_bootstrap"])
        and stats["circular_block_bootstrap"] > 0
    )
