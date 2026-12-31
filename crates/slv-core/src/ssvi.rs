//! Arbitrage-free SSVI / eSSVI implied volatility surface (Gatheral & Jacquier 2014)
//! and exact Dupire (1994) local volatility surface extraction (`LocalVolSurface`).

use crate::error::SlvError;
use crate::math::{solve_linear_system, CubicSpline1D};

/// Market implied volatility quote for surface calibration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IvQuote {
    /// Time to expiry in years (`> 0`).
    pub expiry: f64,
    /// Option strike (`> 0`).
    pub strike: f64,
    /// Market Black-Scholes implied volatility (`> 0`).
    pub implied_vol: f64,
}

/// Arbitrage diagnostics report for a calibrated SSVI / eSSVI surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArbitrageReport {
    /// Minimum Durrleman density function `g(k, t)` across tested grid (`>= 0` means butterfly-free).
    pub min_g_density: f64,
    /// Minimum `dw/dt` calendar variance slope across tested grid (`>= 0` means calendar-free).
    pub min_dw_dt: f64,
    /// Maximum Gatheral-Jacquier condition 1 value: `theta * phi * (1 + |rho|)` (must be `< 4`).
    pub max_gj_cond1: f64,
    /// Maximum Gatheral-Jacquier condition 2 value: `theta * phi^2 * (1 + |rho|)` (must be `<= 4`).
    pub max_gj_cond2: f64,
    /// True iff all butterfly and calendar arbitrage checks pass.
    pub is_arbitrage_free: bool,
}

/// Global power-law SSVI parameters with monotonic ATM total-variance curve `theta(t)`.
///
/// Uses `phi(theta) = eta * theta^(-gamma) * (1 + theta)^(gamma - 1)` so that for
/// `0 < gamma <= 0.5` and `eta * (1 + |rho|) <= 2`, Gatheral-Jacquier (2014) butterfly
/// conditions hold uniformly for all `theta > 0` (when `theta` is increasing in `t`).
#[derive(Debug, Clone)]
pub struct SsviSurface {
    /// Initial spot price `S0`.
    pub spot: f64,
    /// Risk-free rate `r`.
    pub r: f64,
    /// Continuous dividend yield `q`.
    pub q: f64,
    /// Global correlation / skew parameter `rho in (-1, 1)`.
    pub rho: f64,
    /// Power-law wing scale `eta > 0`.
    pub eta: f64,
    /// Power-law exponent `gamma in (0, 0.5]`.
    pub gamma: f64,
    /// Sorted expiry grid `T_i > 0`.
    pub expiries: Vec<f64>,
    /// Strictly increasing ATM total variances `theta_i = sigma_atm(T_i)^2 * T_i`.
    pub thetas: Vec<f64>,
}

impl SsviSurface {
    /// Construct and validate an SSVI surface from explicit parameters and ATM total-variance curve.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        spot: f64,
        r: f64,
        q: f64,
        rho: f64,
        eta: f64,
        gamma: f64,
        expiries: Vec<f64>,
        thetas: Vec<f64>,
    ) -> Result<Self, SlvError> {
        if !spot.is_finite() || spot <= 0.0 || !r.is_finite() || !q.is_finite() {
            return Err(SlvError::InvalidInput(
                "SSVI spot/r/q must be finite and spot > 0".to_string(),
            ));
        }
        if !rho.is_finite() || rho.abs() >= 1.0 {
            return Err(SlvError::InvalidInput(format!(
                "SSVI rho must lie in (-1, 1), got {rho}"
            )));
        }
        if !eta.is_finite() || eta <= 0.0 {
            return Err(SlvError::InvalidInput(format!(
                "SSVI eta must be > 0, got {eta}"
            )));
        }
        if !gamma.is_finite() || gamma <= 0.0 || gamma > 0.5 {
            return Err(SlvError::InvalidInput(format!(
                "SSVI gamma must lie in (0, 0.5], got {gamma}"
            )));
        }
        if expiries.is_empty() || expiries.len() != thetas.len() {
            return Err(SlvError::InvalidInput(
                "SSVI expiries and thetas must be non-empty and equal length".to_string(),
            ));
        }
        for i in 0..expiries.len() {
            if !expiries[i].is_finite()
                || expiries[i] <= 0.0
                || !thetas[i].is_finite()
                || thetas[i] <= 0.0
            {
                return Err(SlvError::InvalidInput(
                    "SSVI expiries and thetas must be strictly positive and finite".to_string(),
                ));
            }
            if i > 0 {
                if expiries[i] <= expiries[i - 1] {
                    return Err(SlvError::InvalidInput(
                        "SSVI expiries must be strictly increasing".to_string(),
                    ));
                }
                if thetas[i] <= thetas[i - 1] {
                    return Err(SlvError::InvalidInput(
                        "SSVI ATM total variances theta(T) must be strictly increasing for calendar no-arbitrage".to_string(),
                    ));
                }
            }
        }
        Ok(Self {
            spot,
            r,
            q,
            rho,
            eta,
            gamma,
            expiries,
            thetas,
        })
    }

    /// Forward price `F(t) = S0 * exp((r - q) * t)`.
    #[inline]
    pub fn forward(&self, t: f64) -> f64 {
        self.spot * ((self.r - self.q) * t).exp()
    }

    /// Smooth C1 piecewise-linear/monotone interpolation of `theta(t)` and `dtheta/dt`
    /// using PCHIP-like harmonic slopes or smooth C1 cubic Hermite through `(0, 0)` and `(T_i, theta_i)`.
    pub fn theta_and_deriv(&self, t: f64) -> (f64, f64) {
        let t_clamped = t.max(1e-7);
        let n = self.expiries.len();
        // Build knot points including (0, 0)
        if t_clamped <= self.expiries[0] {
            let slope = self.thetas[0] / self.expiries[0];
            return (slope * t_clamped, slope);
        }
        if t_clamped >= self.expiries[n - 1] {
            let slope = if n >= 2 {
                (self.thetas[n - 1] - self.thetas[n - 2])
                    / (self.expiries[n - 1] - self.expiries[n - 2])
            } else {
                self.thetas[0] / self.expiries[0]
            };
            let dt = t_clamped - self.expiries[n - 1];
            return (self.thetas[n - 1] + slope * dt, slope);
        }
        // Locate segment [i, i+1] and use Fritsch-Carlson monotone cubic Hermite interpolation
        // so theta(t) is C1 smooth and strictly increasing everywhere.
        let mut idx = 0usize;
        for i in 0..(n - 1) {
            if t_clamped >= self.expiries[i] && t_clamped <= self.expiries[i + 1] {
                idx = i;
                break;
            }
        }
        let secants: Vec<f64> = (0..n)
            .map(|i| {
                if i == 0 {
                    self.thetas[0] / self.expiries[0]
                } else {
                    (self.thetas[i] - self.thetas[i - 1])
                        / (self.expiries[i] - self.expiries[i - 1])
                }
            })
            .collect();

        let slope_at = |k: usize| -> f64 {
            if k == 0 {
                0.5 * (secants[0] + secants[1])
            } else if k == n - 1 {
                secants[n - 1]
            } else {
                let d0 = secants[k];
                let d1 = secants[k + 1];
                if d0 * d1 <= 0.0 {
                    0.0
                } else {
                    2.0 * d0 * d1 / (d0 + d1)
                }
            }
        };

        let t0 = self.expiries[idx];
        let t1 = self.expiries[idx + 1];
        let h = t1 - t0;
        let u = (t_clamped - t0) / h;
        let y0 = self.thetas[idx];
        let y1 = self.thetas[idx + 1];
        let m0 = slope_at(idx) * h;
        let m1 = slope_at(idx + 1) * h;

        let u2 = u * u;
        let u3 = u2 * u;
        let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
        let h10 = u3 - 2.0 * u2 + u;
        let h01 = -2.0 * u3 + 3.0 * u2;
        let h11 = u3 - u2;
        let theta = h00 * y0 + h10 * m0 + h01 * y1 + h11 * m1;

        let dh00 = 6.0 * u2 - 6.0 * u;
        let dh10 = 3.0 * u2 - 4.0 * u + 1.0;
        let dh01 = -6.0 * u2 + 6.0 * u;
        let dh11 = 3.0 * u2 - 2.0 * u;
        let dtheta_dt = (dh00 * y0 + dh10 * m0 + dh01 * y1 + dh11 * m1) / h;
        (theta.max(1e-10), dtheta_dt.max(1e-10))
    }

    /// Power-law `phi(theta) = eta * theta^(-gamma) * (1 + theta)^(gamma - 1)` and `d(phi)/d(theta)`.
    #[inline]
    pub fn phi_and_deriv(&self, theta: f64) -> (f64, f64) {
        let th = theta.max(1e-10);
        let one_plus = 1.0 + th;
        let phi = self.eta * th.powf(-self.gamma) * one_plus.powf(self.gamma - 1.0);
        let dphi_dtheta = phi * (-self.gamma / th + (self.gamma - 1.0) / one_plus);
        (phi, dphi_dtheta)
    }

    /// Total implied variance `w(k, t)` plus partial derivatives `(w, dw_dk, d2w_dk2, dw_dt)`.
    pub fn total_variance_and_derivs(&self, strike: f64, t: f64) -> (f64, f64, f64, f64) {
        let (theta, dtheta_dt) = self.theta_and_deriv(t);
        let (phi, dphi_dtheta) = self.phi_and_deriv(theta);
        let fwd = self.forward(t.max(1e-7));
        let k = (strike / fwd).ln();

        let p = phi * k + self.rho;
        let disc = (p * p + (1.0 - self.rho * self.rho)).sqrt();

        let w = 0.5 * theta * (1.0 + self.rho * phi * k + disc);
        let dw_dk = 0.5 * theta * phi * (self.rho + p / disc);
        let d2w_dk2 = 0.5 * theta * phi * phi * (1.0 - self.rho * self.rho) / (disc * disc * disc);

        // Partial derivative wrt theta holding k fixed:
        let dw_dtheta_k = (w / theta) + 0.5 * theta * k * dphi_dtheta * (self.rho + p / disc);
        // Account for forward drift dk/dt = -(r - q) in total time derivative at fixed strike K:
        // Dupire formula uses dw/dt at fixed log-moneyness k = ln(K/F_t) when r, q appear in spot drift,
        // specifically dw/dt|_K = dw/dt|_k + dw/dk * (-(r - q)), and Dupire numerator with k = ln(K/F_t)
        // is simply dw/dt|_k = dw/dtheta * dtheta/dt! (Gatheral 2006 / Gatheral-Jacquier 2014 eq. 2.1).
        let dw_dt_fixed_k = dw_dtheta_k * dtheta_dt;

        (w.max(1e-10), dw_dk, d2w_dk2, dw_dt_fixed_k)
    }

    /// Black-Scholes implied volatility `sigma_imp(K, t)` from the SSVI surface.
    #[inline]
    pub fn implied_vol(&self, strike: f64, t: f64) -> Result<f64, SlvError> {
        if !strike.is_finite() || strike <= 0.0 || !t.is_finite() || t <= 0.0 {
            return Err(SlvError::InvalidInput(
                "Strike and expiry must be strictly positive".to_string(),
            ));
        }
        let (w, _, _, _) = self.total_variance_and_derivs(strike, t);
        Ok((w / t).sqrt())
    }

    /// Exact Dupire (1994) local volatility `sigma_loc(K, t)` from Gatheral's SSVI local variance formula.
    pub fn local_vol(&self, strike: f64, t: f64) -> Result<f64, SlvError> {
        if !strike.is_finite() || strike <= 0.0 || !t.is_finite() || t <= 0.0 {
            return Err(SlvError::InvalidInput(
                "local_vol requires positive finite strike and t".to_string(),
            ));
        }
        let t_eff = t.max(1e-5);
        let fwd = self.forward(t_eff);
        let k = (strike / fwd).ln();
        let (w, dw_dk, d2w_dk2, dw_dt) = self.total_variance_and_derivs(strike, t_eff);

        let term1 = 1.0 - (k * dw_dk) / (2.0 * w);
        let g = term1 * term1 - 0.25 * dw_dk * dw_dk * (1.0 / w + 0.25) + 0.5 * d2w_dk2;

        if g <= 1e-8 || dw_dt <= 0.0 {
            return Err(SlvError::NumericalError(format!(
                "Dupire local variance invalid at K={strike}, t={t}: g={g}, dw_dt={dw_dt}"
            )));
        }
        let local_var = (dw_dt / g).clamp(1e-6, 9.0);
        Ok(local_var.sqrt())
    }

    /// Check Gatheral-Jacquier (2014) static butterfly & calendar arbitrage conditions
    /// across all surface expiries and log-moneyness `k in [-2.0, 2.0]`.
    pub fn check_arbitrage(&self) -> ArbitrageReport {
        let mut min_g = f64::INFINITY;
        let mut min_dw_dt = f64::INFINITY;
        let mut max_c1 = 0.0_f64;
        let mut max_c2 = 0.0_f64;

        let t_max = self.expiries[self.expiries.len() - 1];
        let nt = 24usize;
        let nk = 81usize;

        for it in 0..nt {
            let t = 0.02 + (t_max - 0.02) * (it as f64) / ((nt - 1) as f64);
            let t = t.max(1e-3);
            let (theta, _) = self.theta_and_deriv(t);
            let (phi, _) = self.phi_and_deriv(theta);
            let c1 = theta * phi * (1.0 + self.rho.abs());
            let c2 = theta * phi * phi * (1.0 + self.rho.abs());
            max_c1 = max_c1.max(c1);
            max_c2 = max_c2.max(c2);

            let fwd = self.forward(t);
            for ik in 0..nk {
                let k = -2.0 + 4.0 * (ik as f64) / ((nk - 1) as f64);
                let strike = fwd * k.exp();
                let (w, dw_dk, d2w_dk2, dw_dt) = self.total_variance_and_derivs(strike, t);
                let term1 = 1.0 - (k * dw_dk) / (2.0 * w);
                let g = term1 * term1 - 0.25 * dw_dk * dw_dk * (1.0 / w + 0.25) + 0.5 * d2w_dk2;
                min_g = min_g.min(g);
                min_dw_dt = min_dw_dt.min(dw_dt);
            }
        }

        let is_arbitrage_free =
            min_g >= -1e-9 && min_dw_dt >= -1e-9 && max_c1 < 4.0 && max_c2 <= 4.0 + 1e-9;

        ArbitrageReport {
            min_g_density: min_g,
            min_dw_dt,
            max_gj_cond1: max_c1,
            max_gj_cond2: max_c2,
            is_arbitrage_free,
        }
    }

    /// Calibrate an arbitrage-free SSVI surface from market implied volatility quotes
    /// using damped Levenberg-Marquardt with analytical Gatheral-Jacquier constraints.
    pub fn calibrate(spot: f64, r: f64, q: f64, quotes: &[IvQuote]) -> Result<Self, SlvError> {
        if quotes.len() < 4 || spot <= 0.0 || !spot.is_finite() || !r.is_finite() || !q.is_finite()
        {
            return Err(SlvError::InvalidInput(
                "SSVI calibration requires >= 4 valid quotes and positive finite spot".to_string(),
            ));
        }
        for qt in quotes {
            if !qt.expiry.is_finite()
                || qt.expiry <= 0.0
                || !qt.strike.is_finite()
                || qt.strike <= 0.0
                || !qt.implied_vol.is_finite()
                || qt.implied_vol <= 0.0
            {
                return Err(SlvError::InvalidInput(
                    "All calibration quotes must have positive finite expiry, strike, implied_vol"
                        .to_string(),
                ));
            }
        }

        // Group unique sorted expiries and compute initial ATM total variance per expiry
        let mut expiries: Vec<f64> = Vec::new();
        for qt in quotes {
            if !expiries.iter().any(|&t| (t - qt.expiry).abs() < 1e-9) {
                expiries.push(qt.expiry);
            }
        }
        expiries.sort_by(f64::total_cmp);
        let n_exp = expiries.len();

        let mut init_thetas = vec![0.0; n_exp];
        for (ei, &t) in expiries.iter().enumerate() {
            let fwd = spot * ((r - q) * t).exp();
            // Find closest-to-ATM quote for expiry t
            let mut best_dist = f64::INFINITY;
            let mut best_iv = 0.2;
            for qt in quotes {
                if (qt.expiry - t).abs() < 1e-9 {
                    let dist = (qt.strike / fwd).ln().abs();
                    if dist < best_dist {
                        best_dist = dist;
                        best_iv = qt.implied_vol;
                    }
                }
            }
            init_thetas[ei] = best_iv * best_iv * t;
        }
        // Enforce strictly increasing initial thetas
        for ei in 1..n_exp {
            if init_thetas[ei] <= init_thetas[ei - 1] {
                init_thetas[ei] = init_thetas[ei - 1] * 1.05 + 1e-5;
            }
        }

        // Parameterization in unconstrained vector `u` of length `3 + n_exp`:
        // u[0] -> rho = 0.96 * tanh(u[0])
        // u[1] -> gamma = 0.02 + 0.47 / (1 + exp(-u[1]))  in (0.02, 0.49)
        // u[2] -> eta_frac = 1 / (1 + exp(-u[2])) -> eta = (1.95 / (1 + |rho|)) * eta_frac
        //   (guarantees Gatheral butterfly condition eta * (1 + |rho|) < 2!)
        // u[3..3+n_exp] -> delta_theta_i = exp(u[3+i]) so theta_i = sum_{j<=i} delta_theta_j > 0
        //   (guarantees strictly increasing ATM total variance theta_i -> calendar no-arbitrage!)
        let dim = 3 + n_exp;
        let mut u = vec![0.0; dim];
        u[0] = -0.35; // mild negative equity skew seed
        u[1] = 0.0; // gamma ~ 0.255
        u[2] = 0.0; // eta ~ half max bound
        u[3] = init_thetas[0].max(1e-5).ln();
        for ei in 1..n_exp {
            let dth = (init_thetas[ei] - init_thetas[ei - 1]).max(1e-5);
            u[3 + ei] = dth.ln();
        }

        let decode = |params: &[f64]| -> (f64, f64, f64, Vec<f64>) {
            let rho = 0.96 * params[0].clamp(-8.0, 8.0).tanh();
            let gamma = 0.02 + 0.47 / (1.0 + (-params[1].clamp(-8.0, 8.0)).exp());
            let max_eta = 1.95 / (1.0 + rho.abs());
            let eta = 0.05 + (max_eta - 0.05) / (1.0 + (-params[2].clamp(-8.0, 8.0)).exp());
            let mut thetas = Vec::with_capacity(n_exp);
            let mut acc = 0.0;
            for ei in 0..n_exp {
                acc += params[3 + ei].clamp(-14.0, 4.0).exp();
                thetas.push(acc);
            }
            (rho, eta, gamma, thetas)
        };

        let eval_residuals = |params: &[f64]| -> Vec<f64> {
            let (rho, eta, gamma, thetas) = decode(params);
            let mut res = Vec::with_capacity(quotes.len());
            for qt in quotes {
                let mut ei = 0usize;
                for (j, &ej) in expiries.iter().enumerate() {
                    if (qt.expiry - ej).abs() < 1e-9 {
                        ei = j;
                        break;
                    }
                }
                let theta = thetas[ei];
                let phi = eta * theta.powf(-gamma) * (1.0 + theta).powf(gamma - 1.0);
                let fwd = spot * ((r - q) * qt.expiry).exp();
                let k = (qt.strike / fwd).ln();
                let p = phi * k + rho;
                let w_model =
                    0.5 * theta * (1.0 + rho * phi * k + (p * p + (1.0 - rho * rho)).sqrt());
                let iv_model = (w_model / qt.expiry).max(1e-10).sqrt();
                res.push(iv_model - qt.implied_vol);
            }
            res
        };

        let loss_of = |rvec: &[f64]| -> f64 { 0.5 * rvec.iter().map(|x| x * x).sum::<f64>() };

        let mut res = eval_residuals(&u);
        let mut loss = loss_of(&res);
        let mut lambda = 1e-3;
        let n_res = res.len();

        for _iter in 0..80 {
            if loss < 1e-14 {
                break;
            }
            // Numerical Jacobian J (n_res x dim)
            let mut jac = vec![0.0; n_res * dim];
            for j in 0..dim {
                let eps = 1e-6 * (1.0 + u[j].abs());
                let mut u_p = u.clone();
                u_p[j] += eps;
                let r_p = eval_residuals(&u_p);
                for i in 0..n_res {
                    jac[i * dim + j] = (r_p[i] - res[i]) / eps;
                }
            }

            // Normal equations (J^T J + lambda * diag) delta = -J^T r
            let mut h = vec![0.0; dim * dim];
            let mut g = vec![0.0; dim];
            for j in 0..dim {
                let mut gj = 0.0;
                for i in 0..n_res {
                    gj += jac[i * dim + j] * res[i];
                }
                g[j] = -gj;
                for k in 0..=j {
                    let mut hjk = 0.0;
                    for i in 0..n_res {
                        hjk += jac[i * dim + j] * jac[i * dim + k];
                    }
                    h[j * dim + k] = hjk;
                    h[k * dim + j] = hjk;
                }
            }
            for j in 0..dim {
                let diag = h[j * dim + j].max(1e-8);
                h[j * dim + j] += lambda * diag;
            }

            if let Ok(delta) = solve_linear_system(&h, &g, dim) {
                let step_norm = delta.iter().map(|x| x * x).sum::<f64>().sqrt();
                if step_norm < 1e-10 {
                    break;
                }
                let mut u_try = vec![0.0; dim];
                for j in 0..dim {
                    u_try[j] = u[j] + delta[j].clamp(-1.5, 1.5);
                }
                let r_try = eval_residuals(&u_try);
                let l_try = loss_of(&r_try);
                if l_try < loss {
                    u = u_try;
                    res = r_try;
                    loss = l_try;
                    lambda = (lambda * 0.3).max(1e-9);
                } else {
                    lambda = (lambda * 5.0).min(1e6);
                }
            } else {
                lambda = (lambda * 10.0).min(1e6);
            }
        }

        let (rho, eta, gamma, thetas) = decode(&u);
        Self::new(spot, r, q, rho, eta, gamma, expiries, thetas)
    }
}

/// Pre-tabulated or analytical Dupire (1994) Local Volatility Surface `sigma_loc(S, t)`.
///
/// Mirrors QuantLib's `LocalVolSurface`, supporting both exact SSVI-derived Dupire extraction
/// and discrete market IV matrix Dupire extraction via cubic splines.
#[derive(Debug, Clone)]
pub struct LocalVolSurface {
    /// Initial spot price `S0`.
    pub spot: f64,
    /// Risk-free rate `r`.
    pub r: f64,
    /// Dividend yield `q`.
    pub q: f64,
    /// Grid of spot levels `S_i` (`len = ns`).
    pub spots: Vec<f64>,
    /// Grid of times `t_j` (`len = nt`).
    pub times: Vec<f64>,
    /// Flattened local volatility matrix `local_vols[j * ns + i]` (row-major by time `j`, spot `i`).
    pub local_vols: Vec<f64>,
}

impl LocalVolSurface {
    /// Build a `LocalVolSurface` by sampling an arbitrage-free `SsviSurface` over `(spots, times)`.
    pub fn from_ssvi(
        ssvi: &SsviSurface,
        n_spots: usize,
        n_times: usize,
        s_min_ratio: f64,
        s_max_ratio: f64,
        t_max: f64,
    ) -> Result<Self, SlvError> {
        if n_spots < 4
            || n_times < 2
            || s_min_ratio <= 0.0
            || s_max_ratio <= s_min_ratio
            || t_max <= 0.0
        {
            return Err(SlvError::InvalidInput(
                "Invalid grid parameters for LocalVolSurface::from_ssvi".to_string(),
            ));
        }
        let log_min = (ssvi.spot * s_min_ratio).ln();
        let log_max = (ssvi.spot * s_max_ratio).ln();
        let spots: Vec<f64> = (0..n_spots)
            .map(|i| {
                let u = (i as f64) / ((n_spots - 1) as f64);
                (log_min + u * (log_max - log_min)).exp()
            })
            .collect();
        let t_min = 1e-3_f64.min(0.25 * t_max);
        let times: Vec<f64> = (0..n_times)
            .map(|j| t_min + (t_max - t_min) * (j as f64) / ((n_times - 1) as f64))
            .collect();

        let mut local_vols = vec![0.0; n_times * n_spots];
        for (j, &t) in times.iter().enumerate() {
            for (i, &s) in spots.iter().enumerate() {
                local_vols[j * n_spots + i] = ssvi.local_vol(s, t)?;
            }
        }
        Ok(Self {
            spot: ssvi.spot,
            r: ssvi.r,
            q: ssvi.q,
            spots,
            times,
            local_vols,
        })
    }

    /// Construct a `LocalVolSurface` directly from a market implied-volatility grid `(strikes, expiries, iv_matrix)`
    /// using 1D natural cubic splines in log-strike for smooth Dupire (1994) derivatives.
    ///
    /// `iv_matrix` is row-major of shape `expiries.len() x strikes.len()`.
    pub fn from_implied_vol_grid(
        spot: f64,
        r: f64,
        q: f64,
        strikes: &[f64],
        expiries: &[f64],
        iv_matrix: &[f64],
    ) -> Result<Self, SlvError> {
        let ns = strikes.len();
        let nt = expiries.len();
        if ns < 4 || nt < 2 || iv_matrix.len() != ns * nt || spot <= 0.0 {
            return Err(SlvError::InvalidInput(
                "from_implied_vol_grid requires >= 4 strikes, >= 2 expiries, matching matrix"
                    .to_string(),
            ));
        }
        for i in 1..ns {
            if strikes[i] <= strikes[i - 1] || strikes[i - 1] <= 0.0 {
                return Err(SlvError::InvalidInput(
                    "Strikes must be strictly increasing and positive".to_string(),
                ));
            }
        }
        for j in 1..nt {
            if expiries[j] <= expiries[j - 1] || expiries[j - 1] <= 0.0 {
                return Err(SlvError::InvalidInput(
                    "Expiries must be strictly increasing and positive".to_string(),
                ));
            }
        }
        let log_strikes: Vec<f64> = strikes.iter().map(|&k| k.ln()).collect();
        let mut splines = Vec::with_capacity(nt);
        for j in 0..nt {
            let t = expiries[j];
            let w_row: Vec<f64> = (0..ns)
                .map(|i| {
                    let iv = iv_matrix[j * ns + i];
                    iv * iv * t
                })
                .collect();
            splines.push(CubicSpline1D::new(&log_strikes, &w_row)?);
        }

        let mut local_vols = vec![0.0; nt * ns];
        for j in 0..nt {
            let t = expiries[j];
            for i in 0..ns {
                let k_val = strikes[i];
                let ln_k = log_strikes[i];
                let (w, dw_dlnk, d2w_dlnk2) = splines[j].eval_with_derivs(ln_k);
                let dw_dt = if j == 0 {
                    (splines[1].eval(ln_k) - w) / (expiries[1] - t)
                } else if j == nt - 1 {
                    (w - splines[nt - 2].eval(ln_k)) / (t - expiries[nt - 2])
                } else {
                    (splines[j + 1].eval(ln_k) - splines[j - 1].eval(ln_k))
                        / (expiries[j + 1] - expiries[j - 1])
                };

                // Convert derivatives from ln(K) to log-moneyness k = ln(K/F_t):
                // Since k = ln(K) - ln(S0) - (r - q)*t,
                // dw/dk = dw/dlnK, d2w/dk2 = d2w/dlnK2, and dw/dt|_k = dw/dt|_K + (r - q) * dw/dlnK
                let fwd = spot * ((r - q) * t).exp();
                let moneyness_k = (k_val / fwd).ln();
                let dw_dt_k = (dw_dt + (r - q) * dw_dlnk).max(1e-7);
                let term1 = 1.0 - (moneyness_k * dw_dlnk) / (2.0 * w.max(1e-9));
                let g = (term1 * term1 - 0.25 * dw_dlnk * dw_dlnk * (1.0 / w.max(1e-9) + 0.25)
                    + 0.5 * d2w_dlnk2)
                    .max(1e-5);
                local_vols[j * ns + i] = (dw_dt_k / g).clamp(1e-6, 9.0).sqrt();
            }
        }
        Ok(Self {
            spot,
            r,
            q,
            spots: strikes.to_vec(),
            times: expiries.to_vec(),
            local_vols,
        })
    }

    /// Construct a flat local volatility surface (used for Black-Scholes analytical parity checks).
    pub fn constant(spot: f64, r: f64, q: f64, vol: f64, t_max: f64) -> Result<Self, SlvError> {
        if spot <= 0.0 || vol <= 0.0 || t_max <= 0.0 {
            return Err(SlvError::InvalidInput(
                "Constant LocalVolSurface requires positive spot, vol, t_max".to_string(),
            ));
        }
        let spots = vec![spot * 0.2, spot * 0.6, spot, spot * 1.5, spot * 3.0];
        let times = vec![0.0, t_max];
        let local_vols = vec![vol; spots.len() * times.len()];
        Ok(Self {
            spot,
            r,
            q,
            spots,
            times,
            local_vols,
        })
    }

    /// Evaluate `sigma_loc(spot, t)` via fast bilinear interpolation with flat boundary clamping.
    #[inline]
    pub fn eval(&self, s: f64, t: f64) -> f64 {
        let ns = self.spots.len();
        let nt = self.times.len();
        let s_clamped = s.clamp(self.spots[0], self.spots[ns - 1]);
        let t_clamped = t.clamp(self.times[0], self.times[nt - 1]);

        let i0 = match self.spots.binary_search_by(|p| p.total_cmp(&s_clamped)) {
            Ok(idx) => idx.min(ns - 2),
            Err(idx) => idx.saturating_sub(1).min(ns - 2),
        };
        let j0 = match self.times.binary_search_by(|p| p.total_cmp(&t_clamped)) {
            Ok(idx) => idx.min(nt - 2),
            Err(idx) => idx.saturating_sub(1).min(nt - 2),
        };

        let ds = self.spots[i0 + 1] - self.spots[i0];
        let dt = self.times[j0 + 1] - self.times[j0];
        let wx = if ds > 0.0 {
            (s_clamped - self.spots[i0]) / ds
        } else {
            0.0
        };
        let wt = if dt > 0.0 {
            (t_clamped - self.times[j0]) / dt
        } else {
            0.0
        };

        let v00 = self.local_vols[j0 * ns + i0];
        let v10 = self.local_vols[j0 * ns + i0 + 1];
        let v01 = self.local_vols[(j0 + 1) * ns + i0];
        let v11 = self.local_vols[(j0 + 1) * ns + i0 + 1];

        let v0 = v00 + wx * (v10 - v00);
        let v1 = v01 + wx * (v11 - v01);
        v0 + wt * (v1 - v0)
    }
}
