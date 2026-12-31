//! Arbitrage-free SSVI implied volatility surface (Gatheral & Jacquier 2014)
//! and exact Dupire (1994) local volatility surface extraction (`LocalVolSurface`).

use crate::error::SlvError;
use crate::math::{pivoted_qr, CubicSpline1D};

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

/// Arbitrage diagnostics report for a calibrated SSVI surface.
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

    /// Monotone C1 interpolation of `theta(t)` and `dtheta/dt`
    /// using harmonic slopes and cubic Hermite interpolation through `(0, 0)` and `(T_i, theta_i)`.
    pub fn theta_and_deriv(&self, t: f64) -> (f64, f64) {
        let t_clamped = t.max(0.0);
        let n = self.expiries.len();
        let secant = |j: usize| {
            if j == 0 {
                self.thetas[0] / self.expiries[0]
            } else {
                (self.thetas[j] - self.thetas[j - 1]) / (self.expiries[j] - self.expiries[j - 1])
            }
        };
        let slope = |j: usize| {
            if j + 1 == n {
                secant(j)
            } else {
                2.0 / (1.0 / secant(j) + 1.0 / secant(j + 1))
            }
        };
        if t_clamped >= self.expiries[n - 1] {
            let d = secant(n - 1);
            return (
                self.thetas[n - 1] + d * (t_clamped - self.expiries[n - 1]),
                d,
            );
        }
        let right = self.expiries.partition_point(|x| *x < t_clamped);
        let (t0, y0, d0) = if right == 0 {
            (0.0, 0.0, secant(0))
        } else {
            (
                self.expiries[right - 1],
                self.thetas[right - 1],
                slope(right - 1),
            )
        };
        let h = self.expiries[right] - t0;
        let u = (t_clamped - t0) / h;
        let y1 = self.thetas[right];
        let m0 = d0 * h;
        let m1 = slope(right) * h;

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
        (theta, dtheta_dt)
    }

    /// Power-law `phi(theta) = eta * theta^(-gamma) * (1 + theta)^(gamma - 1)` and `d(phi)/d(theta)`.
    #[inline]
    pub fn phi_and_deriv(&self, theta: f64) -> (f64, f64) {
        let th = theta;
        let one_plus = 1.0 + th;
        let phi = self.eta * th.powf(-self.gamma) * one_plus.powf(self.gamma - 1.0);
        let dphi_dtheta = phi * (-self.gamma / th + (self.gamma - 1.0) / one_plus);
        (phi, dphi_dtheta)
    }

    /// Total implied variance `w(k, t)` plus partial derivatives `(w, dw_dk, d2w_dk2, dw_dt)`.
    pub fn total_variance_and_derivs(&self, strike: f64, t: f64) -> (f64, f64, f64, f64) {
        let (theta, dtheta_dt) = self.theta_and_deriv(t);
        let (phi, dphi_dtheta) = self.phi_and_deriv(theta);
        let fwd = self.forward(t);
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

        (w, dw_dk, d2w_dk2, dw_dt_fixed_k)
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
        let fwd = self.forward(t);
        let k = (strike / fwd).ln();
        let (w, dw_dk, d2w_dk2, dw_dt) = self.total_variance_and_derivs(strike, t);

        let term1 = 1.0 - (k * dw_dk) / (2.0 * w);
        let g = term1 * term1 - 0.25 * dw_dk * dw_dk * (1.0 / w + 0.25) + 0.5 * d2w_dk2;

        if !g.is_finite() || g <= 0.0 || dw_dt <= 0.0 || !(dw_dt / g).is_finite() {
            return Err(SlvError::NumericalError(format!(
                "Dupire local variance invalid at K={strike}, t={t}: g={g}, dw_dt={dw_dt}"
            )));
        }
        let local_var = dw_dt / g;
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
            let t = t_max * (it + 1) as f64 / nt as f64;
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
                if !g.is_finite() || !dw_dt.is_finite() {
                    min_g = f64::NEG_INFINITY;
                }
                min_g = min_g.min(g);
                min_dw_dt = min_dw_dt.min(dw_dt);
            }
        }

        // Supremum of theta*phi^2 occurs at theta=1-2*gamma (limit at zero for gamma=1/2).
        let x = 1.0 - 2.0 * self.gamma;
        let scale = if x == 0.0 {
            1.0
        } else {
            x.powf(x) / (1.0 + x).powf(1.0 + x)
        };
        max_c1 = max_c1.max(self.eta * (1.0 + self.rho.abs()));
        max_c2 = max_c2.max(self.eta * self.eta * (1.0 + self.rho.abs()) * scale);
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
        let mut expiries: Vec<_> = quotes.iter().map(|qt| qt.expiry).collect();
        expiries.sort_by(f64::total_cmp);
        expiries.dedup();
        let n_exp = expiries.len();

        let mut points = Vec::with_capacity(quotes.len());
        for qt in quotes {
            let ei = expiries.partition_point(|t| *t < qt.expiry);
            let k = (qt.strike / spot).ln() - (r - q) * qt.expiry;
            points.push((ei, k));
        }
        let mut unique = points.clone();
        unique.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        unique.dedup();
        let free_gamma = n_exp > 1;
        let dim = n_exp + 2 + usize::from(free_gamma);
        if unique.len() < dim {
            return Err(SlvError::CalibrationFailed(
                "Insufficient distinct expiry-strike pairs".into(),
            ));
        }
        let mut init_thetas = vec![0.0; n_exp];
        let mut distance = vec![f64::INFINITY; n_exp];
        for (&(i, k), qt) in points.iter().zip(quotes) {
            if !k.is_finite() {
                return Err(SlvError::InvalidInput("Nonfinite log-moneyness".into()));
            }
            if k.abs() < distance[i] {
                distance[i] = k.abs();
                init_thetas[i] = qt.implied_vol * qt.implied_vol * qt.expiry;
            }
        }
        // Enforce strictly increasing initial thetas
        for ei in 1..n_exp {
            if init_thetas[ei] <= init_thetas[ei - 1] {
                init_thetas[ei] = init_thetas[ei - 1] * 1.05 + 1e-5;
            }
        }

        // One expiry identifies phi but cannot separately identify eta and gamma.
        // Fit rho, eta, optional gamma and positive forward variance increments.
        let offset = dim - n_exp;
        let mut u = vec![0.0; dim];
        u[0] = -0.35; // mild negative equity skew seed
        u[offset] = init_thetas[0].max(1e-5).ln();
        for ei in 1..n_exp {
            let dth = (init_thetas[ei] - init_thetas[ei - 1]).max(1e-5);
            u[offset + ei] = dth.ln();
        }

        let decode = |params: &[f64]| -> (f64, f64, f64, Vec<f64>) {
            let rho = 0.96 * params[0].clamp(-8.0, 8.0).tanh();
            let gamma = if free_gamma {
                0.02 + 0.47 / (1.0 + (-params[2].clamp(-8.0, 8.0)).exp())
            } else {
                0.5
            };
            let max_eta = 1.95 / (1.0 + rho.abs());
            let eta = 0.05 + (max_eta - 0.05) / (1.0 + (-params[1].clamp(-8.0, 8.0)).exp());
            let mut thetas = Vec::with_capacity(n_exp);
            let mut acc = 0.0;
            for ei in 0..n_exp {
                acc += params[offset + ei].clamp(-14.0, 4.0).exp();
                thetas.push(acc);
            }
            (rho, eta, gamma, thetas)
        };

        // Differentiate the constrained parameters, including the rho-dependent
        // upper bound on eta. Each quote depends only on increments through its expiry.
        let evaluate = |params: &[f64], res: &mut [f64], mut jac: Option<&mut [f64]>| {
            let (rho, eta, gamma, thetas) = decode(params);
            let eta_cap = 1.95 / (1.0 + rho.abs());
            let frac = (eta - 0.05) / (eta_cap - 0.05);
            let deta_drho = -rho.signum() * frac * eta_cap / (1.0 + rho.abs());
            let deta = (eta - 0.05) * (1.0 - frac);
            let drho = 0.96 * (1.0 - (rho / 0.96).powi(2));
            let dgamma = (gamma - 0.02) * (0.49 - gamma) / 0.47;
            let phis: Vec<_> = thetas
                .iter()
                .map(|th| eta * th.powf(-gamma) * (1.0 + th).powf(gamma - 1.0))
                .collect();
            for (i, (qt, &(ei, k))) in quotes.iter().zip(&points).enumerate() {
                let theta = thetas[ei];
                let phi = phis[ei];
                let z = phi * k;
                let root = ((z + rho).powi(2) + 1.0 - rho * rho).sqrt();
                let base = 0.5 * (1.0 + rho * z + root);
                let iv = (theta * base / qt.expiry).sqrt();
                res[i] = iv - qt.implied_vol;
                if let Some(matrix) = jac.as_deref_mut() {
                    let row = &mut matrix[i * dim..(i + 1) * dim];
                    let scale = 0.5 / (iv * qt.expiry);
                    let log_phi = scale * 0.5 * theta * z * (rho + (z + rho) / root);
                    let iv_rho = scale * 0.5 * theta * z * (1.0 + 1.0 / root);
                    row[0] = (iv_rho + log_phi * deta_drho / eta) * drho;
                    row[1] = log_phi * deta / eta;
                    if free_gamma {
                        row[2] = log_phi * ((1.0 + theta) / theta).ln() * dgamma;
                    }
                    let iv_theta =
                        scale * base + log_phi * (-gamma / theta + (gamma - 1.0) / (1.0 + theta));
                    for j in 0..=ei {
                        let increment = if j == 0 {
                            thetas[0]
                        } else {
                            thetas[j] - thetas[j - 1]
                        };
                        row[offset + j] = iv_theta * increment;
                    }
                }
            }
            0.5 * res.iter().map(|v| v * v).sum::<f64>()
        };
        let n_res = quotes.len();
        let mut res = vec![0.0; n_res];
        let mut trial = u.clone();
        let mut lambda = 1e-3_f64;
        let mut converged = false;
        for _ in 0..80 {
            let mut jac = vec![0.0; (n_res + dim) * dim];
            let loss = evaluate(&u, &mut res, Some(&mut jac));
            if loss < 1e-14 {
                converged = true;
                break;
            }
            // Augment the Jacobian with diagonal damping, avoiding J^T J.
            let mut rhs: Vec<_> = res.iter().map(|x| -x).collect();
            rhs.resize(n_res + dim, 0.0);
            for j in 0..dim {
                let norm2 = (0..n_res).map(|i| jac[i * dim + j].powi(2)).sum::<f64>();
                jac[(n_res + j) * dim + j] = (lambda * norm2.max(1e-8)).sqrt();
            }
            let delta = pivoted_qr(jac, rhs, dim)?;
            for j in 0..dim {
                let (lo, hi) = if j < offset {
                    (-8.0, 8.0)
                } else {
                    (-14.0, 4.0)
                };
                trial[j] = (u[j] + delta[j].clamp(-1.5, 1.5)).clamp(lo, hi);
            }
            let next = evaluate(&trial, &mut res, None);
            if next <= loss {
                u.copy_from_slice(&trial);
                if loss - next <= 1e-12 * loss {
                    converged = true;
                    break;
                }
                lambda = (lambda * 0.3).max(1e-9);
            } else {
                lambda = (lambda * 5.0).min(1e6);
            }
        }
        if !converged || res.iter().any(|x| !x.is_finite()) {
            return Err(SlvError::CalibrationFailed(
                "SSVI iteration limit reached".into(),
            ));
        }
        let (rho, eta, gamma, thetas) = decode(&u);
        let surface = Self::new(spot, r, q, rho, eta, gamma, expiries, thetas)?;
        if !surface.check_arbitrage().is_arbitrage_free {
            return Err(SlvError::CalibrationFailed("Invalid SSVI fit".into()));
        }
        Ok(surface)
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
        if [s_min_ratio, s_max_ratio, t_max]
            .iter()
            .any(|x| !x.is_finite())
            || n_spots < 4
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
        if [spot, r, q].iter().any(|x| !x.is_finite())
            || strikes
                .iter()
                .chain(expiries)
                .chain(iv_matrix)
                .any(|x| !x.is_finite() || *x <= 0.0)
            || ns < 4
            || nt < 2
            || iv_matrix.len() != ns * nt
            || spot <= 0.0
        {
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
                    let left = t - expiries[j - 1];
                    let right = expiries[j + 1] - t;
                    let prev = (w - splines[j - 1].eval(ln_k)) / left;
                    let next = (splines[j + 1].eval(ln_k) - w) / right;
                    (right * prev + left * next) / (left + right)
                };

                // Convert derivatives from ln(K) to log-moneyness k = ln(K/F_t):
                // Since k = ln(K) - ln(S0) - (r - q)*t,
                // dw/dk = dw/dlnK, d2w/dk2 = d2w/dlnK2, and dw/dt|_k = dw/dt|_K + (r - q) * dw/dlnK
                let fwd = spot * ((r - q) * t).exp();
                let moneyness_k = (k_val / fwd).ln();
                let dw_dt_k = dw_dt + (r - q) * dw_dlnk;
                let term1 = 1.0 - moneyness_k * dw_dlnk / (2.0 * w);
                let g =
                    term1 * term1 - 0.25 * dw_dlnk * dw_dlnk * (1.0 / w + 0.25) + 0.5 * d2w_dlnk2;
                if g <= 0.0 || dw_dt_k <= 0.0 || !g.is_finite() || !(dw_dt_k / g).is_finite() {
                    return Err(SlvError::NumericalError(format!(
                        "Invalid Dupire density or calendar slope at K={k_val}, t={t}"
                    )));
                }
                local_vols[j * ns + i] = (dw_dt_k / g).sqrt();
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
        if [spot, r, q, vol, t_max].iter().any(|x| !x.is_finite())
            || spot <= 0.0
            || vol <= 0.0
            || t_max <= 0.0
        {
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
