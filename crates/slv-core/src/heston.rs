//! Heston stochastic volatility model, Albrecher "Little Heston Trap" characteristic function,
//! Fang-Oosterlee COS & Carr-Madan radix-2 FFT European option pricers, and `HestonSLVProcess`.

use crate::error::SlvError;
use crate::math::{norm_cdf, Complex64, CubicSpline1D, OptionType};
use std::f64::consts::PI;

/// Heston stochastic volatility parameters:
/// `dS_t = (r - q) S_t dt + L(S_t, t) sqrt(v_t) S_t dW_1`
/// `dv_t = kappa (theta - v_t) dt + xi sqrt(v_t) dW_2`, `d<W_1, W_2>_t = rho dt`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HestonParams {
    /// Initial spot price `S0 > 0`.
    pub spot: f64,
    /// Continuously compounded risk-free rate `r`.
    pub r: f64,
    /// Continuous dividend yield `q`.
    pub q: f64,
    /// Initial instantaneous variance `v0 > 0`.
    pub v0: f64,
    /// Mean-reversion speed `kappa > 0`.
    pub kappa: f64,
    /// Long-run variance `theta > 0`.
    pub theta: f64,
    /// Volatility of variance `xi >= 0`.
    pub xi: f64,
    /// Spot-variance Brownian correlation `rho in (-1, 1)`.
    pub rho: f64,
}

impl HestonParams {
    /// Validate and construct `HestonParams`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        spot: f64,
        r: f64,
        q: f64,
        v0: f64,
        kappa: f64,
        theta: f64,
        xi: f64,
        rho: f64,
    ) -> Result<Self, SlvError> {
        if !spot.is_finite()
            || !r.is_finite()
            || !q.is_finite()
            || !v0.is_finite()
            || !kappa.is_finite()
            || !theta.is_finite()
            || !xi.is_finite()
            || !rho.is_finite()
        {
            return Err(SlvError::InvalidInput(
                "Heston parameters must all be finite".to_string(),
            ));
        }
        if spot <= 0.0 || v0 <= 0.0 || kappa <= 0.0 || theta <= 0.0 || xi < 0.0 {
            return Err(SlvError::InvalidInput(
                "Heston spot, v0, kappa, theta must be > 0 and xi >= 0".to_string(),
            ));
        }
        if rho.abs() >= 1.0 {
            return Err(SlvError::InvalidInput(format!(
                "Heston rho must lie in (-1, 1), got {rho}"
            )));
        }
        Ok(Self {
            spot,
            r,
            q,
            v0,
            kappa,
            theta,
            xi,
            rho,
        })
    }

    /// Feller ratio `2 * kappa * theta / xi^2` (`>= 1.0` means variance stays strictly positive).
    #[inline]
    pub fn feller_ratio(&self) -> f64 {
        if self.xi == 0.0 {
            return f64::INFINITY;
        }
        (2.0 * self.kappa * self.theta) / (self.xi * self.xi)
    }

    /// Albrecher et al. (2007) "Little Heston Trap" characteristic function `E[exp(i * u * ln(S_T / S_0))]`.
    pub fn char_fn_log_return(&self, u: Complex64, t: f64) -> Complex64 {
        if self.xi < 1e-12 {
            // Deterministic Heston variance integral limit
            let int_v = self.theta * t
                + (self.v0 - self.theta) * (1.0 - (-self.kappa * t).exp()) / self.kappa;
            let iu = Complex64::I.mul(u);
            let mean = Complex64::new(self.r - self.q, 0.0).scale(t);
            let var_term = u.mul(u).add(iu).scale(-0.5 * int_v);
            return iu.mul(mean).add(var_term).exp();
        }
        let xi2 = self.xi * self.xi;
        let iu = Complex64::I.mul(u);
        let rs_iu = iu.scale(self.rho * self.xi);
        let kappa_minus = Complex64::new(self.kappa, 0.0).sub(rs_iu);

        let d = kappa_minus
            .mul(kappa_minus)
            .add(u.mul(u).add(iu).scale(xi2))
            .sqrt();

        // Albrecher branch choice: use g_minus = (kappa_minus - d) / (kappa_minus + d) so Re(d) >= 0 -> exp(-d*t) decays!
        let num = kappa_minus.sub(d);
        let den = kappa_minus.add(d);
        let g = num.div(den);

        let exp_dt = d.scale(-t).exp();
        let one_minus_g_exp = Complex64::ONE.sub(g.mul(exp_dt));
        let one_minus_g = Complex64::ONE.sub(g);

        let c_term = Complex64::new(self.r - self.q, 0.0).mul(iu).scale(t).add(
            num.scale(t)
                .sub(one_minus_g_exp.div(one_minus_g).ln().scale(2.0))
                .scale(self.kappa * self.theta / xi2),
        );
        let d_term = num
            .div(Complex64::new(xi2, 0.0))
            .mul(Complex64::ONE.sub(exp_dt).div(one_minus_g_exp));

        c_term.add(d_term.scale(self.v0)).exp()
    }

    /// Cumulants `(c1, c2, c4_approx)` of `ln(S_T / K)` for Fang-Oosterlee COS truncation interval.
    fn log_cumulants(&self, strike: f64, t: f64) -> (f64, f64) {
        let ek = (-self.kappa * t).exp();
        let e2k = ek * ek;
        let k = self.kappa;
        let k2 = k * k;
        let k3 = k2 * k;
        let th = self.theta;
        let xi = self.xi;
        let xi2 = xi * xi;
        let rho = self.rho;
        let v0 = self.v0;

        let mean_v = th + (v0 - th) * (1.0 - ek) / k;
        let c1 = (self.spot / strike).ln() + (self.r - self.q) * t - 0.5 * mean_v * t;

        // Exact Heston variance of log-return `c2`:
        let term1 = xi * t * k * ek * (v0 - th) * (8.0 * k * rho - 4.0 * xi);
        let term2 = k * rho * xi * (1.0 - ek) * (16.0 * th - 8.0 * v0);
        let term3 = 2.0 * th * k * t * (-4.0 * k * rho * xi + xi2 + 4.0 * k2);
        let term4 = xi2 * ((th - 2.0 * v0) * e2k + th * (6.0 * ek - 7.0) + 2.0 * v0);
        let term5 = 8.0 * k2 * (v0 - th) * (1.0 - ek);
        let c2 = ((term1 + term2 + term3 + term4 + term5) / (8.0 * k3)).max(1e-8);
        (c1, c2)
    }

    /// Semi-analytical Heston European option price via Fang-Oosterlee (2008) COS method (`N = 256`, `L = 12`).
    pub fn price_cos(&self, strike: f64, t: f64, opt_type: OptionType) -> Result<f64, SlvError> {
        if strike <= 0.0 || t < 0.0 || !strike.is_finite() || !t.is_finite() {
            return Err(SlvError::InvalidInput(
                "Heston COS requires positive finite strike and non-negative t".to_string(),
            ));
        }
        let df_r = (-self.r * t).exp();
        let df_q = (-self.q * t).exp();
        if t == 0.0 {
            return Ok(match opt_type {
                OptionType::Call => (self.spot - strike).max(0.0),
                OptionType::Put => (strike - self.spot).max(0.0),
            });
        }

        let (c1, c2) = self.log_cumulants(strike, t);
        let width = 12.0 * (c2 + 0.02 * t + 1e-4).sqrt();
        let a = c1 - width;
        let b = c1 + width;
        let bma = b - a;
        let x0 = (self.spot / strike).ln();

        // Always compute Call via COS or Put via COS directly (use put-call parity for OTM stability)
        let n_terms = 256usize;
        let mut sum = 0.0;
        for k_idx in 0..n_terms {
            let k_f = k_idx as f64;
            let u = k_f * PI / bma;

            // Cosine expansion coefficients of Call payoff on [0, b] (assuming a < 0 < b):
            let chi_k = {
                let c = 0.0_f64.max(a);
                let d = b;
                if d <= c {
                    0.0
                } else {
                    let arg_d = k_f * PI * (d - a) / bma;
                    let arg_c = k_f * PI * (c - a) / bma;
                    let denom = 1.0 + u * u;
                    let term_d = d.exp() * (arg_d.cos() + u * arg_d.sin());
                    let term_c = c.exp() * (arg_c.cos() + u * arg_c.sin());
                    (term_d - term_c) / denom
                }
            };
            let psi_k = {
                let c = 0.0_f64.max(a);
                let d = b;
                if d <= c {
                    0.0
                } else if k_idx == 0 {
                    d - c
                } else {
                    let arg_d = k_f * PI * (d - a) / bma;
                    let arg_c = k_f * PI * (c - a) / bma;
                    (arg_d.sin() - arg_c.sin()) / u
                }
            };
            let v_k = (2.0 / bma) * (chi_k - psi_k);

            // char_fn of ln(S_T / K) = char_fn_log_return(u) * exp(i * u * ln(S_0 / K))
            let cf = self
                .char_fn_log_return(Complex64::new(u, 0.0), t)
                .mul(Complex64::new(0.0, u * x0).exp())
                .mul(Complex64::new(0.0, -u * a).exp());
            let weight = if k_idx == 0 { 0.5 } else { 1.0 };
            sum += weight * cf.re * v_k;
        }

        let call_price = (strike * df_r * sum).max(0.0);
        match opt_type {
            OptionType::Call => Ok(call_price),
            OptionType::Put => Ok((call_price - self.spot * df_q + strike * df_r).max(0.0)),
        }
    }

    /// Carr-Madan (1999) radix-2 FFT Heston European Call pricer across `n_fft` (power of 2) log-strikes.
    /// Returns `(strikes, call_prices)`.
    pub fn price_fft_calls(
        &self,
        t: f64,
        n_fft: usize,
        eta: f64,
        alpha: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), SlvError> {
        if !n_fft.is_power_of_two() || n_fft < 64 || t <= 0.0 || eta <= 0.0 || alpha <= 0.0 {
            return Err(SlvError::InvalidInput(
                "Heston FFT requires power-of-two n_fft >= 64 and positive t, eta, alpha"
                    .to_string(),
            ));
        }
        let lambda = 2.0 * PI / (n_fft as f64 * eta);
        let b_lim = 0.5 * (n_fft as f64) * lambda;
        let df_r = (-self.r * t).exp();

        // Carr-Madan in log-moneyness `k = ln(K / S0)`:
        let mut buf = Vec::with_capacity(n_fft);
        for j in 0..n_fft {
            let vj = j as f64 * eta;
            let u = Complex64::new(vj, -(alpha + 1.0));
            let cf = self.char_fn_log_return(u, t);
            let denom = Complex64::new(alpha * alpha + alpha - vj * vj, (2.0 * alpha + 1.0) * vj);
            let psi = cf.scale(df_r).div(denom);
            let w_simp = if j == 0 {
                1.0 / 3.0
            } else if j % 2 == 1 {
                4.0 / 3.0
            } else {
                2.0 / 3.0
            };
            let phase = Complex64::new(0.0, b_lim * vj).exp();
            buf.push(psi.mul(phase).scale(eta * w_simp));
        }

        radix2_fft_inplace(&mut buf, false)?;

        let mut strikes = Vec::with_capacity(n_fft);
        let mut prices = Vec::with_capacity(n_fft);
        for (k_idx, b_val) in buf.iter().enumerate() {
            let k_log = -b_lim + (k_idx as f64) * lambda;
            strikes.push(self.spot * k_log.exp());
            prices.push((self.spot * (-alpha * k_log).exp() / PI * b_val.re).max(0.0));
        }
        Ok((strikes, prices))
    }

    /// Evaluate Carr-Madan FFT European option prices at arbitrary strikes via cubic spline in log-strike.
    pub fn price_fft_at_strikes(
        &self,
        t: f64,
        target_strikes: &[f64],
        opt_type: OptionType,
    ) -> Result<Vec<f64>, SlvError> {
        let (fft_k, fft_c) = self.price_fft_calls(t, 8192, 0.25, 1.5)?;
        // Extract central well-behaved log-strike window [-2.5, 2.5] for spline interpolation
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for (&k, &c) in fft_k.iter().zip(fft_c.iter()) {
            let lk = (k / self.spot).ln();
            if (-2.5..=2.5).contains(&lk) && c.is_finite() {
                xs.push(k.ln());
                ys.push(c);
            }
        }
        let sp = CubicSpline1D::new(&xs, &ys)?;
        let df_r = (-self.r * t).exp();
        let df_q = (-self.q * t).exp();
        let mut out = Vec::with_capacity(target_strikes.len());
        for &k in target_strikes {
            let c = sp.eval(k.ln()).max(0.0);
            out.push(match opt_type {
                OptionType::Call => c,
                OptionType::Put => (c - self.spot * df_q + k * df_r).max(0.0),
            });
        }
        Ok(out)
    }
}

/// Pure-Rust iterative Cooley-Tukey radix-2 FFT (`inverse = false` -> `exp(-i 2pi k n / N)`).
pub fn radix2_fft_inplace(data: &mut [Complex64], inverse: bool) -> Result<(), SlvError> {
    let n = data.len();
    if !n.is_power_of_two() {
        return Err(SlvError::InvalidInput(
            "radix2_fft_inplace requires power-of-two length".to_string(),
        ));
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            data.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let ang = sign * 2.0 * PI / (len as f64);
        let wlen = Complex64::new(ang.cos(), ang.sin());
        let half = len >> 1;
        let mut i = 0usize;
        while i < n {
            let mut w = Complex64::ONE;
            for k in 0..half {
                let u = data[i + k];
                let v = data[i + k + half].mul(w);
                data[i + k] = u.add(v);
                data[i + k + half] = u.sub(v);
                w = w.mul(wlen);
            }
            i += len;
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / (n as f64);
        for c in data.iter_mut() {
            *c = c.scale(inv_n);
        }
    }
    Ok(())
}

/// Calibrated 2D leverage function `L(S, t)` on `(spots, times)` grid.
#[derive(Debug, Clone)]
pub struct LeverageSurface {
    /// Sorted spot grid `S_i`.
    pub spots: Vec<f64>,
    /// Sorted time grid `t_j`.
    pub times: Vec<f64>,
    /// Row-major leverage values `values[j * spots.len() + i]`.
    pub values: Vec<f64>,
}

impl LeverageSurface {
    /// Construct a constant unit leverage `L(S, t) = 1.0` (pure Heston limit).
    pub fn unity(spot: f64, t_max: f64) -> Result<Self, SlvError> {
        if spot <= 0.0 || t_max <= 0.0 {
            return Err(SlvError::InvalidInput(
                "LeverageSurface::unity requires positive spot and t_max".to_string(),
            ));
        }
        Ok(Self {
            spots: vec![spot * 0.1, spot, spot * 4.0],
            times: vec![0.0, t_max],
            values: vec![1.0; 6],
        })
    }

    /// Bilinear interpolation of `L(S, t)` with flat boundary clamping.
    #[inline]
    pub fn eval(&self, s: f64, t: f64) -> f64 {
        self.eval_with_slope(s, t).0
    }

    #[inline]
    pub(crate) fn eval_with_slope(&self, s: f64, t: f64) -> (f64, f64) {
        let ns = self.spots.len();
        let nt = self.times.len();
        let s_clamped = s.clamp(self.spots[0], self.spots[ns - 1]);
        let t_clamped = t.clamp(self.times[0], self.times[nt - 1]);

        let i0 = if ns <= 16 {
            let mut idx = 0usize;
            while idx + 2 < ns && self.spots[idx + 1] <= s_clamped {
                idx += 1;
            }
            idx
        } else {
            match self.spots.binary_search_by(|p| p.total_cmp(&s_clamped)) {
                Ok(idx) => idx.min(ns - 2),
                Err(idx) => idx.saturating_sub(1).min(ns - 2),
            }
        };
        let j0 = if nt <= 16 {
            let mut idx = 0usize;
            while idx + 2 < nt && self.times[idx + 1] <= t_clamped {
                idx += 1;
            }
            idx
        } else {
            match self.times.binary_search_by(|p| p.total_cmp(&t_clamped)) {
                Ok(idx) => idx.min(nt - 2),
                Err(idx) => idx.saturating_sub(1).min(nt - 2),
            }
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

        let v00 = self.values[j0 * ns + i0];
        let v10 = self.values[j0 * ns + i0 + 1];
        let v01 = self.values[(j0 + 1) * ns + i0];
        let v11 = self.values[(j0 + 1) * ns + i0 + 1];

        let v0 = v00 + wx * (v10 - v00);
        let v1 = v01 + wx * (v11 - v01);
        let slope = if s == s_clamped {
            ((1.0 - wt) * (v10 - v00) + wt * (v11 - v01)) / ds
        } else {
            0.0
        };
        (v0 + wt * (v1 - v0), slope)
    }
}

/// Complete `HestonSLVProcess` pairing `HestonParams` (with optional mixing factor `eta in [0, 1]`)
/// and calibrated `LeverageSurface`.
#[derive(Debug, Clone)]
pub struct HestonSLVProcess {
    /// Underlying Heston stochastic volatility parameters (`xi_eff = mixing * xi`).
    pub heston: HestonParams,
    /// Calibrated leverage surface `L(S, t)`.
    pub leverage: LeverageSurface,
    /// Mixing factor in `[0, 1]` (`0` = pure Local Vol, `1` = full Heston vol-of-vol).
    pub mixing: f64,
}

impl HestonSLVProcess {
    /// Create a `HestonSLVProcess` with given Heston params, leverage surface, and mixing weight.
    pub fn new(
        heston: HestonParams,
        leverage: LeverageSurface,
        mixing: f64,
    ) -> Result<Self, SlvError> {
        if !mixing.is_finite() || !(0.0..=1.0).contains(&mixing) {
            return Err(SlvError::InvalidInput(
                "SLV mixing factor must lie in [0, 1]".to_string(),
            ));
        }
        let ns = leverage.spots.len();
        let nt = leverage.times.len();
        if ns < 2
            || nt < 2
            || ns.checked_mul(nt) != Some(leverage.values.len())
            || leverage
                .spots
                .iter()
                .chain(&leverage.values)
                .any(|x| !x.is_finite() || *x <= 0.0)
            || leverage.times.iter().any(|x| !x.is_finite() || *x < 0.0)
            || leverage
                .spots
                .windows(2)
                .chain(leverage.times.windows(2))
                .any(|w| w[1] <= w[0])
        {
            return Err(SlvError::InvalidInput("Invalid leverage grid".into()));
        }
        let mut h = heston;
        h.xi *= mixing;
        Ok(Self {
            heston: h,
            leverage,
            mixing,
        })
    }
}

/// Precomputed step-invariant constants for Andersen (2008) QE discretization at fixed `(HestonParams, dt)`.
#[derive(Debug, Clone, Copy)]
pub struct QeStepConsts {
    /// `exp(-kappa * dt)`.
    pub ek: f64,
    /// `theta * (1 - ek)`.
    pub theta_one_minus_ek: f64,
    /// `xi^2 * ek * (1 - ek) / kappa`.
    pub s2_v_coeff: f64,
    /// `theta * xi^2 * (1 - ek)^2 / (2 * kappa)`.
    pub s2_c_coeff: f64,
    /// `(1 - rho^2)`.
    pub one_minus_rho2: f64,
    /// `rho / xi`.
    pub rho_over_xi: f64,
    /// `0.5 * kappa * dt - 1.0`.
    pub f1_lin: f64,
    /// `0.5 * kappa * dt + 1.0`.
    pub f2_lin: f64,
    /// `kappa * theta * dt`.
    pub kappa_theta_dt: f64,
    /// `dt`.
    pub dt: f64,
    /// `sqrt(dt)`.
    pub sqrt_dt: f64,
    /// `(r - q) * dt`.
    pub rq_dt: f64,
    /// `xi < 1e-10`.
    pub deterministic_v: bool,
    /// `kappa`.
    pub kappa: f64,
    /// `theta`.
    pub theta: f64,
    /// `rho`.
    pub rho: f64,
}

impl QeStepConsts {
    /// Precompute step-invariant QE constants for `(h, dt)`.
    #[inline]
    pub fn new(h: &HestonParams, dt: f64) -> Self {
        let ek = (-h.kappa * dt).exp();
        let one_m = 1.0 - ek;
        let xi2 = h.xi * h.xi;
        let deterministic_v = h.xi < 1e-10;
        Self {
            ek,
            theta_one_minus_ek: h.theta * one_m,
            s2_v_coeff: xi2 * ek * one_m / h.kappa,
            s2_c_coeff: h.theta * xi2 * one_m * one_m / (2.0 * h.kappa),
            one_minus_rho2: 1.0 - h.rho * h.rho,
            rho_over_xi: if deterministic_v { 0.0 } else { h.rho / h.xi },
            f1_lin: 0.5 * h.kappa * dt - 1.0,
            f2_lin: 0.5 * h.kappa * dt + 1.0,
            kappa_theta_dt: h.kappa * h.theta * dt,
            dt,
            sqrt_dt: dt.sqrt(),
            rq_dt: (h.r - h.q) * dt,
            deterministic_v,
            kappa: h.kappa,
            theta: h.theta,
            rho: h.rho,
        }
    }

    /// Execute one Andersen (2008) QE step with precomputed constants and local leverage `lev`.
    #[inline]
    pub fn step(&self, v_old: f64, lev: f64, z_v: f64, z_perp: f64) -> (f64, f64, f64, f64) {
        let v_pos = v_old.max(0.0);
        if self.deterministic_v {
            let v_next = self.theta_one_minus_ek + v_pos * self.ek;
            let v_avg = 0.5 * (v_pos + v_next).max(0.0);
            let sig = lev * v_avg.sqrt();
            let z_s = self.rho * z_v + self.one_minus_rho2.sqrt() * z_perp;
            return (
                v_next,
                self.rq_dt,
                sig * self.sqrt_dt * z_s,
                -0.5 * sig * sig * self.dt,
            );
        }

        let m_mean = self.theta_one_minus_ek + v_pos * self.ek;
        let s2 = v_pos * self.s2_v_coeff + self.s2_c_coeff;
        let psi = s2 / (m_mean * m_mean).max(1e-16);

        let (v_next, a_val, b2, p_zero, beta) = if psi <= 1.5 {
            let inv_psi = 2.0 / psi;
            let b2 = (inv_psi - 1.0 + (inv_psi * (inv_psi - 1.0)).sqrt()).max(0.0);
            let a_val = m_mean / (1.0 + b2);
            let vn = a_val * (b2.sqrt() + z_v).powi(2);
            (vn, a_val, b2, 0.0, 0.0)
        } else {
            let p_zero = (psi - 1.0) / (psi + 1.0);
            let beta = (1.0 - p_zero) / m_mean.max(1e-12);
            let u = norm_cdf(z_v);
            let vn = if u <= p_zero {
                0.0
            } else {
                ((1.0 - p_zero) / (1.0 - u).max(1e-12)).ln() / beta
            };
            (vn, 0.0, 0.0, p_zero, beta)
        };

        let c_rho = self.rho_over_xi * lev;
        let l2_dt = 0.25 * self.dt * lev * lev;
        let k1_lin = c_rho * self.f1_lin;
        let k2_lin = c_rho * self.f2_lin;
        let k1 = k1_lin - l2_dt;
        let k2 = k2_lin - l2_dt;
        let k3 = 0.5 * self.dt * self.one_minus_rho2 * lev * lev;
        let k4 = k3;

        let big_a = k2 + 0.5 * k4;
        let k0_star = if psi <= 1.5 && 2.0 * big_a * a_val < 0.98 {
            let denom = 1.0 - 2.0 * big_a * a_val;
            let ln_e = (big_a * a_val * b2) / denom - 0.5 * denom.ln();
            -(k1 + 0.5 * k3) * v_pos - ln_e
        } else if psi > 1.5 && big_a < beta * 0.98 {
            let e_a = p_zero + (1.0 - p_zero) * beta / (beta - big_a);
            -(k1 + 0.5 * k3) * v_pos - e_a.max(1e-12).ln()
        } else {
            -c_rho * self.kappa_theta_dt
        };

        let lin_term = k1_lin * v_pos
            + k2_lin * v_next
            + ((k3 * v_pos + k4 * v_next).max(0.0)).sqrt() * z_perp;
        let quad_term = -l2_dt * (v_pos + v_next);
        (v_next, self.rq_dt + k0_star, lin_term, quad_term)
    }
}

/// Exact Andersen (2008) Quadratic-Exponential (QE) variance + martingale-corrected log-spot step
/// for Heston / Heston-SLV dynamics.
///
/// Returns `(v_next, drift_linear_const, linear_vol_coeff, quad_var_coeff)` where at baseline
/// unit volatility scale (`scale = 1`), `d_ln_s = drift_linear_const + linear_vol_coeff + quad_var_coeff`
/// and under `scale = sigma0 / sqrt(v0)`, `d_ln_s(scale) = (r - q) * dt + k0_adj + scale * linear_vol_coeff + scale^2 * quad_var_coeff`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn qe_andersen_step_parts(
    v_old: f64,
    kappa: f64,
    theta: f64,
    xi: f64,
    rho: f64,
    lev: f64,
    r: f64,
    q: f64,
    dt: f64,
    z_v: f64,
    z_perp: f64,
) -> (f64, f64, f64, f64) {
    let v_pos = v_old.max(0.0);
    let ek = (-kappa * dt).exp();
    if xi < 1e-10 {
        let v_next = theta + (v_pos - theta) * ek;
        let v_avg = 0.5 * (v_pos + v_next).max(0.0);
        let sig = lev * v_avg.sqrt();
        let z_s = rho * z_v + (1.0 - rho * rho).sqrt() * z_perp;
        let lin_term = sig * dt.sqrt() * z_s;
        let quad_term = -0.5 * sig * sig * dt;
        return (v_next, (r - q) * dt, lin_term, quad_term);
    }

    let xi2 = xi * xi;
    let m_mean = theta + (v_pos - theta) * ek;
    let s2 =
        v_pos * xi2 * ek * (1.0 - ek) / kappa + theta * xi2 * (1.0 - ek).powi(2) / (2.0 * kappa);
    let psi = s2 / (m_mean * m_mean).max(1e-16);

    let (v_next, a_val, b2, p_zero, beta) = if psi <= 1.5 {
        let inv_psi = 2.0 / psi;
        let b2 = (inv_psi - 1.0 + (inv_psi * (inv_psi - 1.0)).sqrt()).max(0.0);
        let a_val = m_mean / (1.0 + b2);
        let vn = a_val * (b2.sqrt() + z_v).powi(2);
        (vn, a_val, b2, 0.0, 0.0)
    } else {
        let p_zero = (psi - 1.0) / (psi + 1.0);
        let beta = (1.0 - p_zero) / m_mean.max(1e-12);
        let u = norm_cdf(z_v);
        let vn = if u <= p_zero {
            0.0
        } else {
            ((1.0 - p_zero) / (1.0 - u).max(1e-12)).ln() / beta
        };
        (vn, 0.0, 0.0, p_zero, beta)
    };

    // Andersen (2008) eq. (33) with gamma1 = gamma2 = 0.5:
    let c_rho = rho * lev / xi;
    let l2_dt = 0.25 * dt * lev * lev;
    let k1_lin = c_rho * (0.5 * kappa * dt - 1.0);
    let k2_lin = c_rho * (0.5 * kappa * dt + 1.0);
    let k1 = k1_lin - l2_dt;
    let k2 = k2_lin - l2_dt;
    let k3 = 0.5 * dt * (1.0 - rho * rho) * lev * lev;
    let k4 = k3;

    let big_a = k2 + 0.5 * k4;
    let k0_star = if psi <= 1.5 && 2.0 * big_a * a_val < 0.98 {
        let denom = 1.0 - 2.0 * big_a * a_val;
        let ln_e = (big_a * a_val * b2) / denom - 0.5 * denom.ln();
        -(k1 + 0.5 * k3) * v_pos - ln_e
    } else if psi > 1.5 && big_a < beta * 0.98 {
        let e_a = p_zero + (1.0 - p_zero) * beta / (beta - big_a);
        -(k1 + 0.5 * k3) * v_pos - e_a.max(1e-12).ln()
    } else {
        -c_rho * kappa * theta * dt
    };

    let lin_term =
        k1_lin * v_pos + k2_lin * v_next + ((k3 * v_pos + k4 * v_next).max(0.0)).sqrt() * z_perp;
    let quad_term = -l2_dt * (v_pos + v_next);
    let drift_const = (r - q) * dt + k0_star;
    (v_next, drift_const, lin_term, quad_term)
}
