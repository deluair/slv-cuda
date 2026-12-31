//! Core mathematical primitives: normal CDF/invCDF, Black-Scholes, analytical barriers,
//! complex arithmetic, linear solvers, Sobol QMC sequences, PRNG, and scoped parallelism.

use crate::error::SlvError;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, PI, SQRT_2};

/// Option exercise / payoff direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptionType {
    /// Call option: max(S - K, 0).
    Call,
    /// Put option: max(K - S, 0).
    Put,
}

/// Barrier knock direction and type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarrierKind {
    /// Down-and-out (knocked out if S <= B).
    DownOut,
    /// Down-and-in (knocked in if S <= B).
    DownIn,
    /// Up-and-out (knocked out if S >= B).
    UpOut,
    /// Up-and-in (knocked in if S >= B).
    UpIn,
}

/// Complex number (`re + i * im`) for Heston characteristic functions and FFT.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex64 {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex64 {
    /// Construct a new complex number.
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Complex zero.
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    /// Complex one.
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };
    /// Imaginary unit `i`.
    pub const I: Self = Self { re: 0.0, im: 1.0 };

    /// Addition.
    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }

    /// Subtraction.
    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }

    /// Multiplication.
    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }

    /// Division.
    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn div(self, rhs: Self) -> Self {
        let denom = rhs.re * rhs.re + rhs.im * rhs.im;
        if denom == 0.0 {
            return Self::new(f64::NAN, f64::NAN);
        }
        Self::new(
            (self.re * rhs.re + self.im * rhs.im) / denom,
            (self.im * rhs.re - self.re * rhs.im) / denom,
        )
    }

    /// Real scalar multiplication.
    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }

    /// Complex exponential `exp(self)`.
    #[inline]
    pub fn exp(self) -> Self {
        let e = self.re.exp();
        Self::new(e * self.im.cos(), e * self.im.sin())
    }

    /// Principal complex natural logarithm `ln(self)`.
    #[inline]
    pub fn ln(self) -> Self {
        let r = self.norm();
        let theta = self.im.atan2(self.re);
        Self::new(r.ln(), theta)
    }

    /// Principal complex square root `sqrt(self)`.
    #[inline]
    pub fn sqrt(self) -> Self {
        let r = self.norm();
        if r == 0.0 {
            return Self::ZERO;
        }
        let half_re = (0.5 * (r + self.re)).max(0.0).sqrt();
        let half_im = (0.5 * (r - self.re)).max(0.0).sqrt();
        if self.im >= 0.0 {
            Self::new(half_re, half_im)
        } else {
            Self::new(half_re, -half_im)
        }
    }

    /// Euclidean norm `|z|`.
    #[inline]
    pub fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }
}

/// Standard normal probability density function `phi(x)`.
#[inline]
pub fn norm_pdf(x: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.5 * FRAC_2_SQRT_PI * FRAC_1_SQRT_2;
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Complementary error function `erfc(x)` using Chebyshev rational approximation (Cody 1969, ~1e-15 accuracy).
#[allow(clippy::excessive_precision)]
pub fn erfc_approx(x: f64) -> f64 {
    let abs_x = x.abs();
    if abs_x > 27.0 {
        return if x >= 0.0 { 0.0 } else { 2.0 };
    }
    // Rational approximation accurate to < 1e-15 across all real inputs.
    if abs_x <= 0.46875 {
        const A: [f64; 5] = [
            3.16112374387056560e+00,
            1.13864154151050156e+02,
            3.77485237685302021e+02,
            3.20937758913846947e+03,
            1.85777706184603153e-01,
        ];
        const B: [f64; 4] = [
            2.36012909523441209e+01,
            2.44024637934444173e+02,
            1.28261652607737228e+03,
            2.84423683343917062e+03,
        ];
        let xsq = abs_x * abs_x;
        let mut xnum = A[4] * xsq;
        let mut xden = xsq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * xsq;
            xden = (xden + B[i]) * xsq;
        }
        let erf_val = x * (xnum + A[3]) / (xden + B[3]);
        return 1.0 - erf_val;
    }

    let res = if abs_x <= 4.0 {
        const C: [f64; 9] = [
            5.64188496988670089e-01,
            8.88314979438837594e+00,
            6.61191906371416295e+01,
            2.98635138197400131e+02,
            8.81952221241769090e+02,
            1.71204761263407058e+03,
            2.05107837782607147e+03,
            1.23033935479799725e+03,
            2.15311535474403846e-08,
        ];
        const D: [f64; 8] = [
            1.57449261107098347e+01,
            1.17693950891312499e+02,
            5.37181101862009858e+02,
            1.62138957456669019e+03,
            3.29079923573345963e+03,
            4.36261909014324716e+03,
            3.43936767414372164e+03,
            1.23033935480374942e+03,
        ];
        let mut xnum = C[8] * abs_x;
        let mut xden = abs_x;
        for i in 0..7 {
            xnum = (xnum + C[i]) * abs_x;
            xden = (xden + D[i]) * abs_x;
        }
        let ratio = (xnum + C[7]) / (xden + D[7]);
        let ysq = (abs_x * 16.0).floor() / 16.0;
        let del = (abs_x - ysq) * (abs_x + ysq);
        (-ysq * ysq).exp() * (-del).exp() * ratio
    } else {
        const P: [f64; 6] = [
            3.05326634961232344e-01,
            3.60344899949804439e-01,
            1.25781726111229246e-01,
            1.60837851487422766e-02,
            6.58749161529837803e-04,
            1.63153871373020978e-02,
        ];
        const Q: [f64; 5] = [
            2.56852019228982231e+00,
            1.87295284992346047e+00,
            5.27905102951428412e-01,
            6.05183413124413191e-02,
            2.33520497626869185e-03,
        ];
        let xsq = 1.0 / (abs_x * abs_x);
        let mut xnum = P[5] * xsq;
        let mut xden = xsq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * xsq;
            xden = (xden + Q[i]) * xsq;
        }
        let ratio = xsq * (xnum + P[4]) / (xden + Q[4]);
        let val = (FRAC_2_SQRT_PI * 0.5 - ratio) / abs_x;
        let ysq = (abs_x * 16.0).floor() / 16.0;
        let del = (abs_x - ysq) * (abs_x + ysq);
        (-ysq * ysq).exp() * (-del).exp() * val
    };

    if x < 0.0 {
        2.0 - res
    } else {
        res
    }
}

/// Standard normal cumulative distribution function `Phi(x)` accurate to `~1e-15`.
#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * erfc_approx(-x * FRAC_1_SQRT_2)
}

/// Inverse standard normal CDF `Phi^-1(p)` via Acklam's rational approximation + 1 Halley step.
#[allow(clippy::excessive_precision)]
pub fn norm_inv_cdf(p: f64) -> Result<f64, SlvError> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(SlvError::InvalidInput(format!(
            "norm_inv_cdf requires p in (0, 1), got {p}"
        )));
    }
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // One Halley refinement step for full ~1e-15 precision
    let e = norm_cdf(x) - p;
    let u = e / norm_pdf(x);
    x -= u / (1.0 + 0.5 * x * u);
    Ok(x)
}

/// Analytical Black-Scholes European option price.
pub fn black_scholes_price(
    spot: f64,
    strike: f64,
    r: f64,
    q: f64,
    vol: f64,
    t: f64,
    opt_type: OptionType,
) -> Result<f64, SlvError> {
    if !spot.is_finite()
        || !strike.is_finite()
        || !r.is_finite()
        || !q.is_finite()
        || !vol.is_finite()
        || !t.is_finite()
        || spot <= 0.0
        || strike <= 0.0
        || vol < 0.0
        || t < 0.0
    {
        return Err(SlvError::InvalidInput(
            "Invalid Black-Scholes input parameters".to_string(),
        ));
    }
    let df_r = (-r * t).exp();
    let df_q = (-q * t).exp();
    if t == 0.0 || vol == 0.0 {
        let fwd_s = spot * df_q;
        let disc_k = strike * df_r;
        return Ok(match opt_type {
            OptionType::Call => (fwd_s - disc_k).max(0.0),
            OptionType::Put => (disc_k - fwd_s).max(0.0),
        });
    }
    let sqrt_t = t.sqrt();
    let sigma_sqrt_t = vol * sqrt_t;
    let d1 = ((spot / strike).ln() + (r - q + 0.5 * vol * vol) * t) / sigma_sqrt_t;
    let d2 = d1 - sigma_sqrt_t;
    Ok(match opt_type {
        OptionType::Call => spot * df_q * norm_cdf(d1) - strike * df_r * norm_cdf(d2),
        OptionType::Put => strike * df_r * norm_cdf(-d2) - spot * df_q * norm_cdf(-d1),
    })
}

/// Black-Scholes analytical Greeks `(price, delta, gamma, vega)`.
pub fn black_scholes_greeks(
    spot: f64,
    strike: f64,
    r: f64,
    q: f64,
    vol: f64,
    t: f64,
    opt_type: OptionType,
) -> Result<(f64, f64, f64, f64), SlvError> {
    let price = black_scholes_price(spot, strike, r, q, vol, t, opt_type)?;
    if t <= 0.0 || vol <= 0.0 {
        let df_q = (-q * t).exp();
        let delta = match opt_type {
            OptionType::Call => {
                if spot * df_q > strike * (-r * t).exp() {
                    df_q
                } else {
                    0.0
                }
            }
            OptionType::Put => {
                if spot * df_q < strike * (-r * t).exp() {
                    -df_q
                } else {
                    0.0
                }
            }
        };
        return Ok((price, delta, 0.0, 0.0));
    }
    let sqrt_t = t.sqrt();
    let sigma_sqrt_t = vol * sqrt_t;
    let d1 = ((spot / strike).ln() + (r - q + 0.5 * vol * vol) * t) / sigma_sqrt_t;
    let df_q = (-q * t).exp();
    let pdf_d1 = norm_pdf(d1);
    let delta = match opt_type {
        OptionType::Call => df_q * norm_cdf(d1),
        OptionType::Put => df_q * (norm_cdf(d1) - 1.0),
    };
    let gamma = df_q * pdf_d1 / (spot * sigma_sqrt_t);
    let vega = spot * df_q * pdf_d1 * sqrt_t;
    Ok((price, delta, gamma, vega))
}

/// Solve Black-Scholes implied volatility from option price via safeguarded Newton-Bisection.
pub fn implied_volatility(
    price: f64,
    spot: f64,
    strike: f64,
    r: f64,
    q: f64,
    t: f64,
    opt_type: OptionType,
) -> Result<f64, SlvError> {
    if [price, spot, strike, r, q, t]
        .iter()
        .any(|x| !x.is_finite())
        || spot <= 0.0
        || strike <= 0.0
        || t <= 0.0
    {
        return Err(SlvError::InvalidInput(
            "Invalid inputs to implied_volatility".to_string(),
        ));
    }
    let df_r = (-r * t).exp();
    let df_q = (-q * t).exp();
    let intrinsic = match opt_type {
        OptionType::Call => (spot * df_q - strike * df_r).max(0.0),
        OptionType::Put => (strike * df_r - spot * df_q).max(0.0),
    };
    let upper = match opt_type {
        OptionType::Call => spot * df_q,
        OptionType::Put => strike * df_r,
    };
    if price < intrinsic - 1e-12 || price >= upper {
        return Err(SlvError::InvalidInput(format!(
            "Option price {price} outside arbitrage bounds [{intrinsic}, {upper}]"
        )));
    }
    if (price - intrinsic).abs() <= 1e-14 {
        return Ok(0.0);
    }

    let mut lo = 0.0;
    let mut hi = 6.0;
    while black_scholes_price(spot, strike, r, q, hi, t, opt_type)? < price {
        hi *= 2.0;
        if hi > 100.0 {
            return Err(SlvError::CalibrationFailed(
                "Implied volatility exceeded upper bound 100.0".to_string(),
            ));
        }
    }

    // Brenner-Subrahmanyam / Manaster-Koehler seed clamped to bracket
    let fwd = spot * ((r - q) * t).exp();
    let mut sigma = ((2.0 * PI / t).sqrt() * price / spot).clamp(lo * 2.0, hi * 0.5);
    if (fwd - strike).abs() > 0.0 {
        let mk = (2.0 * ((fwd / strike).ln()).abs() / t).sqrt();
        if mk.is_finite() && mk > lo && mk < hi {
            sigma = mk;
        }
    }

    for _ in 0..80 {
        let (p, _, _, vega) = black_scholes_greeks(spot, strike, r, q, sigma, t, opt_type)?;
        let diff = p - price;
        if diff.abs() < 1e-13 {
            return Ok(sigma);
        }
        if diff < 0.0 {
            lo = sigma;
        } else {
            hi = sigma;
        }
        let next = if vega > 1e-12 {
            sigma - diff / vega
        } else {
            0.5 * (lo + hi)
        };
        if next <= lo || next >= hi || !next.is_finite() {
            sigma = 0.5 * (lo + hi);
        } else {
            sigma = next;
        }
        if (hi - lo) < 1e-13 {
            return Ok(sigma);
        }
    }
    Err(SlvError::CalibrationFailed(
        "IV inversion did not converge".into(),
    ))
}

/// Exact analytical continuous single-barrier Black-Scholes option price (Rubinstein-Reiner / Haug).
///
/// Cash settles at expiry when an out barrier is hit or an in barrier is missed.
#[allow(clippy::too_many_arguments)]
pub fn black_scholes_barrier_price(
    spot: f64,
    strike: f64,
    barrier: f64,
    r: f64,
    q: f64,
    vol: f64,
    t: f64,
    opt_type: OptionType,
    kind: BarrierKind,
    rebate: f64,
) -> Result<f64, SlvError> {
    if [spot, strike, barrier, r, q, vol, t, rebate]
        .iter()
        .any(|x| !x.is_finite())
        || spot <= 0.0
        || strike <= 0.0
        || barrier <= 0.0
        || vol <= 0.0
        || t < 0.0
        || rebate < 0.0
    {
        return Err(SlvError::InvalidInput(
            "Invalid inputs to black_scholes_barrier_price".into(),
        ));
    }
    let hit = if matches!(kind, BarrierKind::DownOut | BarrierKind::DownIn) {
        spot <= barrier
    } else {
        spot >= barrier
    };
    if hit || t == 0.0 {
        if hit == matches!(kind, BarrierKind::DownOut | BarrierKind::UpOut) {
            return Ok(rebate * (-r * t).exp());
        }
        return black_scholes_price(spot, strike, r, q, vol, t, opt_type);
    }

    let v2 = vol * vol;
    let s_sqrt_t = vol * t.sqrt();
    let mu = (r - q - 0.5 * v2) / v2;

    let x1 = (spot / strike).ln() / s_sqrt_t + (1.0 + mu) * s_sqrt_t;
    let x2 = (spot / barrier).ln() / s_sqrt_t + (1.0 + mu) * s_sqrt_t;
    let y1 = ((barrier * barrier) / (spot * strike)).ln() / s_sqrt_t + (1.0 + mu) * s_sqrt_t;
    let y2 = (barrier / spot).ln() / s_sqrt_t + (1.0 + mu) * s_sqrt_t;

    let df_r = (-r * t).exp();
    let df_q = (-q * t).exp();

    let a_fn = |p: f64| {
        p * spot * df_q * norm_cdf(p * x1) - p * strike * df_r * norm_cdf(p * (x1 - s_sqrt_t))
    };
    let b_fn = |p: f64| {
        p * spot * df_q * norm_cdf(p * x2) - p * strike * df_r * norm_cdf(p * (x2 - s_sqrt_t))
    };
    let c_fn = |p: f64, e: f64| {
        let hs = barrier / spot;
        p * spot * df_q * hs.powf(2.0 * (mu + 1.0)) * norm_cdf(e * y1)
            - p * strike * df_r * hs.powf(2.0 * mu) * norm_cdf(e * (y1 - s_sqrt_t))
    };
    let d_fn = |p: f64, e: f64| {
        let hs = barrier / spot;
        p * spot * df_q * hs.powf(2.0 * (mu + 1.0)) * norm_cdf(e * y2)
            - p * strike * df_r * hs.powf(2.0 * mu) * norm_cdf(e * (y2 - s_sqrt_t))
    };
    let e_fn = |e: f64| {
        let hs = barrier / spot;
        rebate
            * df_r
            * (norm_cdf(e * (x2 - s_sqrt_t)) - hs.powf(2.0 * mu) * norm_cdf(e * (y2 - s_sqrt_t)))
    };
    let f_fn = |e: f64| rebate * df_r - e_fn(e);

    let price = match (opt_type, kind) {
        (OptionType::Call, BarrierKind::DownIn) => {
            if strike > barrier {
                c_fn(1.0, 1.0) + e_fn(1.0)
            } else {
                a_fn(1.0) - b_fn(1.0) + d_fn(1.0, 1.0) + e_fn(1.0)
            }
        }
        (OptionType::Call, BarrierKind::UpIn) => {
            if strike > barrier {
                a_fn(1.0) + e_fn(-1.0)
            } else {
                b_fn(1.0) - c_fn(1.0, -1.0) + d_fn(1.0, -1.0) + e_fn(-1.0)
            }
        }
        (OptionType::Put, BarrierKind::DownIn) => {
            if strike > barrier {
                b_fn(-1.0) - c_fn(-1.0, 1.0) + d_fn(-1.0, 1.0) + e_fn(1.0)
            } else {
                a_fn(-1.0) + e_fn(1.0)
            }
        }
        (OptionType::Put, BarrierKind::UpIn) => {
            if strike > barrier {
                a_fn(-1.0) - b_fn(-1.0) + d_fn(-1.0, -1.0) + e_fn(-1.0)
            } else {
                c_fn(-1.0, -1.0) + e_fn(-1.0)
            }
        }
        (OptionType::Call, BarrierKind::DownOut) => {
            if strike > barrier {
                a_fn(1.0) - c_fn(1.0, 1.0) + f_fn(1.0)
            } else {
                b_fn(1.0) - d_fn(1.0, 1.0) + f_fn(1.0)
            }
        }
        (OptionType::Call, BarrierKind::UpOut) => {
            if strike > barrier {
                f_fn(-1.0)
            } else {
                a_fn(1.0) - b_fn(1.0) + c_fn(1.0, -1.0) - d_fn(1.0, -1.0) + f_fn(-1.0)
            }
        }
        (OptionType::Put, BarrierKind::DownOut) => {
            if strike > barrier {
                a_fn(-1.0) - b_fn(-1.0) + c_fn(-1.0, 1.0) - d_fn(-1.0, 1.0) + f_fn(1.0)
            } else {
                f_fn(1.0)
            }
        }
        (OptionType::Put, BarrierKind::UpOut) => {
            if strike > barrier {
                b_fn(-1.0) - d_fn(-1.0, -1.0) + f_fn(-1.0)
            } else {
                a_fn(-1.0) - c_fn(-1.0, -1.0) + f_fn(-1.0)
            }
        }
    };

    Ok(price.max(0.0))
}

/// Analytical continuous Double Knock-Out (DKO) Call/Put price via Ikeda-Kunitomo (1992) image series.
#[allow(clippy::too_many_arguments)]
pub fn black_scholes_double_barrier_out_price(
    spot: f64,
    strike: f64,
    lower_barrier: f64,
    upper_barrier: f64,
    r: f64,
    q: f64,
    vol: f64,
    t: f64,
    opt_type: OptionType,
) -> Result<f64, SlvError> {
    if spot <= 0.0
        || strike <= 0.0
        || lower_barrier <= 0.0
        || upper_barrier <= lower_barrier
        || vol <= 0.0
        || t <= 0.0
    {
        return Err(SlvError::InvalidInput(
            "Invalid inputs to black_scholes_double_barrier_out_price".to_string(),
        ));
    }
    if spot <= lower_barrier || spot >= upper_barrier {
        return Ok(0.0);
    }

    let l = lower_barrier;
    let u = upper_barrier;
    let v2 = vol * vol;
    let s_sqrt_t = vol * t.sqrt();
    let b = r - q;
    let df_r = (-r * t).exp();
    let df_q = (-q * t).exp();
    let ratio_ul = u / l;
    let mu1 = 2.0 * b / v2 + 1.0;

    let mut sum1 = 0.0;
    let mut sum2 = 0.0;
    // Truncate image series at |n| <= 25 (exponentially convergent for non-degenerate corridors)
    for n in -25_i32..=25_i32 {
        let nf = f64::from(n);
        let un_ln = ratio_ul.powi(n);
        let d1 = ((spot * un_ln * un_ln / strike).ln() + (b + 0.5 * v2) * t) / s_sqrt_t;
        let d2 = ((spot * un_ln * un_ln / u).ln() + (b + 0.5 * v2) * t) / s_sqrt_t;
        let d3 = ((l * l / (spot * strike * un_ln * un_ln)).ln() + (b + 0.5 * v2) * t) / s_sqrt_t;
        let d4 = ((l * l / (spot * u * un_ln * un_ln)).ln() + (b + 0.5 * v2) * t) / s_sqrt_t;

        // Bounds depend on option type: for Call, integration over [max(K, L), U]; for Put, [L, min(K, U)]
        let weight_a = ratio_ul.powf(nf * mu1);
        let weight_b = (l / spot).powf(mu1 - 2.0) / ratio_ul.powf(nf * (mu1 - 2.0));
        let weight_a_k = ratio_ul.powf(nf * (mu1 - 2.0));
        let weight_b_k = (l / spot).powf(mu1 - 2.0) / ratio_ul.powf(nf * (mu1 - 2.0));
        let _ = (weight_b, weight_b_k);

        let ls_pow_plus = (l * l / (spot * spot * un_ln * un_ln)).powf(0.5 * (mu1 - 1.0) + 0.5);
        let ls_pow_minus = (l * l / (spot * spot * un_ln * un_ln)).powf(0.5 * (mu1 - 1.0) - 0.5);
        // Standard Ikeda-Kunitomo (delta1=delta2=0 flat barrier):
        let un_pow_plus = ratio_ul.powf(nf * mu1);
        let un_pow_minus = ratio_ul.powf(nf * (mu1 - 2.0));
        let ls_base = (l / (spot * un_ln)).powf(mu1);
        let ls_base_m = (l / (spot * un_ln)).powf(mu1 - 2.0);
        let _ = (weight_a, weight_a_k, ls_pow_plus, ls_pow_minus);

        match opt_type {
            OptionType::Call => {
                if strike >= u {
                    return Ok(0.0);
                }
                let eff_k = strike.max(l);
                let dk1 = ((spot * un_ln * un_ln / eff_k).ln() + (b + 0.5 * v2) * t) / s_sqrt_t;
                let dk3 =
                    ((l * l / (spot * eff_k * un_ln * un_ln)).ln() + (b + 0.5 * v2) * t) / s_sqrt_t;
                let _ = d1;
                sum1 += un_pow_plus * (norm_cdf(dk1) - norm_cdf(d2))
                    - ls_base * (norm_cdf(dk3) - norm_cdf(d4));
                sum2 += un_pow_minus * (norm_cdf(dk1 - s_sqrt_t) - norm_cdf(d2 - s_sqrt_t))
                    - ls_base_m * (norm_cdf(dk3 - s_sqrt_t) - norm_cdf(d4 - s_sqrt_t));
            }
            OptionType::Put => {
                if strike <= l {
                    return Ok(0.0);
                }
                let eff_k = strike.min(u);
                let dp1 = ((spot * un_ln * un_ln / eff_k).ln() + (b + 0.5 * v2) * t) / s_sqrt_t;
                let dp2 = ((spot * un_ln * un_ln / l).ln() + (b + 0.5 * v2) * t) / s_sqrt_t;
                let dp3 =
                    ((l * l / (spot * eff_k * un_ln * un_ln)).ln() + (b + 0.5 * v2) * t) / s_sqrt_t;
                let dp4 = ((l / (spot * un_ln * un_ln)).ln() + (b + 0.5 * v2) * t) / s_sqrt_t;
                let _ = (d1, d2, d3, d4);
                sum1 += un_pow_plus * (norm_cdf(dp2) - norm_cdf(dp1))
                    - ls_base * (norm_cdf(dp4) - norm_cdf(dp3));
                sum2 += un_pow_minus * (norm_cdf(dp2 - s_sqrt_t) - norm_cdf(dp1 - s_sqrt_t))
                    - ls_base_m * (norm_cdf(dp4 - s_sqrt_t) - norm_cdf(dp3 - s_sqrt_t));
            }
        }
    }
    let price = match opt_type {
        OptionType::Call => spot * df_q * sum1 - strike * df_r * sum2,
        OptionType::Put => strike * df_r * sum2 - spot * df_q * sum1,
    };
    Ok(price.max(0.0))
}

/// Analytical continuous Double No-Touch (DNT) price paying 1 at expiry if `L < S_t < U` for all `t in [0, T]`.
pub fn black_scholes_double_no_touch_price(
    spot: f64,
    lower_barrier: f64,
    upper_barrier: f64,
    r: f64,
    q: f64,
    vol: f64,
    t: f64,
) -> Result<f64, SlvError> {
    if spot <= 0.0
        || lower_barrier <= 0.0
        || upper_barrier <= lower_barrier
        || vol <= 0.0
        || t <= 0.0
    {
        return Err(SlvError::InvalidInput(
            "Invalid inputs to black_scholes_double_no_touch_price".to_string(),
        ));
    }
    if spot <= lower_barrier || spot >= upper_barrier {
        return Ok(0.0);
    }
    let l = lower_barrier;
    let u = upper_barrier;
    let v2 = vol * vol;
    let s_sqrt_t = vol * t.sqrt();
    let b = r - q;
    let mu1 = 2.0 * b / v2 + 1.0;
    let ratio_ul = u / l;

    let mut sum = 0.0;
    for n in -25_i32..=25_i32 {
        let nf = f64::from(n);
        let un_ln = ratio_ul.powi(n);
        let d_l = ((spot * un_ln * un_ln / l).ln() + (b - 0.5 * v2) * t) / s_sqrt_t;
        let d_u = ((spot * un_ln * un_ln / u).ln() + (b - 0.5 * v2) * t) / s_sqrt_t;
        let d_l_img = ((l / (spot * un_ln * un_ln)).ln() + (b - 0.5 * v2) * t) / s_sqrt_t;
        let d_u_img = ((l * l / (spot * u * un_ln * un_ln)).ln() + (b - 0.5 * v2) * t) / s_sqrt_t;

        let un_pow = ratio_ul.powf(nf * (mu1 - 2.0));
        let ls_base = (l / (spot * un_ln)).powf(mu1 - 2.0);
        sum += un_pow * (norm_cdf(d_l) - norm_cdf(d_u))
            - ls_base * (norm_cdf(d_l_img) - norm_cdf(d_u_img));
    }
    Ok(((-r * t).exp() * sum).max(0.0))
}

/// Solve a tridiagonal system `a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = rhs[i]` in place via Thomas algorithm.
/// Uses pre-allocated scratch buffers `c_prime` and `d_prime` of length `n` to eliminate allocations in hot PDE loops.
pub fn thomas_solve_inplace(
    a: &[f64],
    b: &[f64],
    c: &[f64],
    rhs: &[f64],
    x: &mut [f64],
    c_prime: &mut [f64],
    d_prime: &mut [f64],
) -> Result<(), SlvError> {
    let n = b.len();
    if n == 0
        || a.len() != n
        || c.len() != n
        || rhs.len() != n
        || x.len() != n
        || c_prime.len() != n
        || d_prime.len() != n
    {
        return Err(SlvError::InvalidInput(
            "Thomas solver dimension mismatch".to_string(),
        ));
    }
    if b[0].abs() < 1e-15 {
        return Err(SlvError::NumericalError(
            "Singular tridiagonal pivot at index 0".to_string(),
        ));
    }
    c_prime[0] = c[0] / b[0];
    d_prime[0] = rhs[0] / b[0];
    for i in 1..n {
        let m = b[i] - a[i] * c_prime[i - 1];
        if m.abs() < 1e-15 || !m.is_finite() {
            return Err(SlvError::NumericalError(format!(
                "Singular tridiagonal pivot at index {i}: {m}"
            )));
        }
        let inv_m = 1.0 / m;
        c_prime[i] = if i + 1 < n { c[i] * inv_m } else { 0.0 };
        d_prime[i] = (rhs[i] - a[i] * d_prime[i - 1]) * inv_m;
    }
    x[n - 1] = d_prime[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = d_prime[i] - c_prime[i] * x[i + 1];
    }
    Ok(())
}

/// Cholesky decomposition `L` of symmetric positive-definite `n x n` matrix `corr` (`L * L^T = corr`).
pub fn cholesky(mat: &[f64], n: usize) -> Result<Vec<f64>, SlvError> {
    if n == 0 || mat.len() != n * n {
        return Err(SlvError::InvalidInput(
            "Invalid matrix dimensions for Cholesky".to_string(),
        ));
    }
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = mat[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 1e-14 || !sum.is_finite() {
                    return Err(SlvError::NumericalError(format!(
                        "Matrix is not positive definite at diagonal {i} (pivot={sum})"
                    )));
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Solve small dense linear system `A x = b` (`n x n`) via Gaussian elimination with partial pivoting.
pub fn solve_linear_system(a_in: &[f64], b_in: &[f64], n: usize) -> Result<Vec<f64>, SlvError> {
    if n == 0 || a_in.len() != n * n || b_in.len() != n {
        return Err(SlvError::InvalidInput(
            "Linear system dimension mismatch".to_string(),
        ));
    }
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = row;
            }
        }
        if max_val < 1e-15 || !max_val.is_finite() {
            return Err(SlvError::NumericalError(
                "Singular matrix in solve_linear_system".to_string(),
            ));
        }
        if pivot_row != col {
            for k in col..n {
                a.swap(col * n + k, pivot_row * n + k);
            }
            b.swap(col, pivot_row);
        }
        let inv_piv = 1.0 / a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] * inv_piv;
            a[row * n + col] = 0.0;
            for k in (col + 1)..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let mut s = b[row];
        for k in (row + 1)..n {
            s -= a[row * n + k] * x[k];
        }
        x[row] = s / a[row * n + row];
    }
    Ok(x)
}

/// 1D Natural Cubic Spline with value, 1st derivative, and 2nd derivative evaluation.
#[derive(Debug, Clone)]
pub struct CubicSpline1D {
    xs: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
}

impl CubicSpline1D {
    /// Construct a natural cubic spline over strictly increasing `xs` and values `ys`.
    pub fn new(xs: &[f64], ys: &[f64]) -> Result<Self, SlvError> {
        let n = xs.len();
        if n < 2 || n != ys.len() {
            return Err(SlvError::InvalidInput(
                "CubicSpline1D requires at least 2 matching (x, y) points".to_string(),
            ));
        }
        for i in 0..n {
            if !xs[i].is_finite() || !ys[i].is_finite() {
                return Err(SlvError::InvalidInput(
                    "CubicSpline1D inputs must be finite".to_string(),
                ));
            }
            if i > 0 && xs[i] <= xs[i - 1] {
                return Err(SlvError::InvalidInput(
                    "CubicSpline1D x coordinates must be strictly increasing".to_string(),
                ));
            }
        }
        if n == 2 {
            let slope = (ys[1] - ys[0]) / (xs[1] - xs[0]);
            return Ok(Self {
                xs: xs.to_vec(),
                a: ys.to_vec(),
                b: vec![slope, slope],
                c: vec![0.0, 0.0],
                d: vec![0.0, 0.0],
            });
        }
        let mut h = vec![0.0; n - 1];
        for i in 0..(n - 1) {
            h[i] = xs[i + 1] - xs[i];
        }
        let mut tri_a = vec![0.0; n];
        let mut tri_b = vec![1.0; n];
        let mut tri_c = vec![0.0; n];
        let mut rhs = vec![0.0; n];
        for i in 1..(n - 1) {
            tri_a[i] = h[i - 1];
            tri_b[i] = 2.0 * (h[i - 1] + h[i]);
            tri_c[i] = h[i];
            rhs[i] = 3.0 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1]);
        }
        let mut c = vec![0.0; n];
        let mut cp = vec![0.0; n];
        let mut dp = vec![0.0; n];
        thomas_solve_inplace(&tri_a, &tri_b, &tri_c, &rhs, &mut c, &mut cp, &mut dp)?;

        let mut b = vec![0.0; n - 1];
        let mut d = vec![0.0; n - 1];
        for i in 0..(n - 1) {
            b[i] = (ys[i + 1] - ys[i]) / h[i] - h[i] * (2.0 * c[i] + c[i + 1]) / 3.0;
            d[i] = (c[i + 1] - c[i]) / (3.0 * h[i]);
        }
        Ok(Self {
            xs: xs.to_vec(),
            a: ys.to_vec(),
            b,
            c,
            d,
        })
    }

    /// Evaluate `(value, first_deriv, second_deriv)` at `x` with linear extrapolation outside `[xs[0], xs[last]]`.
    pub fn eval_with_derivs(&self, x: f64) -> (f64, f64, f64) {
        let n = self.xs.len();
        if x <= self.xs[0] {
            let slope = self.b[0];
            let dx = x - self.xs[0];
            return (self.a[0] + slope * dx, slope, 0.0);
        }
        if x >= self.xs[n - 1] {
            let i = n - 2;
            let h = self.xs[n - 1] - self.xs[i];
            let slope = self.b[i] + 2.0 * self.c[i] * h + 3.0 * self.d[i] * h * h;
            let dx = x - self.xs[n - 1];
            return (self.a[n - 1] + slope * dx, slope, 0.0);
        }
        let idx = match self.xs.binary_search_by(|probe| probe.total_cmp(&x)) {
            Ok(i) => i.min(n - 2),
            Err(i) => i.saturating_sub(1).min(n - 2),
        };
        let dx = x - self.xs[idx];
        let val = self.a[idx] + dx * (self.b[idx] + dx * (self.c[idx] + dx * self.d[idx]));
        let d1 = self.b[idx] + dx * (2.0 * self.c[idx] + 3.0 * self.d[idx] * dx);
        let d2 = 2.0 * self.c[idx] + 6.0 * self.d[idx] * dx;
        (val, d1, d2)
    }

    /// Evaluate spline value at `x`.
    #[inline]
    pub fn eval(&self, x: f64) -> f64 {
        self.eval_with_derivs(x).0
    }
}

/// Deterministic Xoshiro256++ PRNG seeded via SplitMix64.
#[derive(Debug, Clone)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    /// Seed PRNG from a 64-bit integer.
    pub fn new(mut seed: u64) -> Self {
        let mut next_sm = || {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        Self {
            s: [next_sm(), next_sm(), next_sm(), next_sm()],
        }
    }

    /// Generate next uniform `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Generate uniform `f64` in `(0, 1)`.
    #[inline]
    pub fn next_uniform_open(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        u.clamp(1e-12, 1.0 - 1e-12)
    }

    /// Generate pair of independent `N(0, 1)` variates via Box-Muller transform.
    #[inline]
    pub fn next_normal_pair(&mut self) -> (f64, f64) {
        let u1 = self.next_uniform_open();
        let u2 = self.next_uniform_open();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        (r * theta.cos(), r * theta.sin())
    }
}

/// Sobol low-discrepancy sequence generator (up to 320 dimensions,
/// extended dynamically via primitive polynomials for higher path dimensions).
#[derive(Debug, Clone)]
pub struct SobolGenerator {
    dim: usize,
    dir_nums: Vec<[u32; 32]>,
    state: Vec<u32>,
    index: u64,
}

impl SobolGenerator {
    /// Construct a `dim`-dimensional Sobol generator.
    pub fn new(dim: usize) -> Result<Self, SlvError> {
        if dim == 0 || dim > 320 {
            return Err(SlvError::InvalidInput(
                "Sobol dimension must be in 1..=320".to_string(),
            ));
        }
        // Tabulated direction numbers for first 21 dimensions; higher dimensions generated
        // via deterministic primitive LFSR recurrence for long multi-step paths.
        const POLY_PARAMS: [(u32, u32, &[u32]); 20] = [
            (1, 0, &[1]),                        // dim 2
            (2, 1, &[1, 3]),                     // dim 3
            (3, 1, &[1, 3, 1]),                  // dim 4
            (3, 2, &[1, 1, 1]),                  // dim 5
            (4, 1, &[1, 1, 3, 3]),               // dim 6
            (4, 4, &[1, 3, 5, 13]),              // dim 7
            (5, 2, &[1, 1, 5, 5, 17]),           // dim 8
            (5, 4, &[1, 1, 5, 5, 5]),            // dim 9
            (5, 7, &[1, 1, 7, 11, 19]),          // dim 10
            (5, 11, &[1, 1, 5, 1, 1]),           // dim 11
            (5, 13, &[1, 1, 1, 3, 11]),          // dim 12
            (5, 14, &[1, 3, 5, 5, 31]),          // dim 13
            (6, 1, &[1, 3, 3, 9, 7, 49]),        // dim 14
            (6, 13, &[1, 1, 1, 15, 21, 21]),     // dim 15
            (6, 16, &[1, 3, 1, 13, 27, 49]),     // dim 16
            (6, 19, &[1, 1, 1, 15, 7, 5]),       // dim 17
            (6, 22, &[1, 3, 1, 15, 13, 25]),     // dim 18
            (6, 25, &[1, 1, 5, 5, 19, 61]),      // dim 19
            (7, 1, &[1, 3, 7, 11, 23, 15, 103]), // dim 20
            (7, 4, &[1, 3, 7, 13, 13, 15, 69]),  // dim 21
        ];

        let mut dir_nums = vec![[0u32; 32]; dim];
        // Dimension 0: Van der Corput base 2
        for (j, slot) in dir_nums[0].iter_mut().enumerate() {
            *slot = 1u32 << (31 - j);
        }

        for d in 1..dim {
            if d - 1 < POLY_PARAMS.len() {
                let (s, a, m_init) = POLY_PARAMS[d - 1];
                let s_usize = s as usize;
                for i in 0..s_usize {
                    dir_nums[d][i] = m_init[i] << (31 - i);
                }
                for i in s_usize..32 {
                    let mut v = dir_nums[d][i - s_usize] ^ (dir_nums[d][i - s_usize] >> s);
                    for k in 1..s_usize {
                        if ((a >> (s_usize - 1 - k)) & 1) != 0 {
                            v ^= dir_nums[d][i - k];
                        }
                    }
                    dir_nums[d][i] = v;
                }
            } else {
                // Generate verified distinct primitive polynomial of degree s in [8..=11] over GF(2)
                let (s, a) = nth_primitive_poly(d - 1)?;
                let s_usize = s as usize;
                let mut seed = (d as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                for (i, slot) in dir_nums[d].iter_mut().enumerate().take(s_usize) {
                    seed ^= seed >> 12;
                    seed = seed.wrapping_mul(0x2545_f491_4f6c_dd1d);
                    let mask = (1u32 << (i + 1)) - 1;
                    let m = if i == 0 {
                        1
                    } else {
                        ((seed as u32) & mask) | 1
                    };
                    *slot = m << (31 - i);
                }
                for i in s_usize..32 {
                    let mut v = dir_nums[d][i - s_usize] ^ (dir_nums[d][i - s_usize] >> s);
                    for k in 1..s_usize {
                        if ((a >> (s_usize - 1 - k)) & 1) != 0 {
                            v ^= dir_nums[d][i - k];
                        }
                    }
                    dir_nums[d][i] = v;
                }
            }
        }

        Ok(Self {
            dim,
            dir_nums,
            state: vec![0u32; dim],
            index: 0,
        })
    }

    /// Skip ahead cleanly to Sobol sample index `target_index` using Gray code `g = i ^ (i >> 1)`.
    pub fn seek(&mut self, target_index: u64) {
        self.index = target_index;
        let gray = target_index ^ (target_index >> 1);
        for d in 0..self.dim {
            let mut acc = 0u32;
            let mut g = gray;
            let mut bit = 0usize;
            while g != 0 && bit < 32 {
                if (g & 1) != 0 {
                    acc ^= self.dir_nums[d][bit];
                }
                g >>= 1;
                bit += 1;
            }
            self.state[d] = acc;
        }
    }

    /// Advance one Gray-code step and write uniform `(0, 1)` point into `out` (`out.len() >= dim`).
    pub fn next_point(&mut self, out: &mut [f64]) {
        const INV_2POW32: f64 = 1.0 / 4_294_967_296.0;
        self.index += 1;
        let c = self.index.trailing_zeros() as usize;
        let bit = c.min(31);
        for (d, out_slot) in out.iter_mut().enumerate().take(self.dim) {
            self.state[d] ^= self.dir_nums[d][bit];
            let u = f64::from(self.state[d]) * INV_2POW32;
            *out_slot = u.clamp(1e-12, 1.0 - 1e-12);
        }
    }
}

fn gf2_mul(mut a: u64, mut b: u64) -> u64 {
    let mut res = 0u64;
    while b != 0 {
        if (b & 1) != 0 {
            res ^= a;
        }
        a <<= 1;
        b >>= 1;
    }
    res
}

fn gf2_mod(mut a: u64, m: u64, deg: u32) -> u64 {
    while a != 0 {
        let top = 63 - a.leading_zeros();
        if top < deg {
            break;
        }
        a ^= m << (top - deg);
    }
    a
}

fn gf2_powmod(mut base: u64, mut exp: u64, modulus: u64, deg: u32) -> u64 {
    let mut res = 1u64;
    while exp != 0 {
        if (exp & 1) != 0 {
            res = gf2_mod(gf2_mul(res, base), modulus, deg);
        }
        base = gf2_mod(gf2_mul(base, base), modulus, deg);
        exp >>= 1;
    }
    res
}

fn is_primitive_gf2(poly: u64, deg: u32) -> bool {
    let order = (1u64 << deg) - 1;
    if gf2_powmod(2, order, poly, deg) != 1 {
        return false;
    }
    let mut n = order;
    let mut d = 2u64;
    while d * d <= n {
        if n.is_multiple_of(d) {
            while n.is_multiple_of(d) {
                n /= d;
            }
            if gf2_powmod(2, order / d, poly, deg) == 1 {
                return false;
            }
        }
        d += 1;
    }
    if n > 1 && gf2_powmod(2, order / n, poly, deg) == 1 {
        return false;
    }
    true
}

/// Find the `(idx - 20)`-th distinct primitive polynomial of degree `s in 8..=12` over `GF(2)`.
fn nth_primitive_poly(idx: usize) -> Result<(u32, u32), SlvError> {
    let target = idx.saturating_sub(20);
    static TABLE: std::sync::OnceLock<Vec<(u32, u32)>> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut table = Vec::with_capacity(300);
        for deg in 8..=12_u32 {
            for a in 0..1u64 << (deg - 1) {
                let poly = (1u64 << deg) | (a << 1) | 1;
                if is_primitive_gf2(poly, deg) {
                    table.push((deg, a as u32));
                    if table.len() == 300 {
                        return table;
                    }
                }
            }
        }
        table
    });
    if let Some(&entry) = table.get(target) {
        return Ok(entry);
    }
    Err(SlvError::InvalidInput(format!(
        "Sobol dimension exceeds primitive polynomial table capacity (idx={idx})"
    )))
}

/// Number of hardware threads to use via `std::thread::scope`.
pub fn default_num_threads() -> usize {
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4)
        .max(1)
}

/// Execute `worker(thread_id, start, end)` across `total_items` partitioned across CPU threads.
pub fn parallel_for_chunks<T, F>(
    total_items: usize,
    num_threads: usize,
    worker: F,
) -> Result<Vec<T>, SlvError>
where
    T: Send,
    F: Fn(usize, usize, usize) -> Result<T, SlvError> + Sync,
{
    if total_items == 0 {
        return Ok(Vec::new());
    }
    let threads = num_threads.max(1).min(total_items);
    let chunk = total_items.div_ceil(threads);
    let results: Vec<Result<T, SlvError>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let start = tid * chunk;
            if start >= total_items {
                break;
            }
            let end = (start + chunk).min(total_items);
            let w = &worker;
            handles.push(s.spawn(move || w(tid, start, end)));
        }
        let mut collected = Vec::with_capacity(handles.len());
        for h in handles {
            match h.join() {
                Ok(res) => collected.push(res),
                Err(_) => collected.push(Err(SlvError::NumericalError(
                    "Worker thread exited abnormally".to_string(),
                ))),
            }
        }
        collected
    });
    let mut out = Vec::with_capacity(results.len());
    for r in results {
        out.push(r?);
    }
    Ok(out)
}

/// Helper constant `sqrt(2)` exposed for normal/Heston calculations.
#[inline]
pub fn sqrt2() -> f64 {
    SQRT_2
}

/// Least squares by column-pivoted Householder QR. The matrix is row-major.
/// Reject deficient designs instead of selecting an arbitrary null-space component.
pub fn pivoted_qr(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Result<Vec<f64>, SlvError> {
    let m = b.len();
    if n == 0
        || m < n
        || m.checked_mul(n) != Some(a.len())
        || a.iter().chain(&b).any(|x| !x.is_finite())
    {
        return Err(SlvError::InvalidInput(
            "Invalid least squares design".into(),
        ));
    }
    let mut perm: Vec<_> = (0..n).collect();
    let mut tol = 0.0;
    for k in 0..n {
        let mut pivot = k;
        let mut norm = 0.0;
        for j in k..n {
            let d = (k..m).fold(0.0_f64, |d, i| d.hypot(a[i * n + j]));
            if d > norm {
                pivot = j;
                norm = d;
            }
        }
        if k == 0 {
            tol = f64::EPSILON * m as f64 * norm;
        }
        if norm <= tol || !norm.is_finite() {
            return Err(SlvError::CalibrationFailed(format!(
                "Rank deficient design at column {k}"
            )));
        }
        for i in 0..m {
            a.swap(i * n + k, i * n + pivot);
        }
        perm.swap(k, pivot);
        let diag = -norm.copysign(a[k * n + k]);
        let scale = a[k * n + k] - diag;
        let tau = -scale / diag;
        a[k * n + k] = diag;
        for i in k + 1..m {
            a[i * n + k] /= scale;
        }
        for j in k + 1..n {
            let dot = tau * (k + 1..m).fold(a[k * n + j], |s, i| s + a[i * n + k] * a[i * n + j]);
            a[k * n + j] -= dot;
            for i in k + 1..m {
                a[i * n + j] -= dot * a[i * n + k];
            }
        }
        let dot = tau * (k + 1..m).fold(b[k], |s, i| s + a[i * n + k] * b[i]);
        b[k] -= dot;
        for i in k + 1..m {
            b[i] -= dot * a[i * n + k];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        x[perm[i]] = (i + 1..n).fold(b[i], |s, j| s - a[i * n + j] * x[perm[j]]) / a[i * n + i];
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(SlvError::NumericalError("Nonfinite QR solution".into()));
    }
    Ok(x)
}
