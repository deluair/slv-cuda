//! Batched fixed-expiry local volatility and historical worst-of note scenarios.
use crate::{SlvError, SsviSurface};

impl SsviSurface {
    /// Evaluate Dupire volatility for a strip of forward log-moneyness values.
    /// No extrapolation clamps. A nonpositive numerator or density fails the strip.
    pub fn local_vol_strip(&self, t: f64, k: &[f64], out: &mut [f64]) -> Result<(), SlvError> {
        if !t.is_finite() || t <= 0.0 || out.len() != k.len() {
            return Err(SlvError::InvalidInput("Invalid Dupire strip".into()));
        }
        let (theta, slope) = self.theta_and_deriv(t);
        let (phi, dphi) = self.phi_and_deriv(theta);
        let rho = self.rho;
        let c = 1.0 - rho * rho;
        let curvature = theta * phi * phi;
        let elasticity = theta * dphi / phi;
        let scale = 4.0 * slope;
        // Write z=phi*k, R=sqrt((z+rho)^2+c), B=w/theta. Then
        // z B'=B(R-1)/R and (B')²/B=(B-c)/R². Scaling numerator
        // and density by 4 R³ leaves one division per strike.
        for (&x, y) in k.iter().zip(out.iter_mut()) {
            let z = phi * x;
            let p = z + rho;
            let r2 = p.mul_add(p, c);
            let root = r2.sqrt();
            let base = 0.5 * (rho.mul_add(z, 1.0) + root);
            let numerator = scale * base * elasticity.mul_add(root - 1.0, root) * r2;
            let wing = (base - c) * (0.25 * theta).mul_add(base, 1.0);
            let density = curvature.mul_add(
                c,
                root * (-curvature).mul_add(wing, (root + 1.0) * (root + 1.0)),
            );
            *y = if numerator > 0.0 {
                (numerator / density).sqrt()
            } else {
                f64::NAN
            };
        }
        if out
            .iter()
            .fold(false, |bad, v| bad | !v.is_finite() | (*v <= 0.0))
        {
            return Err(SlvError::NumericalError("Invalid Dupire strip".into()));
        }
        Ok(())
    }
}

/// Historical three-name Phoenix replay. Each column contains an initial unit
/// index followed by compounded daily levels. Use consecutive triples cyclically.
/// The note observes every 21 sessions for 12 periods, with no discounting.
pub struct PhoenixBook {
    levels: Vec<Vec<f64>>,
    starts: usize,
}
impl PhoenixBook {
    /// Validate positive finite levels with at least one complete observation window.
    pub fn new(levels: Vec<Vec<f64>>) -> Result<Self, SlvError> {
        if levels.len() < 3
            || levels[0].len() <= 252
            || levels.iter().any(|col| {
                col.len() != levels[0].len() || col.iter().any(|x| !x.is_finite() || *x <= 0.0)
            })
        {
            return Err(SlvError::InvalidInput(
                "Need three aligned positive index histories and 252 daily returns".into(),
            ));
        }
        Ok(Self {
            starts: levels[0].len() - 252,
            levels,
        })
    }
    /// Number of distinct historical starts times the number of triples.
    pub fn scenarios(&self) -> usize {
        self.levels.len() * self.starts
    }
    /// Fill output in basket-major order with undiscounted cash per unit principal.
    pub fn evaluate(&self, out: &mut [f64]) -> Result<(), SlvError> {
        if out.len() != self.scenarios() {
            return Err(SlvError::InvalidInput(
                "Incorrect Phoenix output length".into(),
            ));
        }
        self.evaluate_range(0, out)
    }

    /// Evaluate complete contiguous baskets into a disjoint worker buffer.
    pub fn evaluate_range(&self, first: usize, out: &mut [f64]) -> Result<(), SlvError> {
        let n = self.levels.len();
        if !out.len().is_multiple_of(self.starts)
            || first > n
            || out.len() / self.starts > n - first
        {
            return Err(SlvError::InvalidInput("Invalid basket range".into()));
        }
        for (index, chunk) in out.chunks_exact_mut(self.starts).enumerate() {
            let i = first + index;
            let a = &self.levels[i];
            let b = &self.levels[(i + 1) % n];
            let c = &self.levels[(i + 2) % n];
            for (((a, b), c), pv) in a
                .windows(253)
                .zip(b.windows(253))
                .zip(c.windows(253))
                .zip(chunk)
            {
                let (ia, ib, ic) = (1.0 / a[0], 1.0 / b[0], 1.0 / c[0]);
                let mut paid = 0;
                let mut hit = false;
                let mut principal = 1.0;
                for m in 1..=12 {
                    let k = 21 * m;
                    let (x, y, z) = (a[k] * ia, b[k] * ib, c[k] * ic);
                    let xy = if x < y { x } else { y };
                    let w = if xy < z { xy } else { z };
                    if w >= 0.75 {
                        paid = m;
                    }
                    hit |= w < 0.65;
                    if w >= 1.0 {
                        break;
                    }
                    if m == 12 && hit {
                        principal = w;
                    }
                }
                *pv = principal + 0.01 * paid as f64;
            }
        }
        Ok(())
    }
}
