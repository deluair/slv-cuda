//! Correlated Multi-Asset & Heston-SLV Monte Carlo Engine with Sobol QMC, Antithetic Variates,
//! Exotic Payoffs (Discrete Barriers, Double No-Touch, Cliquet, Worst-of Autocallable/Phoenix, TARF),
//! and Pathwise / Reverse-Mode AAD Greeks (Delta, Vega, Cross-Gamma).

use crate::error::SlvError;
use crate::heston::{HestonSLVProcess, QeStepConsts};
use crate::math::{
    cholesky, default_num_threads, norm_inv_cdf, parallel_for_chunks, BarrierKind, OptionType,
    SobolGenerator, Xoshiro256PlusPlus,
};

/// Monte Carlo simulation settings (multi-threaded via `std::thread::scope`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McConfig {
    /// Total number of simulated paths (rounded up to even for antithetic pairs).
    pub n_paths: usize,
    /// Number of uniform time steps (refined to include all payoff observation dates).
    pub n_steps: usize,
    /// Use Sobol QMC when total dimension `(n_assets * 2 * n_steps) <= 320`;
    /// otherwise or when `use_sobol == false`, uses Xoshiro256++ with antithetic variates.
    pub use_sobol: bool,
    /// Deterministic seed (for PRNG only).
    pub seed: u64,
    /// Enable Brownian-bridge continuity correction on continuous/discrete barriers.
    pub brownian_bridge: bool,
    /// Smoothing bandwidth fraction (`~0.005`) for pathwise/AAD barrier & digital indicators.
    pub aad_smooth_eps: f64,
}

impl Default for McConfig {
    fn default() -> Self {
        Self {
            n_paths: 32_768,
            n_steps: 100,
            use_sobol: true,
            seed: 12345,
            brownian_bridge: false,
            aad_smooth_eps: 0.005,
        }
    }
}

/// Multi-asset correlated SLV basket model (`M >= 1` assets).
#[derive(Debug, Clone)]
pub struct MultiAssetSlvModel {
    /// Per-asset `HestonSLVProcess` (`spots`, `r`, `q`, Heston params, leverage `L(S, t)`).
    pub assets: Vec<HestonSLVProcess>,
    /// Spot-spot correlation matrix (`M x M`, symmetric positive definite, 1.0 on diagonal).
    pub spot_corr: Vec<f64>,
    /// Discount rate `r` (must match `assets[0].heston.r`).
    pub r: f64,
}

impl MultiAssetSlvModel {
    /// Construct and validate a correlated multi-asset Heston-SLV model.
    pub fn new(assets: Vec<HestonSLVProcess>, spot_corr: Vec<f64>) -> Result<Self, SlvError> {
        let m = assets.len();
        if m == 0 {
            return Err(SlvError::InvalidInput(
                "MultiAssetSlvModel requires >= 1 asset".to_string(),
            ));
        }
        if spot_corr.len() != m * m || spot_corr.iter().any(|x| !x.is_finite() || x.abs() > 1.0) {
            return Err(SlvError::InvalidInput(
                "spot_corr must be M x M row-major".to_string(),
            ));
        }
        for i in 0..m {
            if (spot_corr[i * m + i] - 1.0).abs() > 1e-10 {
                return Err(SlvError::InvalidInput(
                    "spot_corr diagonal must be 1.0".to_string(),
                ));
            }
            for j in 0..m {
                if (spot_corr[i * m + j] - spot_corr[j * m + i]).abs() > 1e-10 {
                    return Err(SlvError::InvalidInput(
                        "spot_corr must be symmetric".to_string(),
                    ));
                }
            }
        }
        let _ = cholesky(&spot_corr, m)?;
        let r = assets[0].heston.r;
        Ok(Self {
            assets,
            spot_corr,
            r,
        })
    }

    /// Convenience constructor for a single-asset Heston-SLV model.
    pub fn single(process: HestonSLVProcess) -> Result<Self, SlvError> {
        Self::new(vec![process], vec![1.0])
    }
}

/// Exotic payoff contracts priced by the multi-asset SLV Monte Carlo engine.
#[derive(Debug, Clone)]
pub enum ExoticPayoff {
    /// European vanilla Call/Put on asset 0 (used for SLV MC parity & AAD validation).
    Vanilla {
        /// Call or Put.
        opt_type: OptionType,
        /// Strike price `K > 0`.
        strike: f64,
        /// Expiry in years `T > 0`.
        expiry: f64,
    },
    /// Discrete-monitored single barrier option on asset 0.
    DiscreteBarrier {
        /// Call or Put.
        opt_type: OptionType,
        /// Barrier direction (`DownOut`, `DownIn`, `UpOut`, `UpIn`).
        kind: BarrierKind,
        /// Strike `K > 0`.
        strike: f64,
        /// Barrier level `B > 0`.
        barrier: f64,
        /// Cash rebate paid at expiry upon knock-out (for Out options).
        rebate: f64,
        /// Sorted monitoring times in `(0, expiry]`.
        monitoring_times: Vec<f64>,
        /// Maturity `T > 0`.
        expiry: f64,
    },
    /// Double No-Touch (DNT) paying `notional` at expiry if `L < S_t < U` across all monitoring dates.
    DoubleNoTouch {
        /// Lower knock-out barrier `L > 0`.
        lower_barrier: f64,
        /// Upper knock-out barrier `U > L`.
        upper_barrier: f64,
        /// Payoff notional (`> 0`).
        notional: f64,
        /// Monitoring times in `(0, expiry]`.
        monitoring_times: Vec<f64>,
        /// Maturity `T > 0`.
        expiry: f64,
    },
    /// Cliquet option summing locally capped/floored periodic returns, globally capped/floored at maturity.
    Cliquet {
        /// Reset dates `0 < t_1 < ... < t_K = expiry`.
        reset_times: Vec<f64>,
        /// Local periodic return floor (e.g. `-0.05`).
        local_floor: f64,
        /// Local periodic return cap (e.g. `0.08`).
        local_cap: f64,
        /// Global cumulative return floor (e.g. `0.0`).
        global_floor: f64,
        /// Global cumulative return cap (e.g. `0.30`).
        global_cap: f64,
        /// Notional (`> 0`).
        notional: f64,
    },
    /// Worst-of Autocallable / Phoenix Note across `M` assets.
    WorstOfPhoenix {
        /// Observation dates `0 < t_1 < ... < t_K = expiry`.
        obs_times: Vec<f64>,
        /// Autocall trigger level as fraction of initial spot (e.g. `1.00`).
        autocall_level: f64,
        /// Coupon barrier as fraction of initial spot (e.g. `0.75`).
        coupon_barrier: f64,
        /// Coupon amount per period as fraction of notional (e.g. `0.025`).
        coupon_rate: f64,
        /// True for Snowball / Memory Phoenix coupons.
        memory_coupon: bool,
        /// European/American-at-obs knock-in put barrier fraction (e.g. `0.65`).
        knock_in_barrier: f64,
        /// Put strike fraction at maturity if knocked in (e.g. `1.00`).
        put_strike_level: f64,
        /// Note notional (`> 0`).
        notional: f64,
    },
    /// Target Accrual Redemption Forward (TARF) on asset 0.
    Tarf {
        /// Fixing dates `0 < t_1 < ... < t_K`.
        fixing_times: Vec<f64>,
        /// Forward strike `K > 0`.
        strike: f64,
        /// Base notional per fixing (`> 0`).
        notional_per_fixing: f64,
        /// Accumulated positive intrinsic cap (`target_cap > 0`).
        target_cap: f64,
        /// Downside leverage multiplier when `S_t < K` (e.g. `2.0`).
        downside_leverage: f64,
        /// Optional European knock-in trigger below strike (`None` or `Some(trigger)`).
        downside_trigger: Option<f64>,
    },
}

impl ExoticPayoff {
    /// Final maturity horizon `T` of the exotic payoff.
    pub fn expiry(&self) -> Result<f64, SlvError> {
        let t = match self {
            Self::Vanilla { expiry, .. } => *expiry,
            Self::DiscreteBarrier { expiry, .. } => *expiry,
            Self::DoubleNoTouch { expiry, .. } => *expiry,
            Self::Cliquet { reset_times, .. } => *reset_times.last().ok_or_else(|| {
                SlvError::InvalidInput("Cliquet reset_times must be non-empty".to_string())
            })?,
            Self::WorstOfPhoenix { obs_times, .. } => *obs_times.last().ok_or_else(|| {
                SlvError::InvalidInput("WorstOfPhoenix obs_times must be non-empty".to_string())
            })?,
            Self::Tarf { fixing_times, .. } => *fixing_times.last().ok_or_else(|| {
                SlvError::InvalidInput("Tarf fixing_times must be non-empty".to_string())
            })?,
        };
        if !t.is_finite() || t <= 0.0 {
            return Err(SlvError::InvalidInput(
                "ExoticPayoff maturity must be positive and finite".to_string(),
            ));
        }
        Ok(t)
    }

    /// Observation times embedded in this contract.
    fn observation_times(&self) -> Vec<f64> {
        match self {
            Self::Vanilla { expiry, .. } => vec![*expiry],
            Self::DiscreteBarrier {
                monitoring_times, ..
            }
            | Self::DoubleNoTouch {
                monitoring_times, ..
            } => monitoring_times.clone(),
            Self::Cliquet { reset_times, .. } => reset_times.clone(),
            Self::WorstOfPhoenix { obs_times, .. } => obs_times.clone(),
            Self::Tarf { fixing_times, .. } => fixing_times.clone(),
        }
    }
}

/// Monte Carlo price + standard error + Pathwise / Reverse-Mode AAD Greeks.
#[derive(Debug, Clone, PartialEq)]
pub struct McGreeksResult {
    /// Monte Carlo present value estimate.
    pub price: f64,
    /// Pair-mean sample standard error (heuristic for deterministic QMC) (`std / sqrt(N_pairs)`).
    pub std_error: f64,
    /// Pathwise / Reverse-Mode AAD spot deltas `dV / dS_i` for each asset `i`.
    pub deltas: Vec<f64>,
    /// Parallel diffusion scale sensitivity in initial volatility units, freezing QE variance and drift.
    pub vegas: Vec<f64>,
    /// Cross-Gamma matrix `d^2V / (dS_i dS_j)` (`M x M`, computed via CRN pathwise-AAD adjoint sensitivities).
    pub cross_gamma: Vec<f64>,
}

/// Dual / Reverse-Mode AAD scalar node for exact pathwise adjoint differentiation.
#[derive(Debug, Clone, Copy)]
struct TapeNode {
    lhs: usize,
    rhs: usize,
    dl: f64,
    dr: f64,
}

/// Minimal zero-allocation-per-op Reverse-Mode AAD tape for pricing paths.
struct AadTape {
    recording: bool,
    nodes: Vec<TapeNode>,
    adjoints: Vec<f64>,
}

impl AadTape {
    fn with_capacity(cap: usize) -> Self {
        Self {
            recording: cap > 0,
            nodes: Vec::with_capacity(cap),
            adjoints: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.nodes.clear();
    }

    #[inline]
    fn leaf(&mut self) -> usize {
        if !self.recording {
            return 0;
        }
        let id = self.nodes.len();
        self.nodes.push(TapeNode {
            lhs: id,
            rhs: id,
            dl: 0.0,
            dr: 0.0,
        });
        id
    }

    #[inline]
    fn unary(&mut self, arg: usize, deriv: f64) -> usize {
        if !self.recording {
            return 0;
        }
        let id = self.nodes.len();
        self.nodes.push(TapeNode {
            lhs: arg,
            rhs: arg,
            dl: deriv,
            dr: 0.0,
        });
        id
    }

    #[inline]
    fn binary(&mut self, lhs: usize, rhs: usize, dl: f64, dr: f64) -> usize {
        if !self.recording {
            return 0;
        }
        let id = self.nodes.len();
        self.nodes.push(TapeNode { lhs, rhs, dl, dr });
        id
    }

    /// Run reverse sweep from scalar `output_id` with seed `1.0`.
    fn reverse_from(&mut self, output_id: usize) {
        let n = self.nodes.len();
        self.adjoints.resize(n, 0.0);
        self.adjoints.fill(0.0);
        if output_id < n {
            self.adjoints[output_id] = 1.0;
        }
        for id in (0..=output_id.min(n.saturating_sub(1))).rev() {
            let adj = self.adjoints[id];
            if adj == 0.0 {
                continue;
            }
            let node = self.nodes[id];
            if node.dl != 0.0 {
                self.adjoints[node.lhs] += adj * node.dl;
            }
            if node.dr != 0.0 {
                self.adjoints[node.rhs] += adj * node.dr;
            }
        }
    }
}

/// Active AAD tracked variable `(value, tape_id)`.
#[derive(Debug, Clone, Copy)]
struct AadVar {
    val: f64,
    id: usize,
}

#[inline]
fn aad_add(tape: &mut AadTape, a: AadVar, b: AadVar) -> AadVar {
    AadVar {
        val: a.val + b.val,
        id: tape.binary(a.id, b.id, 1.0, 1.0),
    }
}

#[inline]
fn aad_sub(tape: &mut AadTape, a: AadVar, b: AadVar) -> AadVar {
    AadVar {
        val: a.val - b.val,
        id: tape.binary(a.id, b.id, 1.0, -1.0),
    }
}

#[inline]
fn aad_mul(tape: &mut AadTape, a: AadVar, b: AadVar) -> AadVar {
    AadVar {
        val: a.val * b.val,
        id: tape.binary(a.id, b.id, b.val, a.val),
    }
}

#[inline]
fn aad_scale(tape: &mut AadTape, a: AadVar, c: f64) -> AadVar {
    AadVar {
        val: a.val * c,
        id: tape.unary(a.id, c),
    }
}

#[inline]
fn aad_add_const(tape: &mut AadTape, a: AadVar, c: f64) -> AadVar {
    AadVar {
        val: a.val + c,
        id: tape.unary(a.id, 1.0),
    }
}

#[inline]
fn aad_div_const(tape: &mut AadTape, a: AadVar, denom: f64) -> AadVar {
    aad_scale(tape, a, 1.0 / denom)
}

#[inline]
fn aad_exp(tape: &mut AadTape, a: AadVar) -> AadVar {
    let e = a.val.exp();
    AadVar {
        val: e,
        id: tape.unary(a.id, e),
    }
}

#[inline]
fn aad_max_zero(tape: &mut AadTape, a: AadVar) -> AadVar {
    if a.val > 0.0 {
        AadVar {
            val: a.val,
            id: tape.unary(a.id, 1.0),
        }
    } else {
        let leaf = tape.leaf();
        AadVar { val: 0.0, id: leaf }
    }
}

#[inline]
fn aad_min_two(tape: &mut AadTape, a: AadVar, b: AadVar) -> AadVar {
    if a.val <= b.val {
        AadVar {
            val: a.val,
            id: tape.unary(a.id, 1.0),
        }
    } else {
        AadVar {
            val: b.val,
            id: tape.unary(b.id, 1.0),
        }
    }
}

/// Smooth sigmoid step `~ 1_{x > 0}` with width `eps > 0` for AAD differentiation across barrier/digital kinks.
#[inline]
fn aad_smooth_step_gt(tape: &mut AadTape, x: AadVar, eps: f64) -> AadVar {
    let z = (x.val / eps).clamp(-40.0, 40.0);
    let sig = 1.0 / (1.0 + (-z).exp());
    let dsig_dx = sig * (1.0 - sig) / eps;
    AadVar {
        val: sig,
        id: tape.unary(x.id, dsig_dx),
    }
}

#[inline]
fn aad_ln(tape: &mut AadTape, a: AadVar) -> AadVar {
    let x = a.val.max(1e-15);
    AadVar {
        val: x.ln(),
        id: tape.unary(a.id, 1.0 / x),
    }
}

#[inline]
fn aad_div(tape: &mut AadTape, a: AadVar, b: AadVar) -> AadVar {
    let denom = if b.val.abs() > 1e-15 { b.val } else { 1e-15 };
    AadVar {
        val: a.val / denom,
        id: tape.binary(a.id, b.id, 1.0 / denom, -a.val / (denom * denom)),
    }
}

/// Brownian-bridge survival probability `1 - exp(-2 * ln(S_prev/B) * ln(S_curr/B) / (sig^2 * dt))`
/// fully tracked on the AAD tape wrt `s_prev`, `s_curr`, and `sig_var`.
#[inline]
fn aad_bb_survive(
    tape: &mut AadTape,
    s_prev: AadVar,
    s_curr: AadVar,
    barrier: f64,
    sig_var: AadVar,
    dt: f64,
) -> AadVar {
    let r_prev = aad_div_const(tape, s_prev, barrier);
    let r_curr = aad_div_const(tape, s_curr, barrier);
    let x_prev = aad_ln(tape, r_prev);
    let x_curr = aad_ln(tape, r_curr);
    let sig2 = aad_mul(tape, sig_var, sig_var);
    let denom = aad_scale(tape, sig2, dt.max(1e-12));
    let prod = aad_mul(tape, x_prev, x_curr);
    let num = aad_scale(tape, prod, -2.0);
    let exponent = aad_div(tape, num, denom);
    if exponent.val >= 0.0 {
        let leaf = tape.leaf();
        return AadVar { val: 0.0, id: leaf };
    }
    let p_hit = aad_exp(tape, exponent);
    let neg_p = aad_scale(tape, p_hit, -1.0);
    aad_add_const(tape, neg_p, 1.0)
}

/// Multi-threaded Sobol QMC + Antithetic + Reverse-Mode AAD pricing engine for `MultiAssetSlvModel`.
pub struct SlvMonteCarloEngine;

impl SlvMonteCarloEngine {
    fn prepare_grid(
        payoff: &ExoticPayoff,
        cfg: McConfig,
    ) -> Result<(Vec<f64>, Vec<bool>), SlvError> {
        if cfg.n_paths < 16
            || cfg.n_steps < 2
            || !cfg.aad_smooth_eps.is_finite()
            || cfg.aad_smooth_eps <= 0.0
        {
            return Err(SlvError::InvalidInput(
                "Invalid McConfig parameters".to_string(),
            ));
        }
        let expiry = payoff.expiry()?;

        match payoff {
            ExoticPayoff::Vanilla { strike, .. } => {
                if !strike.is_finite() || *strike <= 0.0 {
                    return Err(SlvError::InvalidInput(
                        "Vanilla strike must be > 0".to_string(),
                    ));
                }
            }
            ExoticPayoff::DiscreteBarrier {
                strike,
                barrier,
                rebate,
                monitoring_times,
                ..
            } => {
                if !strike.is_finite()
                    || !barrier.is_finite()
                    || !rebate.is_finite()
                    || *strike <= 0.0
                    || *barrier <= 0.0
                    || *rebate < 0.0
                    || monitoring_times.is_empty()
                {
                    return Err(SlvError::InvalidInput(
                        "Invalid DiscreteBarrier parameters".to_string(),
                    ));
                }
            }
            ExoticPayoff::DoubleNoTouch {
                lower_barrier,
                upper_barrier,
                notional,
                monitoring_times,
                ..
            } => {
                if !lower_barrier.is_finite()
                    || !upper_barrier.is_finite()
                    || !notional.is_finite()
                    || *lower_barrier <= 0.0
                    || *upper_barrier <= *lower_barrier
                    || *notional <= 0.0
                    || monitoring_times.is_empty()
                {
                    return Err(SlvError::InvalidInput(
                        "Invalid DoubleNoTouch parameters".to_string(),
                    ));
                }
            }
            ExoticPayoff::Cliquet {
                reset_times,
                local_floor,
                local_cap,
                global_floor,
                global_cap,
                notional,
            } => {
                if [local_floor, local_cap, global_floor, global_cap, notional]
                    .iter()
                    .any(|v| !v.is_finite())
                    || reset_times.is_empty()
                    || local_cap < local_floor
                    || global_cap < global_floor
                    || *notional <= 0.0
                {
                    return Err(SlvError::InvalidInput(
                        "Invalid Cliquet parameters".to_string(),
                    ));
                }
            }
            ExoticPayoff::WorstOfPhoenix {
                obs_times,
                autocall_level,
                coupon_barrier,
                knock_in_barrier,
                notional,
                coupon_rate,
                put_strike_level,
                ..
            } => {
                if [
                    notional,
                    coupon_rate,
                    put_strike_level,
                    autocall_level,
                    coupon_barrier,
                    knock_in_barrier,
                ]
                .iter()
                .any(|v| !v.is_finite())
                    || *put_strike_level <= 0.0
                    || *coupon_rate < 0.0
                    || obs_times.is_empty()
                    || *autocall_level <= 0.0
                    || *coupon_barrier <= 0.0
                    || *knock_in_barrier <= 0.0
                    || *notional <= 0.0
                {
                    return Err(SlvError::InvalidInput(
                        "Invalid WorstOfPhoenix parameters".to_string(),
                    ));
                }
            }
            ExoticPayoff::Tarf {
                fixing_times,
                strike,
                notional_per_fixing,
                target_cap,
                downside_leverage,
                downside_trigger,
            } => {
                if [strike, notional_per_fixing, target_cap, downside_leverage]
                    .iter()
                    .any(|v| !v.is_finite())
                    || downside_trigger.is_some_and(|x| !x.is_finite() || x <= 0.0 || x > *strike)
                    || fixing_times.is_empty()
                    || *strike <= 0.0
                    || *notional_per_fixing <= 0.0
                    || *target_cap <= 0.0
                    || *downside_leverage < 0.0
                {
                    return Err(SlvError::InvalidInput(
                        "Invalid TARF parameters".to_string(),
                    ));
                }
            }
        }

        let obs_times = payoff.observation_times();
        let tol = 16.0 * f64::EPSILON * expiry;
        if obs_times
            .iter()
            .any(|t| !t.is_finite() || *t <= tol || *t > expiry)
            || obs_times.windows(2).any(|w| w[1] - w[0] <= tol)
        {
            return Err(SlvError::InvalidInput(
                "Observation dates must increase in (0, expiry]".into(),
            ));
        }
        let mut grid_times: Vec<_> = (0..=cfg.n_steps)
            .map(|k| expiry * (k as f64 / cfg.n_steps as f64))
            .collect();
        grid_times.extend_from_slice(&obs_times);
        grid_times.sort_by(f64::total_cmp);
        grid_times.dedup_by(|a, b| (*a - *b).abs() <= tol);
        let continuous = cfg.brownian_bridge
            && matches!(
                payoff,
                ExoticPayoff::DiscreteBarrier { .. } | ExoticPayoff::DoubleNoTouch { .. }
            );
        let mut obs_step_flags = vec![continuous; grid_times.len()];
        for t in obs_times {
            let i = grid_times.partition_point(|x| *x < t - tol);
            obs_step_flags[i] = true;
        }
        Ok((grid_times, obs_step_flags))
    }

    /// Price an `ExoticPayoff` without AAD smoothing/tape overhead, returning `(price, std_error)`.
    pub fn price(
        model: &MultiAssetSlvModel,
        payoff: &ExoticPayoff,
        cfg: McConfig,
    ) -> Result<(f64, f64), SlvError> {
        let m = model.assets.len();
        let (grid_times, obs_step_flags) = Self::prepare_grid(payoff, cfg)?;
        let chol = cholesky(&model.spot_corr, m)?;
        let spots_base: Vec<f64> = model.assets.iter().map(|a| a.heston.spot).collect();
        let v0_base: Vec<f64> = model.assets.iter().map(|a| a.heston.v0).collect();
        let res = Self::eval_pass(
            model,
            &chol,
            payoff,
            &grid_times,
            &obs_step_flags,
            &spots_base,
            &v0_base,
            cfg,
            false,
        )?;
        Ok((res.price, res.std_error))
    }

    /// Price an `ExoticPayoff` and compute Price, Standard Error, and Reverse-Mode AAD Delta, Vega, Cross-Gamma.
    pub fn price_with_greeks(
        model: &MultiAssetSlvModel,
        payoff: &ExoticPayoff,
        cfg: McConfig,
    ) -> Result<McGreeksResult, SlvError> {
        let m = model.assets.len();
        let (grid_times, obs_step_flags) = Self::prepare_grid(payoff, cfg)?;

        let chol = cholesky(&model.spot_corr, m)?;
        let spots_base: Vec<f64> = model.assets.iter().map(|a| a.heston.spot).collect();
        let v0_base: Vec<f64> = model.assets.iter().map(|a| a.heston.v0).collect();

        // Primary pass: Price + StdError + Pathwise/AAD Deltas and Vegas
        let base_eval = Self::eval_pass(
            model,
            &chol,
            payoff,
            &grid_times,
            &obs_step_flags,
            &spots_base,
            &v0_base,
            cfg,
            true,
        )?;

        // Cross-Gamma matrix via CRN central differences of Reverse-Mode AAD Deltas:
        // d(Delta_i)/dS_j = (Delta_i(S_j + h_j) - Delta_i(S_j - h_j)) / (2 * h_j)
        // Symmetrized across (i, j) so Hessian is exact and noise-minimized.
        let mut cross_gamma = vec![0.0_f64; m * m];
        for j in 0..m {
            let hj = 0.005 * spots_base[j];
            let mut s_up = spots_base.clone();
            let mut s_dn = spots_base.clone();
            s_up[j] += hj;
            s_dn[j] -= hj;
            let eval_up = Self::eval_pass(
                model,
                &chol,
                payoff,
                &grid_times,
                &obs_step_flags,
                &s_up,
                &v0_base,
                cfg,
                true,
            )?;
            let eval_dn = Self::eval_pass(
                model,
                &chol,
                payoff,
                &grid_times,
                &obs_step_flags,
                &s_dn,
                &v0_base,
                cfg,
                true,
            )?;
            for i in 0..m {
                cross_gamma[i * m + j] = (eval_up.deltas[i] - eval_dn.deltas[i]) / (2.0 * hj);
            }
        }
        // Symmetrize cross terms
        for i in 0..m {
            for j in (i + 1)..m {
                let avg = 0.5 * (cross_gamma[i * m + j] + cross_gamma[j * m + i]);
                cross_gamma[i * m + j] = avg;
                cross_gamma[j * m + i] = avg;
            }
        }

        Ok(McGreeksResult {
            price: base_eval.price,
            std_error: base_eval.std_error,
            deltas: base_eval.deltas,
            vegas: base_eval.vegas,
            cross_gamma,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_pass(
        model: &MultiAssetSlvModel,
        chol: &[f64],
        payoff: &ExoticPayoff,
        grid_times: &[f64],
        obs_step_flags: &[bool],
        spots_override: &[f64],
        v0_override: &[f64],
        cfg: McConfig,
        compute_aad: bool,
    ) -> Result<McGreeksResult, SlvError> {
        let m = model.assets.len();
        let n_steps = grid_times.len() - 1;
        let half_paths = cfg.n_paths.div_ceil(2);
        let n_threads = default_num_threads();

        // Dimension per path: 2 normals per asset per step (spot + variance)
        let qmc_dim = n_steps * m * 2;
        let use_sobol = cfg.use_sobol && qmc_dim <= 320;

        // Precompute step-invariant QE constants per (step, asset)
        let mut step_consts = Vec::with_capacity(n_steps * m);
        for step in 1..=n_steps {
            let dt = grid_times[step] - grid_times[step - 1];
            for asset in &model.assets {
                step_consts.push(QeStepConsts::new(&asset.heston, dt));
            }
        }

        struct ThreadAccum {
            count: f64,
            mean: f64,
            m2: f64,
            sum_delta: Vec<f64>,
            sum_vega: Vec<f64>,
        }

        let accums = parallel_for_chunks(half_paths, n_threads, |_tid, start, end| {
            let mut sobol = if use_sobol {
                let mut sg = SobolGenerator::new(qmc_dim)?;
                sg.seek(start as u64);
                Some(sg)
            } else {
                None
            };
            let mut sobol_u = if use_sobol {
                vec![0.0_f64; qmc_dim]
            } else {
                Vec::new()
            };
            let mut z_indep_s = vec![0.0_f64; m];
            let mut z_corr_s = vec![0.0_f64; m];
            let mut z_v = vec![0.0_f64; m];

            let mut tape = AadTape::with_capacity(if compute_aad {
                n_steps * m * 16 + 128
            } else {
                0
            });
            let (mut mean, mut m2) = (0.0, 0.0);
            let mut sum_delta = vec![0.0_f64; m];
            let mut sum_vega = vec![0.0_f64; m];

            // Pre-build normal step buffer and per-asset scratch buffers once per thread
            let mut normals_buf = vec![0.0_f64; n_steps * m * 2];
            let mut s_vars = vec![AadVar { val: 0.0, id: 0 }; m];
            let mut s0_ids = vec![0usize; m];
            let mut sig0_vars = vec![AadVar { val: 0.0, id: 0 }; m];
            let mut v_cur = vec![0.0_f64; m];
            let mut s_prev_vars = vec![AadVar { val: 0.0, id: 0 }; m];

            for p_idx in start..end {
                if let Some(ref mut sg) = sobol {
                    sg.next_point(&mut sobol_u);
                    for (dst, &u) in normals_buf.iter_mut().zip(sobol_u.iter()) {
                        *dst = norm_inv_cdf(u)?;
                    }
                } else {
                    let mut rng = Xoshiro256PlusPlus::new(
                        cfg.seed ^ ((p_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                    );
                    let mut idx = 0usize;
                    while idx + 1 < normals_buf.len() {
                        let (z1, z2) = rng.next_normal_pair();
                        normals_buf[idx] = z1;
                        normals_buf[idx + 1] = z2;
                        idx += 2;
                    }
                    if idx < normals_buf.len() {
                        normals_buf[idx] = rng.next_normal_pair().0;
                    }
                }

                let mut pair_pv = 0.0_f64;
                for &sign in &[1.0_f64, -1.0_f64] {
                    tape.clear();
                    for a in 0..m {
                        let s_id = tape.leaf();
                        let sig0_id = tape.leaf();
                        s0_ids[a] = s_id;
                        s_vars[a] = AadVar {
                            val: spots_override[a],
                            id: s_id,
                        };
                        sig0_vars[a] = AadVar {
                            val: v0_override[a].sqrt(),
                            id: sig0_id,
                        };
                        v_cur[a] = v0_override[a];
                    }

                    // Path state variables for exotic payoffs
                    let mut alive_prob = AadVar {
                        val: 1.0,
                        id: tape.leaf(),
                    };
                    let mut knocked_in = AadVar {
                        val: 0.0,
                        id: tape.leaf(),
                    };
                    let mut prev_s0 = s_vars[0];
                    let mut cliquet_sum = AadVar {
                        val: 0.0,
                        id: tape.leaf(),
                    };
                    let mut phoenix_pv = AadVar {
                        val: 0.0,
                        id: tape.leaf(),
                    };
                    let mut phoenix_alive = AadVar {
                        val: 1.0,
                        id: tape.leaf(),
                    };
                    let mut phoenix_unpaid_coupons = AadVar {
                        val: 0.0,
                        id: tape.leaf(),
                    };
                    let mut tarf_accrued = AadVar {
                        val: 0.0,
                        id: tape.leaf(),
                    };
                    let mut tarf_uncapped = AadVar {
                        val: 0.0,
                        id: tape.leaf(),
                    };
                    let mut tarf_pv = AadVar {
                        val: 0.0,
                        id: tape.leaf(),
                    };
                    let mut tarf_alive = AadVar {
                        val: 1.0,
                        id: tape.leaf(),
                    };
                    let mut rebate_pv = AadVar {
                        val: 0.0,
                        id: tape.leaf(),
                    };

                    let mut offset = 0usize;
                    for step in 1..=n_steps {
                        let t_prev = grid_times[step - 1];
                        let t_curr = grid_times[step];
                        let dt = t_curr - t_prev;

                        for a in 0..m {
                            z_v[a] = sign * normals_buf[offset + 2 * a];
                            z_indep_s[a] = sign * normals_buf[offset + 2 * a + 1];
                        }
                        offset += 2 * m;

                        // Correlate spot normals via Cholesky L: z_corr_s = L * z_indep_s
                        for a in 0..m {
                            let mut acc = 0.0;
                            for b in 0..=a {
                                acc += chol[a * m + b] * z_indep_s[b];
                            }
                            z_corr_s[a] = acc;
                        }

                        let mut step_sig0_scale = 0.0_f64;
                        for a in 0..m {
                            s_prev_vars[a] = s_vars[a];
                            let (lev, dlev) = model.assets[a]
                                .leverage
                                .eval_with_slope(s_vars[a].val, t_prev);
                            let v_old = v_cur[a].max(0.0);

                            // Exact Andersen (2008) QE variance + martingale-corrected log-spot step
                            let sc = &step_consts[(step - 1) * m + a];
                            // Rotate each independent residual against the correlated spot
                            // driver, preserving the requested instantaneous spot covariance.
                            let c = sc.one_minus_rho2.sqrt();
                            let zv = sc.rho * z_corr_s[a] + c * z_v[a];
                            let zp = c * z_corr_s[a] - sc.rho * z_v[a];
                            let (v_next, drift_const, lin_term, quad_term) =
                                sc.step(v_old, lev, zv, zp);
                            if a == 0 {
                                let v_avg = 0.5 * (v_old + v_next).max(1e-8);
                                step_sig0_scale = lev * (v_avg / v0_override[0]).sqrt();
                            }

                            // Scale volatility terms by `scale = sig0_vars[a] / sqrt(v0_override[a])`
                            // for parallel diffusion risk with variance and QE drift frozen.
                            let scale_var =
                                aad_div_const(&mut tape, sig0_vars[a], v0_override[a].sqrt());
                            let scale2_var = aad_mul(&mut tape, scale_var, scale_var);
                            let lin_var = aad_scale(&mut tape, scale_var, lin_term);
                            let quad_var = aad_scale(&mut tape, scale2_var, quad_term);
                            let vol_sum = aad_add(&mut tape, lin_var, quad_var);
                            let mut exponent = aad_add_const(&mut tape, vol_sum, drift_const);
                            if compute_aad && dlev != 0.0 {
                                let h = lev * 1e-5;
                                let log_step = |l| {
                                    let (_, d, b, q) = sc.step(v_old, l, zv, zp);
                                    d + b + q
                                };
                                let slope =
                                    dlev * (log_step(lev + h) - log_step(lev - h)) / (2.0 * h);
                                exponent.id = tape.binary(exponent.id, s_vars[a].id, 1.0, slope);
                            }
                            let exp_factor = aad_exp(&mut tape, exponent);
                            s_vars[a] = aad_mul(&mut tape, s_vars[a], exp_factor);
                            v_cur[a] = v_next;
                        }

                        // Apply monitoring / fixing / autocall events at observation steps
                        if obs_step_flags[step] {
                            let df_t = (-model.r * t_curr).exp();
                            match payoff {
                                ExoticPayoff::Vanilla { .. } => {}
                                ExoticPayoff::DiscreteBarrier {
                                    kind,
                                    barrier,
                                    rebate,
                                    ..
                                } => {
                                    let eps = cfg.aad_smooth_eps * spots_override[0];
                                    let s0_var = s_vars[0];
                                    let s0_prev = s_prev_vars[0];
                                    let is_out =
                                        matches!(kind, BarrierKind::DownOut | BarrierKind::UpOut);
                                    let step_survive = match kind {
                                        BarrierKind::DownOut | BarrierKind::DownIn => {
                                            if cfg.brownian_bridge {
                                                if s0_prev.val > *barrier && s0_var.val > *barrier {
                                                    let sig_eff_var = aad_scale(
                                                        &mut tape,
                                                        sig0_vars[0],
                                                        step_sig0_scale,
                                                    );
                                                    aad_bb_survive(
                                                        &mut tape,
                                                        s0_prev,
                                                        s0_var,
                                                        *barrier,
                                                        sig_eff_var,
                                                        dt,
                                                    )
                                                } else {
                                                    let leaf = tape.leaf();
                                                    AadVar { val: 0.0, id: leaf }
                                                }
                                            } else {
                                                let diff =
                                                    aad_add_const(&mut tape, s0_var, -*barrier);
                                                if compute_aad {
                                                    aad_smooth_step_gt(&mut tape, diff, eps)
                                                } else {
                                                    let leaf = tape.leaf();
                                                    AadVar {
                                                        val: if s0_var.val > *barrier {
                                                            1.0
                                                        } else {
                                                            0.0
                                                        },
                                                        id: leaf,
                                                    }
                                                }
                                            }
                                        }
                                        BarrierKind::UpOut | BarrierKind::UpIn => {
                                            if cfg.brownian_bridge {
                                                if s0_prev.val < *barrier && s0_var.val < *barrier {
                                                    let sig_eff_var = aad_scale(
                                                        &mut tape,
                                                        sig0_vars[0],
                                                        step_sig0_scale,
                                                    );
                                                    aad_bb_survive(
                                                        &mut tape,
                                                        s0_prev,
                                                        s0_var,
                                                        *barrier,
                                                        sig_eff_var,
                                                        dt,
                                                    )
                                                } else {
                                                    let leaf = tape.leaf();
                                                    AadVar { val: 0.0, id: leaf }
                                                }
                                            } else {
                                                let neg_s0 = aad_scale(&mut tape, s0_var, -1.0);
                                                let diff =
                                                    aad_add_const(&mut tape, neg_s0, *barrier);
                                                if compute_aad {
                                                    aad_smooth_step_gt(&mut tape, diff, eps)
                                                } else {
                                                    let leaf = tape.leaf();
                                                    AadVar {
                                                        val: if s0_var.val < *barrier {
                                                            1.0
                                                        } else {
                                                            0.0
                                                        },
                                                        id: leaf,
                                                    }
                                                }
                                            }
                                        }
                                    };
                                    let new_alive = aad_mul(&mut tape, alive_prob, step_survive);
                                    if is_out && *rebate > 0.0 {
                                        let ko_step = aad_sub(&mut tape, alive_prob, new_alive);
                                        let df_exp = (-model.r * grid_times[n_steps]).exp();
                                        let reb_step =
                                            aad_scale(&mut tape, ko_step, *rebate * df_exp);
                                        rebate_pv = aad_add(&mut tape, rebate_pv, reb_step);
                                    }
                                    alive_prob = new_alive;
                                }
                                ExoticPayoff::DoubleNoTouch {
                                    lower_barrier,
                                    upper_barrier,
                                    ..
                                } => {
                                    let eps = cfg.aad_smooth_eps * spots_override[0];
                                    let s0_var = s_vars[0];
                                    let s0_prev = s_prev_vars[0];
                                    if cfg.brownian_bridge {
                                        if s0_prev.val > *lower_barrier
                                            && s0_prev.val < *upper_barrier
                                            && s0_var.val > *lower_barrier
                                            && s0_var.val < *upper_barrier
                                        {
                                            let sig_eff_var =
                                                aad_scale(&mut tape, sig0_vars[0], step_sig0_scale);
                                            let surv_l = aad_bb_survive(
                                                &mut tape,
                                                s0_prev,
                                                s0_var,
                                                *lower_barrier,
                                                sig_eff_var,
                                                dt,
                                            );
                                            let surv_u = aad_bb_survive(
                                                &mut tape,
                                                s0_prev,
                                                s0_var,
                                                *upper_barrier,
                                                sig_eff_var,
                                                dt,
                                            );
                                            let surv = aad_mul(&mut tape, surv_l, surv_u);
                                            alive_prob = aad_mul(&mut tape, alive_prob, surv);
                                        } else {
                                            alive_prob = AadVar {
                                                val: 0.0,
                                                id: tape.leaf(),
                                            };
                                        }
                                    } else {
                                        let above_l =
                                            aad_add_const(&mut tape, s0_var, -*lower_barrier);
                                        let neg_s0 = aad_scale(&mut tape, s0_var, -1.0);
                                        let below_u =
                                            aad_add_const(&mut tape, neg_s0, *upper_barrier);
                                        let ind_l = if compute_aad {
                                            aad_smooth_step_gt(&mut tape, above_l, eps)
                                        } else {
                                            let leaf = tape.leaf();
                                            AadVar {
                                                val: if s0_var.val > *lower_barrier {
                                                    1.0
                                                } else {
                                                    0.0
                                                },
                                                id: leaf,
                                            }
                                        };
                                        let ind_u = if compute_aad {
                                            aad_smooth_step_gt(&mut tape, below_u, eps)
                                        } else {
                                            let leaf = tape.leaf();
                                            AadVar {
                                                val: if s0_var.val < *upper_barrier {
                                                    1.0
                                                } else {
                                                    0.0
                                                },
                                                id: leaf,
                                            }
                                        };
                                        let surv = aad_mul(&mut tape, ind_l, ind_u);
                                        alive_prob = aad_mul(&mut tape, alive_prob, surv);
                                    }
                                }
                                ExoticPayoff::Cliquet {
                                    local_floor,
                                    local_cap,
                                    ..
                                } => {
                                    let s0_var = s_vars[0];
                                    // Periodic return: S_curr / S_prev - 1
                                    // Note: exact quotient S_curr / S_prev in AAD:
                                    let inv_prev = 1.0 / prev_s0.val;
                                    let ratio_id = tape.binary(
                                        s0_var.id,
                                        prev_s0.id,
                                        inv_prev,
                                        -s0_var.val * inv_prev * inv_prev,
                                    );
                                    let ret_var = AadVar {
                                        val: s0_var.val * inv_prev - 1.0,
                                        id: tape.unary(ratio_id, 1.0),
                                    };
                                    // Clamp to [local_floor, local_cap]: max(0, ret - floor) + floor - max(0, ret - cap)
                                    let ret_above_fl =
                                        aad_add_const(&mut tape, ret_var, -*local_floor);
                                    let above_fl = aad_max_zero(&mut tape, ret_above_fl);
                                    let floored = aad_add_const(&mut tape, above_fl, *local_floor);
                                    let ret_above_cap =
                                        aad_add_const(&mut tape, ret_var, -*local_cap);
                                    let excess_cap = aad_max_zero(&mut tape, ret_above_cap);
                                    let capped = aad_sub(&mut tape, floored, excess_cap);
                                    cliquet_sum = aad_add(&mut tape, cliquet_sum, capped);
                                    prev_s0 = s0_var;
                                }
                                ExoticPayoff::WorstOfPhoenix {
                                    autocall_level,
                                    coupon_barrier,
                                    coupon_rate,
                                    memory_coupon,
                                    knock_in_barrier,
                                    put_strike_level,
                                    notional,
                                    ..
                                } => {
                                    // Compute worst-of normalized performance W_t = min_a (S_{a,t} / S_{a,0_ref})
                                    let mut worst = aad_div_const(
                                        &mut tape,
                                        s_vars[0],
                                        model.assets[0].heston.spot,
                                    );
                                    for (a, &sv) in s_vars.iter().enumerate().take(m).skip(1) {
                                        let perf_a = aad_div_const(
                                            &mut tape,
                                            sv,
                                            model.assets[a].heston.spot,
                                        );
                                        worst = aad_min_two(&mut tape, worst, perf_a);
                                    }
                                    let eps = cfg.aad_smooth_eps;
                                    // Knock-in indicator (if worst < knock_in_barrier)
                                    let neg_worst = aad_scale(&mut tape, worst, -1.0);
                                    let ki_diff =
                                        aad_add_const(&mut tape, neg_worst, *knock_in_barrier);
                                    let ki_ind = if compute_aad {
                                        aad_smooth_step_gt(&mut tape, ki_diff, eps)
                                    } else {
                                        let leaf = tape.leaf();
                                        AadVar {
                                            val: if worst.val < *knock_in_barrier {
                                                1.0
                                            } else {
                                                0.0
                                            },
                                            id: leaf,
                                        }
                                    };
                                    // knocked_in = 1 - (1 - knocked_in) * (1 - ki_ind)
                                    let neg_ki = aad_scale(&mut tape, ki_ind, -1.0);
                                    let one_minus_ki = aad_add_const(&mut tape, neg_ki, 1.0);
                                    let neg_prev_ki = aad_scale(&mut tape, knocked_in, -1.0);
                                    let one_minus_prev = aad_add_const(&mut tape, neg_prev_ki, 1.0);
                                    let surv_ki = aad_mul(&mut tape, one_minus_prev, one_minus_ki);
                                    let neg_surv = aad_scale(&mut tape, surv_ki, -1.0);
                                    knocked_in = aad_add_const(&mut tape, neg_surv, 1.0);

                                    // Coupon trigger: worst >= coupon_barrier
                                    let cpn_diff =
                                        aad_add_const(&mut tape, worst, -*coupon_barrier);
                                    let cpn_ind = if compute_aad {
                                        aad_smooth_step_gt(&mut tape, cpn_diff, eps)
                                    } else {
                                        let leaf = tape.leaf();
                                        AadVar {
                                            val: if worst.val >= *coupon_barrier {
                                                1.0
                                            } else {
                                                0.0
                                            },
                                            id: leaf,
                                        }
                                    };
                                    let paid = if *memory_coupon {
                                        let due =
                                            aad_add_const(&mut tape, phoenix_unpaid_coupons, 1.0);
                                        let paid = aad_mul(&mut tape, due, cpn_ind);
                                        phoenix_unpaid_coupons = aad_sub(&mut tape, due, paid);
                                        paid
                                    } else {
                                        cpn_ind
                                    };
                                    let alive_cpn = aad_mul(&mut tape, phoenix_alive, paid);
                                    let cpn_amt = aad_scale(
                                        &mut tape,
                                        alive_cpn,
                                        *notional * *coupon_rate * df_t,
                                    );
                                    phoenix_pv = aad_add(&mut tape, phoenix_pv, cpn_amt);

                                    // Autocall trigger (if not final step)
                                    let is_final = step == n_steps;
                                    if !is_final {
                                        let ac_diff =
                                            aad_add_const(&mut tape, worst, -*autocall_level);
                                        let ac_ind = if compute_aad {
                                            aad_smooth_step_gt(&mut tape, ac_diff, eps)
                                        } else {
                                            let leaf = tape.leaf();
                                            AadVar {
                                                val: if worst.val >= *autocall_level {
                                                    1.0
                                                } else {
                                                    0.0
                                                },
                                                id: leaf,
                                            }
                                        };
                                        let ac_prob = aad_mul(&mut tape, phoenix_alive, ac_ind);
                                        let ac_redemp =
                                            aad_scale(&mut tape, ac_prob, *notional * df_t);
                                        phoenix_pv = aad_add(&mut tape, phoenix_pv, ac_redemp);
                                        let neg_ac = aad_scale(&mut tape, ac_ind, -1.0);
                                        let cont = aad_add_const(&mut tape, neg_ac, 1.0);
                                        phoenix_alive = aad_mul(&mut tape, phoenix_alive, cont);
                                    } else {
                                        // Final maturity redemption on surviving phoenix_alive
                                        let neg_w = aad_scale(&mut tape, worst, -1.0);
                                        let put_arg =
                                            aad_add_const(&mut tape, neg_w, *put_strike_level);
                                        let put_loss = aad_max_zero(&mut tape, put_arg);
                                        let ki_loss = aad_mul(&mut tape, knocked_in, put_loss);
                                        let neg_loss = aad_scale(&mut tape, ki_loss, -1.0);
                                        let redemp_frac = aad_add_const(&mut tape, neg_loss, 1.0);
                                        let mat_weight =
                                            aad_mul(&mut tape, phoenix_alive, redemp_frac);
                                        let mat_pay =
                                            aad_scale(&mut tape, mat_weight, *notional * df_t);
                                        phoenix_pv = aad_add(&mut tape, phoenix_pv, mat_pay);
                                    }
                                }
                                ExoticPayoff::Tarf {
                                    strike,
                                    notional_per_fixing,
                                    target_cap,
                                    downside_leverage,
                                    downside_trigger,
                                    ..
                                } => {
                                    let s0_var = s_vars[0];
                                    let pos_arg = aad_add_const(&mut tape, s0_var, -*strike);
                                    let pos_gain = aad_max_zero(&mut tape, pos_arg);
                                    let neg_s0 = aad_scale(&mut tape, s0_var, -1.0);
                                    let neg_arg = aad_add_const(&mut tape, neg_s0, *strike);
                                    let neg_loss = aad_max_zero(&mut tape, neg_arg);

                                    // Remaining target room = max(0, target_cap - tarf_accrued)
                                    let neg_acc = aad_scale(&mut tape, tarf_accrued, -1.0);
                                    let rem_arg = aad_add_const(&mut tape, neg_acc, *target_cap);
                                    let rem_cap = aad_max_zero(&mut tape, rem_arg);
                                    // Capped positive intrinsic at this fixing: min(pos_gain, rem_cap)
                                    let capped_gain = aad_min_two(&mut tape, pos_gain, rem_cap);
                                    let eff_gain = aad_mul(&mut tape, tarf_alive, capped_gain);

                                    // Downside loss (optionally gated by EKI trigger)
                                    let eff_loss_raw = if let Some(trig) = downside_trigger {
                                        let eps = cfg.aad_smooth_eps * spots_override[0];
                                        let neg_s = aad_scale(&mut tape, s0_var, -1.0);
                                        let trig_diff = aad_add_const(&mut tape, neg_s, *trig);
                                        let trig_ind = if compute_aad {
                                            aad_smooth_step_gt(&mut tape, trig_diff, eps)
                                        } else {
                                            let leaf = tape.leaf();
                                            AadVar {
                                                val: if s0_var.val < *trig { 1.0 } else { 0.0 },
                                                id: leaf,
                                            }
                                        };
                                        aad_mul(&mut tape, neg_loss, trig_ind)
                                    } else {
                                        neg_loss
                                    };
                                    let alive_loss = aad_mul(&mut tape, tarf_alive, eff_loss_raw);
                                    let eff_loss =
                                        aad_scale(&mut tape, alive_loss, *downside_leverage);
                                    let net_cf = aad_sub(&mut tape, eff_gain, eff_loss);
                                    let pv_cf =
                                        aad_scale(&mut tape, net_cf, *notional_per_fixing * df_t);
                                    tarf_pv = aad_add(&mut tape, tarf_pv, pv_cf);

                                    tarf_accrued = aad_add(&mut tape, tarf_accrued, eff_gain);
                                    // Knock-out trigger uses uncapped cumulative gain so hitting/exceeding
                                    // target_cap cleanly produces rem_after < 0 (still_alive -> 0 instead of 0.5).
                                    let uncapped_gain = aad_mul(&mut tape, tarf_alive, pos_gain);
                                    tarf_uncapped =
                                        aad_add(&mut tape, tarf_uncapped, uncapped_gain);
                                    let eps = cfg.aad_smooth_eps * *target_cap;
                                    let neg_uncapped = aad_scale(&mut tape, tarf_uncapped, -1.0);
                                    let rem_after =
                                        aad_add_const(&mut tape, neg_uncapped, *target_cap);
                                    let still_alive = if compute_aad {
                                        aad_smooth_step_gt(&mut tape, rem_after, eps)
                                    } else {
                                        let leaf = tape.leaf();
                                        AadVar {
                                            val: if tarf_uncapped.val < *target_cap {
                                                1.0
                                            } else {
                                                0.0
                                            },
                                            id: leaf,
                                        }
                                    };
                                    tarf_alive = aad_mul(&mut tape, tarf_alive, still_alive);
                                }
                            }
                        }
                    }

                    // Terminal PV assembly
                    let df_exp = (-model.r * grid_times[n_steps]).exp();
                    let pv_var = match payoff {
                        ExoticPayoff::Vanilla {
                            opt_type, strike, ..
                        } => {
                            let intr = match opt_type {
                                OptionType::Call => {
                                    let arg = aad_add_const(&mut tape, s_vars[0], -*strike);
                                    aad_max_zero(&mut tape, arg)
                                }
                                OptionType::Put => {
                                    let neg_s = aad_scale(&mut tape, s_vars[0], -1.0);
                                    let arg = aad_add_const(&mut tape, neg_s, *strike);
                                    aad_max_zero(&mut tape, arg)
                                }
                            };
                            aad_scale(&mut tape, intr, df_exp)
                        }
                        ExoticPayoff::DiscreteBarrier {
                            opt_type,
                            kind,
                            strike,
                            rebate,
                            ..
                        } => {
                            let intr = match opt_type {
                                OptionType::Call => {
                                    let arg = aad_add_const(&mut tape, s_vars[0], -*strike);
                                    aad_max_zero(&mut tape, arg)
                                }
                                OptionType::Put => {
                                    let neg_s = aad_scale(&mut tape, s_vars[0], -1.0);
                                    let arg = aad_add_const(&mut tape, neg_s, *strike);
                                    aad_max_zero(&mut tape, arg)
                                }
                            };
                            let weight = match kind {
                                BarrierKind::DownOut | BarrierKind::UpOut => alive_prob,
                                BarrierKind::DownIn | BarrierKind::UpIn => {
                                    if *rebate > 0.0 {
                                        let reb_in =
                                            aad_scale(&mut tape, alive_prob, *rebate * df_exp);
                                        rebate_pv = aad_add(&mut tape, rebate_pv, reb_in);
                                    }
                                    let neg_a = aad_scale(&mut tape, alive_prob, -1.0);
                                    aad_add_const(&mut tape, neg_a, 1.0)
                                }
                            };
                            let weighted_intr = aad_mul(&mut tape, intr, weight);
                            let pv = aad_scale(&mut tape, weighted_intr, df_exp);
                            aad_add(&mut tape, pv, rebate_pv)
                        }
                        ExoticPayoff::DoubleNoTouch { notional, .. } => {
                            aad_scale(&mut tape, alive_prob, *notional * df_exp)
                        }
                        ExoticPayoff::Cliquet {
                            global_floor,
                            global_cap,
                            notional,
                            ..
                        } => {
                            let fl_arg = aad_add_const(&mut tape, cliquet_sum, -*global_floor);
                            let above_fl = aad_max_zero(&mut tape, fl_arg);
                            let floored = aad_add_const(&mut tape, above_fl, *global_floor);
                            let cap_arg = aad_add_const(&mut tape, cliquet_sum, -*global_cap);
                            let excess = aad_max_zero(&mut tape, cap_arg);
                            let capped = aad_sub(&mut tape, floored, excess);
                            aad_scale(&mut tape, capped, *notional * df_exp)
                        }
                        ExoticPayoff::WorstOfPhoenix { .. } => phoenix_pv,
                        ExoticPayoff::Tarf { .. } => tarf_pv,
                    };

                    pair_pv += 0.5 * pv_var.val;

                    if compute_aad {
                        tape.reverse_from(pv_var.id);
                        for a in 0..m {
                            sum_delta[a] += 0.5 * tape.adjoints[s0_ids[a]];
                            sum_vega[a] += 0.5 * tape.adjoints[sig0_vars[a].id];
                        }
                    }
                }

                if !pair_pv.is_finite() {
                    return Err(SlvError::NumericalError("Nonfinite path payoff".into()));
                }
                let diff = pair_pv - mean;
                mean += diff / (p_idx - start + 1) as f64;
                m2 += diff * (pair_pv - mean);
            }

            Ok(ThreadAccum {
                count: (end - start) as f64,
                mean,
                m2,
                sum_delta,
                sum_vega,
            })
        })?;

        let (mut n_f, mut price, mut m2) = (0.0, 0.0, 0.0);
        let mut total_delta = vec![0.0_f64; m];
        let mut total_vega = vec![0.0_f64; m];
        for ac in accums {
            let diff = ac.mean - price;
            let n = n_f + ac.count;
            m2 += ac.m2 + diff * diff * n_f * ac.count / n;
            price += diff * ac.count / n;
            n_f = n;
            for a in 0..m {
                total_delta[a] += ac.sum_delta[a];
                total_vega[a] += ac.sum_vega[a];
            }
        }

        let std_error = (m2 / (n_f * (n_f - 1.0))).sqrt();
        for d in &mut total_delta {
            *d /= n_f;
        }
        for v in &mut total_vega {
            *v /= n_f;
        }

        Ok(McGreeksResult {
            price,
            std_error,
            deltas: total_delta,
            vegas: total_vega,
            cross_gamma: Vec::new(),
        })
    }
}
