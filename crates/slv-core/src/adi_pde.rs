//! 2D ADI Finite-Difference PDE Solvers (`FdHestonLocalVolEngine`):
//! Craig-Sneyd and Hundsdorfer-Verwer 2D ADI schemes on non-uniform clustered `(x, v)` grids
//! with Rannacher start-up for European, American, Single-Barrier, and Double-Barrier options.

use crate::error::SlvError;
use crate::heston::HestonSLVProcess;
use crate::math::{thomas_solve_inplace, BarrierKind, CubicSpline1D, OptionType};

/// 2D ADI time-stepping scheme for `FdHestonLocalVolEngine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdiScheme {
    /// Craig-Sneyd (1988) ADI scheme (`theta = 0.5`).
    CraigSneyd,
    /// Modified Craig-Sneyd (In 't Hout & Welfert 2009) (`theta = 0.5`).
    ModifiedCraigSneyd,
    /// Hundsdorfer-Verwer (2003) ADI scheme (`theta = 0.5 + sqrt(3)/6`).
    HundsdorferVerwer,
}

/// Exercise style and barrier specification for `FdHestonLocalVolEngine`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PdePayoffKind {
    /// Standard European vanilla option.
    European,
    /// Early-exercise American vanilla option.
    American,
    /// Continuous single-barrier option with optional cash rebate paid at expiry upon knock-out.
    SingleBarrier {
        /// Barrier type (`DownOut`, `DownIn`, `UpOut`, `UpIn`).
        kind: BarrierKind,
        /// Barrier spot level (`> 0`).
        barrier: f64,
        /// Rebate amount (`>= 0`).
        rebate: f64,
    },
    /// Continuous double knock-out option (`L < S_t < U` for all `t in [0, T]`).
    DoubleBarrierOut {
        /// Lower barrier `L > 0`.
        lower_barrier: f64,
        /// Upper barrier `U > L`.
        upper_barrier: f64,
    },
}

/// Configuration for `FdHestonLocalVolEngine`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FdGridConfig {
    /// Number of log-spot nodes (`>= 41`).
    pub nx: usize,
    /// Number of variance nodes (`>= 21`).
    pub nv: usize,
    /// Number of time steps (`>= 20`).
    pub nt: usize,
    /// 2D ADI scheme.
    pub scheme: AdiScheme,
    /// Number of Rannacher half-steps at expiry `t = T` (`2` or `4` recommended).
    pub rannacher_steps: usize,
}

impl Default for FdGridConfig {
    fn default() -> Self {
        Self {
            nx: 121,
            nv: 51,
            nt: 80,
            scheme: AdiScheme::CraigSneyd,
            rannacher_steps: 2,
        }
    }
}

/// Output of `FdHestonLocalVolEngine::price` including price and finite-difference Greeks on the PDE grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PdePriceResult {
    /// Option present value at `(S0, v0)`.
    pub price: f64,
    /// Spot delta `dV / dS` interpolated at `(S0, v0)`.
    pub delta: f64,
    /// Spot gamma `d^2V / dS^2` interpolated at `(S0, v0)`.
    pub gamma: f64,
    /// Variance sensitivity `dV / dv0` interpolated at `(S0, v0)`.
    pub d_v0: f64,
}

/// QuantLib-equivalent 2D ADI Finite-Difference Engine for Heston Stochastic Local Volatility.
pub struct FdHestonLocalVolEngine;

impl FdHestonLocalVolEngine {
    /// Price a European, American, Single-Barrier, or Double-Barrier option under a `HestonSLVProcess`.
    pub fn price(
        process: &HestonSLVProcess,
        strike: f64,
        expiry: f64,
        opt_type: OptionType,
        payoff_kind: PdePayoffKind,
        cfg: FdGridConfig,
    ) -> Result<PdePriceResult, SlvError> {
        if !strike.is_finite() || strike <= 0.0 || !expiry.is_finite() || expiry < 0.0 {
            return Err(SlvError::InvalidInput(
                "Strike must be > 0 and expiry >= 0".to_string(),
            ));
        }
        if cfg.nx < 21 || cfg.nv < 15 || cfg.nt < 8 {
            return Err(SlvError::InvalidInput(
                "FdGridConfig requires nx >= 21, nv >= 15, nt >= 8".to_string(),
            ));
        }
        if expiry == 0.0 {
            let s0 = process.heston.spot;
            let intrinsic = match opt_type {
                OptionType::Call => (s0 - strike).max(0.0),
                OptionType::Put => (strike - s0).max(0.0),
            };
            return Ok(PdePriceResult {
                price: intrinsic,
                delta: 0.0,
                gamma: 0.0,
                d_v0: 0.0,
            });
        }

        // Handle Knock-In via exact In-Out Parity: KnockIn = Vanilla(European) - KnockOut(rebate=0)
        if let PdePayoffKind::SingleBarrier {
            kind: BarrierKind::DownIn | BarrierKind::UpIn,
            barrier,
            rebate,
        } = payoff_kind
        {
            if barrier <= 0.0 || !barrier.is_finite() || !rebate.is_finite() || rebate < 0.0 {
                return Err(SlvError::InvalidInput(
                    "Invalid barrier or rebate for SingleBarrier".to_string(),
                ));
            }
            let s0 = process.heston.spot;
            let already_in = match payoff_kind {
                PdePayoffKind::SingleBarrier {
                    kind: BarrierKind::DownIn,
                    ..
                } => s0 <= barrier,
                _ => s0 >= barrier,
            };
            if already_in {
                return Self::price_core(
                    process,
                    strike,
                    expiry,
                    opt_type,
                    PdePayoffKind::European,
                    cfg,
                    None,
                );
            }
            let out_kind = match payoff_kind {
                PdePayoffKind::SingleBarrier {
                    kind: BarrierKind::DownIn,
                    ..
                } => BarrierKind::DownOut,
                _ => BarrierKind::UpOut,
            };
            let van = Self::price_core(
                process,
                strike,
                expiry,
                opt_type,
                PdePayoffKind::European,
                cfg,
                None,
            )?;
            let out = Self::price_core(
                process,
                strike,
                expiry,
                opt_type,
                PdePayoffKind::SingleBarrier {
                    kind: out_kind,
                    barrier,
                    rebate: 0.0,
                },
                cfg,
                None,
            )?;
            let mut price = (van.price - out.price).max(0.0);
            let mut delta = van.delta - out.delta;
            let mut gamma = van.gamma - out.gamma;
            let mut d_v0 = van.d_v0 - out.d_v0;
            if rebate > 0.0 {
                let reb_no_hit = Self::price_core(
                    process,
                    strike,
                    expiry,
                    opt_type,
                    PdePayoffKind::SingleBarrier {
                        kind: out_kind,
                        barrier,
                        rebate: 0.0,
                    },
                    cfg,
                    Some(rebate),
                )?;
                price += reb_no_hit.price;
                delta += reb_no_hit.delta;
                gamma += reb_no_hit.gamma;
                d_v0 += reb_no_hit.d_v0;
            }
            return Ok(PdePriceResult {
                price,
                delta,
                gamma,
                d_v0,
            });
        }

        Self::price_core(process, strike, expiry, opt_type, payoff_kind, cfg, None)
    }

    fn price_core(
        process: &HestonSLVProcess,
        strike: f64,
        expiry: f64,
        opt_type: OptionType,
        payoff_kind: PdePayoffKind,
        cfg: FdGridConfig,
        flat_payoff_override: Option<f64>,
    ) -> Result<PdePriceResult, SlvError> {
        let h = &process.heston;
        let s0 = h.spot;

        // Check immediate barrier breach for Knock-Out / Double-Out
        match payoff_kind {
            PdePayoffKind::SingleBarrier {
                kind: BarrierKind::DownOut,
                barrier,
                rebate,
            } => {
                if barrier <= 0.0 || !barrier.is_finite() || rebate < 0.0 {
                    return Err(SlvError::InvalidInput(
                        "Invalid DownOut barrier".to_string(),
                    ));
                }
                if s0 <= barrier {
                    return Ok(PdePriceResult {
                        price: rebate,
                        delta: 0.0,
                        gamma: 0.0,
                        d_v0: 0.0,
                    });
                }
            }
            PdePayoffKind::SingleBarrier {
                kind: BarrierKind::UpOut,
                barrier,
                rebate,
            } => {
                if barrier <= 0.0 || !barrier.is_finite() || rebate < 0.0 {
                    return Err(SlvError::InvalidInput("Invalid UpOut barrier".to_string()));
                }
                if s0 >= barrier {
                    return Ok(PdePriceResult {
                        price: rebate,
                        delta: 0.0,
                        gamma: 0.0,
                        d_v0: 0.0,
                    });
                }
            }
            PdePayoffKind::DoubleBarrierOut {
                lower_barrier,
                upper_barrier,
            } => {
                if lower_barrier <= 0.0
                    || upper_barrier <= lower_barrier
                    || !lower_barrier.is_finite()
                    || !upper_barrier.is_finite()
                {
                    return Err(SlvError::InvalidInput(
                        "DoubleBarrierOut requires 0 < L < U".to_string(),
                    ));
                }
                if s0 <= lower_barrier || s0 >= upper_barrier {
                    return Ok(PdePriceResult {
                        price: 0.0,
                        delta: 0.0,
                        gamma: 0.0,
                        d_v0: 0.0,
                    });
                }
            }
            _ => {}
        }

        // Build non-uniform clustered x = ln(S) grid
        let x0 = s0.ln();
        let xk = strike.ln();
        let std_scale = (h.v0.max(h.theta) * expiry).sqrt().max(0.20);
        let default_half = (5.0 * std_scale).clamp(1.6, 3.2);

        let (x_min, x_max, lower_dirichlet, upper_dirichlet) = match payoff_kind {
            PdePayoffKind::SingleBarrier {
                kind: BarrierKind::DownOut,
                barrier,
                rebate,
            } => (barrier.ln(), x0.max(xk) + default_half, Some(rebate), None),
            PdePayoffKind::SingleBarrier {
                kind: BarrierKind::UpOut,
                barrier,
                rebate,
            } => (x0.min(xk) - default_half, barrier.ln(), None, Some(rebate)),
            PdePayoffKind::DoubleBarrierOut {
                lower_barrier,
                upper_barrier,
            } => (lower_barrier.ln(), upper_barrier.ln(), Some(0.0), Some(0.0)),
            _ => (
                x0.min(xk) - default_half,
                x0.max(xk) + default_half,
                None,
                None,
            ),
        };

        let nx = cfg.nx;
        let nv = cfg.nv;
        let x_grid = build_clustered_x_grid(
            nx,
            x_min,
            x_max,
            xk,
            lower_dirichlet.is_some() || upper_dirichlet.is_some(),
        );
        let s_grid: Vec<f64> = x_grid.iter().map(|&x| x.exp()).collect();

        // Build sinh-clustered v-grid on [0, v_max] concentrated around v0
        let v_max = (h.v0.max(h.theta) + 6.0 * h.xi * expiry.sqrt()).max(1.5);
        let v_grid = build_clustered_v_grid(nv, v_max, h.v0);

        // Precompute non-uniform finite-difference weights for x and v
        let x_stencils = build_1d_stencils(&x_grid);
        let v_stencils = build_1d_stencils(&v_grid);

        // Initial condition at tau = 0 (cell-averaged terminal payoff near strike kink for O(dx^2) accuracy)
        let mut intrinsic = vec![0.0_f64; nx];
        for i in 0..nx {
            intrinsic[i] = if let Some(flat_val) = flat_payoff_override {
                flat_val
            } else {
                match opt_type {
                    OptionType::Call => (s_grid[i] - strike).max(0.0),
                    OptionType::Put => (strike - s_grid[i]).max(0.0),
                }
            };
        }
        let mut init_payoff = intrinsic.clone();
        if flat_payoff_override.is_none()
            && !matches!(
                payoff_kind,
                PdePayoffKind::SingleBarrier { .. } | PdePayoffKind::DoubleBarrierOut { .. }
            )
        {
            for i in 1..(nx - 1) {
                let xa = 0.5 * (x_grid[i - 1] + x_grid[i]);
                let xb = 0.5 * (x_grid[i] + x_grid[i + 1]);
                if xa < xk && xk < xb {
                    let width = xb - xa;
                    init_payoff[i] = match opt_type {
                        OptionType::Call => {
                            let lo = xk.max(xa);
                            if xb > lo {
                                ((xb.exp() - lo.exp()) - strike * (xb - lo)) / width
                            } else {
                                0.0
                            }
                        }
                        OptionType::Put => {
                            let hi = xk.min(xb);
                            if hi > xa {
                                (strike * (hi - xa) - (hi.exp() - xa.exp())) / width
                            } else {
                                0.0
                            }
                        }
                    };
                }
            }
        }
        let mut u = vec![0.0_f64; nx * nv];
        for i in 0..nx {
            let val = if i == 0 {
                if let Some(reb) = lower_dirichlet {
                    reb
                } else {
                    init_payoff[i]
                }
            } else if i == nx - 1 {
                if let Some(reb) = upper_dirichlet {
                    reb
                } else {
                    init_payoff[i]
                }
            } else {
                init_payoff[i]
            };
            for j in 0..nv {
                u[i * nv + j] = val;
            }
        }

        // Build effective time step schedule (Rannacher half-steps at tau near 0)
        let r_steps = cfg.rannacher_steps.min(cfg.nt);
        let base_dt = expiry / (cfg.nt as f64);
        let mut step_dts: Vec<(f64, bool)> = Vec::with_capacity(cfg.nt + r_steps);
        for _ in 0..r_steps {
            step_dts.push((0.5 * base_dt, true));
            step_dts.push((0.5 * base_dt, true));
        }
        for _ in r_steps..cfg.nt {
            step_dts.push((base_dt, false));
        }

        let theta_adi = match cfg.scheme {
            AdiScheme::CraigSneyd | AdiScheme::ModifiedCraigSneyd => 0.5,
            AdiScheme::HundsdorferVerwer => 0.5 + 3.0_f64.sqrt() / 6.0,
        };

        // Scratch arrays for ADI sweeps and tridiagonal solver
        let n_tot = nx * nv;
        let mut a0_u = vec![0.0; n_tot];
        let mut a1_u = vec![0.0; n_tot];
        let mut a2_u = vec![0.0; n_tot];
        let mut y0 = vec![0.0; n_tot];
        let mut y1 = vec![0.0; n_tot];
        let mut y2 = vec![0.0; n_tot];
        let mut a0_y2 = vec![0.0; n_tot];
        let mut a1_y2 = vec![0.0; n_tot];
        let mut a2_y2 = vec![0.0; n_tot];
        let mut u_next = vec![0.0; n_tot];

        let mut tri_a = vec![0.0; nx.max(nv)];
        let mut tri_b = vec![0.0; nx.max(nv)];
        let mut tri_c = vec![0.0; nx.max(nv)];
        let mut tri_r = vec![0.0; nx.max(nv)];
        let mut tri_sol = vec![0.0; nx.max(nv)];
        let mut tri_cp = vec![0.0; nx.max(nv)];
        let mut tri_dp = vec![0.0; nx.max(nv)];

        // Per-node leverage buffer evaluated at current calendar time t = T - tau
        let mut lev_curr = vec![1.0_f64; nx];
        let mut lev_next = vec![1.0_f64; nx];

        let mut tau = 0.0_f64;
        let is_american = matches!(payoff_kind, PdePayoffKind::American);

        for (dt, is_rannacher) in step_dts {
            let t_curr = (expiry - tau).max(0.0);
            let t_next = (expiry - (tau + dt)).max(0.0);
            for i in 0..nx {
                lev_curr[i] = process.leverage.eval(s_grid[i], t_curr);
                lev_next[i] = process.leverage.eval(s_grid[i], t_next);
            }

            let lo_bc_curr = lower_dirichlet.map(|reb| reb * (-h.r * tau).exp());
            let hi_bc_curr = upper_dirichlet.map(|reb| reb * (-h.r * tau).exp());
            let lo_bc_next = lower_dirichlet.map(|reb| reb * (-h.r * (tau + dt)).exp());
            let hi_bc_next = upper_dirichlet.map(|reb| reb * (-h.r * (tau + dt)).exp());

            if is_rannacher {
                // Pure backward Euler 1D fractional step (L_x then L_v + explicit L_0) for Rannacher smoothing
                eval_a0(
                    &u,
                    &lev_curr,
                    &v_grid,
                    &x_stencils,
                    &v_stencils,
                    h.rho * h.xi,
                    nx,
                    nv,
                    &mut a0_u,
                );
                for idx in 0..n_tot {
                    y0[idx] = u[idx] + dt * a0_u[idx];
                }
                solve_x_implicit(
                    &y0,
                    &lev_next,
                    &v_grid,
                    &x_stencils,
                    h.r,
                    h.q,
                    1.0 * dt,
                    lo_bc_next,
                    hi_bc_next,
                    nx,
                    nv,
                    &mut y1,
                    &mut tri_a[..nx],
                    &mut tri_b[..nx],
                    &mut tri_c[..nx],
                    &mut tri_r[..nx],
                    &mut tri_sol[..nx],
                    &mut tri_cp[..nx],
                    &mut tri_dp[..nx],
                )?;
                solve_v_implicit(
                    &y1,
                    &v_grid,
                    &v_stencils,
                    h.kappa,
                    h.theta,
                    h.xi,
                    h.r,
                    1.0 * dt,
                    lo_bc_next.is_some(),
                    hi_bc_next.is_some(),
                    nx,
                    nv,
                    &mut u_next,
                    &mut tri_a[..nv],
                    &mut tri_b[..nv],
                    &mut tri_c[..nv],
                    &mut tri_r[..nv],
                    &mut tri_sol[..nv],
                    &mut tri_cp[..nv],
                    &mut tri_dp[..nv],
                )?;
            } else {
                // Full 2D ADI step (Craig-Sneyd / Modified Craig-Sneyd / Hundsdorfer-Verwer)
                eval_a0(
                    &u,
                    &lev_curr,
                    &v_grid,
                    &x_stencils,
                    &v_stencils,
                    h.rho * h.xi,
                    nx,
                    nv,
                    &mut a0_u,
                );
                eval_a1(
                    &u,
                    &lev_curr,
                    &v_grid,
                    &x_stencils,
                    h.r,
                    h.q,
                    lo_bc_curr.is_some(),
                    hi_bc_curr.is_some(),
                    nx,
                    nv,
                    &mut a1_u,
                );
                eval_a2(
                    &u,
                    &v_grid,
                    &v_stencils,
                    h.kappa,
                    h.theta,
                    h.xi,
                    h.r,
                    lo_bc_curr.is_some(),
                    hi_bc_curr.is_some(),
                    nx,
                    nv,
                    &mut a2_u,
                );

                for idx in 0..n_tot {
                    y0[idx] = u[idx] + dt * (a0_u[idx] + a1_u[idx] + a2_u[idx]);
                }

                // Sweep 1 in x: (I - theta * dt * A1(t_next)) Y1 = Y0 - theta * dt * A1(t_curr) U
                let mut rhs_x = vec![0.0; n_tot];
                for idx in 0..n_tot {
                    rhs_x[idx] = y0[idx] - theta_adi * dt * a1_u[idx];
                }
                solve_x_implicit(
                    &rhs_x,
                    &lev_next,
                    &v_grid,
                    &x_stencils,
                    h.r,
                    h.q,
                    theta_adi * dt,
                    lo_bc_next,
                    hi_bc_next,
                    nx,
                    nv,
                    &mut y1,
                    &mut tri_a[..nx],
                    &mut tri_b[..nx],
                    &mut tri_c[..nx],
                    &mut tri_r[..nx],
                    &mut tri_sol[..nx],
                    &mut tri_cp[..nx],
                    &mut tri_dp[..nx],
                )?;

                // Sweep 1 in v: (I - theta * dt * A2(t_next)) Y2 = Y1 - theta * dt * A2(t_curr) U
                for idx in 0..n_tot {
                    rhs_x[idx] = y1[idx] - theta_adi * dt * a2_u[idx];
                }
                solve_v_implicit(
                    &rhs_x,
                    &v_grid,
                    &v_stencils,
                    h.kappa,
                    h.theta,
                    h.xi,
                    h.r,
                    theta_adi * dt,
                    lo_bc_next.is_some(),
                    hi_bc_next.is_some(),
                    nx,
                    nv,
                    &mut y2,
                    &mut tri_a[..nv],
                    &mut tri_b[..nv],
                    &mut tri_c[..nv],
                    &mut tri_r[..nv],
                    &mut tri_sol[..nv],
                    &mut tri_cp[..nv],
                    &mut tri_dp[..nv],
                )?;

                // Predictor-corrector stage
                eval_a0(
                    &y2,
                    &lev_next,
                    &v_grid,
                    &x_stencils,
                    &v_stencils,
                    h.rho * h.xi,
                    nx,
                    nv,
                    &mut a0_y2,
                );

                match cfg.scheme {
                    AdiScheme::CraigSneyd => {
                        for idx in 0..n_tot {
                            y0[idx] += 0.5 * dt * (a0_y2[idx] - a0_u[idx]);
                            rhs_x[idx] = y0[idx] - theta_adi * dt * a1_u[idx];
                        }
                        solve_x_implicit(
                            &rhs_x,
                            &lev_next,
                            &v_grid,
                            &x_stencils,
                            h.r,
                            h.q,
                            theta_adi * dt,
                            lo_bc_next,
                            hi_bc_next,
                            nx,
                            nv,
                            &mut y1,
                            &mut tri_a[..nx],
                            &mut tri_b[..nx],
                            &mut tri_c[..nx],
                            &mut tri_r[..nx],
                            &mut tri_sol[..nx],
                            &mut tri_cp[..nx],
                            &mut tri_dp[..nx],
                        )?;
                        for idx in 0..n_tot {
                            rhs_x[idx] = y1[idx] - theta_adi * dt * a2_u[idx];
                        }
                        solve_v_implicit(
                            &rhs_x,
                            &v_grid,
                            &v_stencils,
                            h.kappa,
                            h.theta,
                            h.xi,
                            h.r,
                            theta_adi * dt,
                            lo_bc_next.is_some(),
                            hi_bc_next.is_some(),
                            nx,
                            nv,
                            &mut u_next,
                            &mut tri_a[..nv],
                            &mut tri_b[..nv],
                            &mut tri_c[..nv],
                            &mut tri_r[..nv],
                            &mut tri_sol[..nv],
                            &mut tri_cp[..nv],
                            &mut tri_dp[..nv],
                        )?;
                    }
                    AdiScheme::ModifiedCraigSneyd => {
                        eval_a1(
                            &y2,
                            &lev_next,
                            &v_grid,
                            &x_stencils,
                            h.r,
                            h.q,
                            lo_bc_next.is_some(),
                            hi_bc_next.is_some(),
                            nx,
                            nv,
                            &mut a1_y2,
                        );
                        eval_a2(
                            &y2,
                            &v_grid,
                            &v_stencils,
                            h.kappa,
                            h.theta,
                            h.xi,
                            h.r,
                            lo_bc_next.is_some(),
                            hi_bc_next.is_some(),
                            nx,
                            nv,
                            &mut a2_y2,
                        );
                        for idx in 0..n_tot {
                            let corr = theta_adi * dt * (a0_y2[idx] - a0_u[idx])
                                + (0.5 - theta_adi)
                                    * dt
                                    * (a0_y2[idx] + a1_y2[idx] + a2_y2[idx]
                                        - (a0_u[idx] + a1_u[idx] + a2_u[idx]));
                            y0[idx] += corr;
                            rhs_x[idx] = y0[idx] - theta_adi * dt * a1_u[idx];
                        }
                        solve_x_implicit(
                            &rhs_x,
                            &lev_next,
                            &v_grid,
                            &x_stencils,
                            h.r,
                            h.q,
                            theta_adi * dt,
                            lo_bc_next,
                            hi_bc_next,
                            nx,
                            nv,
                            &mut y1,
                            &mut tri_a[..nx],
                            &mut tri_b[..nx],
                            &mut tri_c[..nx],
                            &mut tri_r[..nx],
                            &mut tri_sol[..nx],
                            &mut tri_cp[..nx],
                            &mut tri_dp[..nx],
                        )?;
                        for idx in 0..n_tot {
                            rhs_x[idx] = y1[idx] - theta_adi * dt * a2_u[idx];
                        }
                        solve_v_implicit(
                            &rhs_x,
                            &v_grid,
                            &v_stencils,
                            h.kappa,
                            h.theta,
                            h.xi,
                            h.r,
                            theta_adi * dt,
                            lo_bc_next.is_some(),
                            hi_bc_next.is_some(),
                            nx,
                            nv,
                            &mut u_next,
                            &mut tri_a[..nv],
                            &mut tri_b[..nv],
                            &mut tri_c[..nv],
                            &mut tri_r[..nv],
                            &mut tri_sol[..nv],
                            &mut tri_cp[..nv],
                            &mut tri_dp[..nv],
                        )?;
                    }
                    AdiScheme::HundsdorferVerwer => {
                        eval_a1(
                            &y2,
                            &lev_next,
                            &v_grid,
                            &x_stencils,
                            h.r,
                            h.q,
                            lo_bc_next.is_some(),
                            hi_bc_next.is_some(),
                            nx,
                            nv,
                            &mut a1_y2,
                        );
                        eval_a2(
                            &y2,
                            &v_grid,
                            &v_stencils,
                            h.kappa,
                            h.theta,
                            h.xi,
                            h.r,
                            lo_bc_next.is_some(),
                            hi_bc_next.is_some(),
                            nx,
                            nv,
                            &mut a2_y2,
                        );
                        for idx in 0..n_tot {
                            let y0_tilde = y0[idx]
                                + 0.5
                                    * dt
                                    * ((a0_y2[idx] + a1_y2[idx] + a2_y2[idx])
                                        - (a0_u[idx] + a1_u[idx] + a2_u[idx]));
                            rhs_x[idx] = y0_tilde - theta_adi * dt * a1_y2[idx];
                        }
                        solve_x_implicit(
                            &rhs_x,
                            &lev_next,
                            &v_grid,
                            &x_stencils,
                            h.r,
                            h.q,
                            theta_adi * dt,
                            lo_bc_next,
                            hi_bc_next,
                            nx,
                            nv,
                            &mut y1,
                            &mut tri_a[..nx],
                            &mut tri_b[..nx],
                            &mut tri_c[..nx],
                            &mut tri_r[..nx],
                            &mut tri_sol[..nx],
                            &mut tri_cp[..nx],
                            &mut tri_dp[..nx],
                        )?;
                        for idx in 0..n_tot {
                            rhs_x[idx] = y1[idx] - theta_adi * dt * a2_y2[idx];
                        }
                        solve_v_implicit(
                            &rhs_x,
                            &v_grid,
                            &v_stencils,
                            h.kappa,
                            h.theta,
                            h.xi,
                            h.r,
                            theta_adi * dt,
                            lo_bc_next.is_some(),
                            hi_bc_next.is_some(),
                            nx,
                            nv,
                            &mut u_next,
                            &mut tri_a[..nv],
                            &mut tri_b[..nv],
                            &mut tri_c[..nv],
                            &mut tri_r[..nv],
                            &mut tri_sol[..nv],
                            &mut tri_cp[..nv],
                            &mut tri_dp[..nv],
                        )?;
                    }
                }
            }

            if is_american {
                for (i, &intr) in intrinsic.iter().enumerate() {
                    for j in 0..nv {
                        let idx = i * nv + j;
                        if u_next[idx] < intr {
                            u_next[idx] = intr;
                        }
                    }
                }
            }

            std::mem::swap(&mut u, &mut u_next);
            tau += dt;
        }

        // Interpolate price, delta, gamma, and d_v0 cleanly using 1D cubic splines along x and v
        // to avoid any concavity bias in sqrt(v) near v0.
        let mut p_vs = Vec::with_capacity(nv);
        let mut dx_vs = Vec::with_capacity(nv);
        let mut dxx_vs = Vec::with_capacity(nv);
        let mut slice_j = vec![0.0; nx];
        for j in 0..nv {
            for i in 0..nx {
                slice_j[i] = u[i * nv + j];
            }
            let sp_x = CubicSpline1D::new(&x_grid, &slice_j)?;
            let (pj, dxj, dxxj) = sp_x.eval_with_derivs(x0);
            p_vs.push(pj);
            dx_vs.push(dxj);
            dxx_vs.push(dxxj);
        }
        let sp_v_p = CubicSpline1D::new(&v_grid, &p_vs)?;
        let sp_v_dx = CubicSpline1D::new(&v_grid, &dx_vs)?;
        let sp_v_dxx = CubicSpline1D::new(&v_grid, &dxx_vs)?;

        let (p_val, d_v0, _) = sp_v_p.eval_with_derivs(h.v0);
        let price = p_val.max(0.0);
        let du_dx = sp_v_dx.eval(h.v0);
        let d2u_dx2 = sp_v_dxx.eval(h.v0);
        let delta = du_dx / s0;
        let gamma = (d2u_dx2 - du_dx) / (s0 * s0);

        Ok(PdePriceResult {
            price,
            delta,
            gamma,
            d_v0,
        })
    }
}

/// Non-uniform 3-point finite difference stencil coefficients `(d1_m, d1_0, d1_p, d2_m, d2_0, d2_p)`.
#[derive(Debug, Clone, Copy)]
struct Stencil1D {
    d1_m: f64,
    d1_0: f64,
    d1_p: f64,
    d2_m: f64,
    d2_0: f64,
    d2_p: f64,
}

fn build_1d_stencils(grid: &[f64]) -> Vec<Stencil1D> {
    let n = grid.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if i == 0 {
            let h1 = grid[1] - grid[0];
            out.push(Stencil1D {
                d1_m: 0.0,
                d1_0: -1.0 / h1,
                d1_p: 1.0 / h1,
                d2_m: 0.0,
                d2_0: 0.0,
                d2_p: 0.0,
            });
        } else if i == n - 1 {
            let h0 = grid[n - 1] - grid[n - 2];
            out.push(Stencil1D {
                d1_m: -1.0 / h0,
                d1_0: 1.0 / h0,
                d1_p: 0.0,
                d2_m: 0.0,
                d2_0: 0.0,
                d2_p: 0.0,
            });
        } else {
            let hm = grid[i] - grid[i - 1];
            let hp = grid[i + 1] - grid[i];
            let sum = hm + hp;
            out.push(Stencil1D {
                d1_m: -hp / (hm * sum),
                d1_0: (hp - hm) / (hm * hp),
                d1_p: hm / (hp * sum),
                d2_m: 2.0 / (hm * sum),
                d2_0: -2.0 / (hm * hp),
                d2_p: 2.0 / (hp * sum),
            });
        }
    }
    out
}

fn build_clustered_x_grid(
    nx: usize,
    x_min: f64,
    x_max: f64,
    x_focus: f64,
    has_barrier: bool,
) -> Vec<f64> {
    // Use Tavella-Randall sinh coordinate map clustered around strike (or smooth uniform-sinh blend for barriers)
    let focus = x_focus.clamp(
        x_min + 0.05 * (x_max - x_min),
        x_max - 0.05 * (x_max - x_min),
    );
    let scale = if has_barrier {
        0.45 * (x_max - x_min)
    } else {
        0.18 * (x_max - x_min)
    };
    let c1 = ((x_min - focus) / scale).asinh();
    let c2 = ((x_max - focus) / scale).asinh();
    let mut grid = Vec::with_capacity(nx);
    for i in 0..nx {
        let xi = (i as f64) / ((nx - 1) as f64);
        let x = focus + scale * (c1 + xi * (c2 - c1)).sinh();
        grid.push(x);
    }
    grid[0] = x_min;
    grid[nx - 1] = x_max;
    grid
}

fn build_clustered_v_grid(nv: usize, v_max: f64, v0: f64) -> Vec<f64> {
    let d = (v0 * 0.4).clamp(0.01, 0.15);
    let c_max = (v_max / d).asinh();
    let mut grid = Vec::with_capacity(nv);
    for j in 0..nv {
        let eta = (j as f64) / ((nv - 1) as f64);
        grid.push(d * (eta * c_max).sinh());
    }
    grid[0] = 0.0;
    grid[nv - 1] = v_max;
    grid
}

#[allow(clippy::too_many_arguments)]
fn eval_a0(
    u: &[f64],
    lev: &[f64],
    v_grid: &[f64],
    xs: &[Stencil1D],
    vs: &[Stencil1D],
    rho_xi: f64,
    nx: usize,
    nv: usize,
    out: &mut [f64],
) {
    out.fill(0.0);
    if rho_xi.abs() < 1e-15 {
        return;
    }
    for i in 1..(nx - 1) {
        let sx = xs[i];
        let coeff_x = rho_xi * lev[i];
        for j in 1..(nv - 1) {
            let sv = vs[j];
            let coeff = coeff_x * v_grid[j];
            // d/dx(du/dv) via 9-point non-uniform tensor product of d1_x and d1_v
            let d_m = sv.d1_m * u[(i - 1) * nv + (j - 1)]
                + sv.d1_0 * u[(i - 1) * nv + j]
                + sv.d1_p * u[(i - 1) * nv + (j + 1)];
            let d_0 = sv.d1_m * u[i * nv + (j - 1)]
                + sv.d1_0 * u[i * nv + j]
                + sv.d1_p * u[i * nv + (j + 1)];
            let d_p = sv.d1_m * u[(i + 1) * nv + (j - 1)]
                + sv.d1_0 * u[(i + 1) * nv + j]
                + sv.d1_p * u[(i + 1) * nv + (j + 1)];
            out[i * nv + j] = coeff * (sx.d1_m * d_m + sx.d1_0 * d_0 + sx.d1_p * d_p);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_a1(
    u: &[f64],
    lev: &[f64],
    v_grid: &[f64],
    xs: &[Stencil1D],
    r: f64,
    q: f64,
    dirichlet_lo: bool,
    dirichlet_hi: bool,
    nx: usize,
    nv: usize,
    out: &mut [f64],
) {
    out.fill(0.0);
    for i in 0..nx {
        if i == 0 && dirichlet_lo {
            continue;
        }
        if i == nx - 1 && dirichlet_hi {
            continue;
        }
        let sx = xs[i];
        let l2 = lev[i] * lev[i];
        for j in 0..nv {
            let vj = v_grid[j];
            let a = 0.5 * l2 * vj;
            let b = r - q - a;
            if i == 0 || i == nx - 1 {
                // Linearity boundary condition d^2V/dS^2 = 0 => d^2u/dx^2 = du/dx => A1(u) = (r - q) du/dx - 0.5 r u
                let du_dx = if i == 0 {
                    sx.d1_0 * u[j] + sx.d1_p * u[nv + j]
                } else {
                    sx.d1_m * u[(nx - 2) * nv + j] + sx.d1_0 * u[(nx - 1) * nv + j]
                };
                out[i * nv + j] = (r - q) * du_dx - 0.5 * r * u[i * nv + j];
            } else {
                let u_m = u[(i - 1) * nv + j];
                let u_0 = u[i * nv + j];
                let u_p = u[(i + 1) * nv + j];
                let d1 = sx.d1_m * u_m + sx.d1_0 * u_0 + sx.d1_p * u_p;
                let d2 = sx.d2_m * u_m + sx.d2_0 * u_0 + sx.d2_p * u_p;
                out[i * nv + j] = a * d2 + b * d1 - 0.5 * r * u_0;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_a2(
    u: &[f64],
    v_grid: &[f64],
    vs: &[Stencil1D],
    kappa: f64,
    theta: f64,
    xi: f64,
    r: f64,
    dirichlet_lo: bool,
    dirichlet_hi: bool,
    nx: usize,
    nv: usize,
    out: &mut [f64],
) {
    out.fill(0.0);
    let xi2 = xi * xi;
    for i in 0..nx {
        if (i == 0 && dirichlet_lo) || (i == nx - 1 && dirichlet_hi) {
            continue;
        }
        for j in 0..nv {
            let vj = v_grid[j];
            let sv = vs[j];
            if j == 0 {
                // Fichera boundary at v = 0: kappa * theta * du/dv - 0.5 * r * u
                let du_dv = sv.d1_0 * u[i * nv] + sv.d1_p * u[i * nv + 1];
                out[i * nv] = kappa * theta * du_dv - 0.5 * r * u[i * nv];
            } else if j == nv - 1 {
                // Far-field v_max: d^2u/dv^2 = 0 (convection-only or zero-Neumann)
                out[i * nv + j] = -0.5 * r * u[i * nv + j];
            } else {
                let u_m = u[i * nv + j - 1];
                let u_0 = u[i * nv + j];
                let u_p = u[i * nv + j + 1];
                let a = 0.5 * xi2 * vj;
                let b = kappa * (theta - vj);
                let d1 = sv.d1_m * u_m + sv.d1_0 * u_0 + sv.d1_p * u_p;
                let d2 = sv.d2_m * u_m + sv.d2_0 * u_0 + sv.d2_p * u_p;
                out[i * nv + j] = a * d2 + b * d1 - 0.5 * r * u_0;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_x_implicit(
    rhs: &[f64],
    lev: &[f64],
    v_grid: &[f64],
    xs: &[Stencil1D],
    r: f64,
    q: f64,
    alpha_dt: f64,
    lo_bc: Option<f64>,
    hi_bc: Option<f64>,
    nx: usize,
    nv: usize,
    out: &mut [f64],
    tri_a: &mut [f64],
    tri_b: &mut [f64],
    tri_c: &mut [f64],
    tri_r: &mut [f64],
    tri_sol: &mut [f64],
    tri_cp: &mut [f64],
    tri_dp: &mut [f64],
) -> Result<(), SlvError> {
    for j in 0..nv {
        let vj = v_grid[j];
        for i in 0..nx {
            let sx = xs[i];
            if i == 0 {
                if let Some(bc) = lo_bc {
                    tri_a[0] = 0.0;
                    tri_b[0] = 1.0;
                    tri_c[0] = 0.0;
                    tri_r[0] = bc;
                } else {
                    let b_lin = r - q;
                    tri_a[0] = 0.0;
                    tri_b[0] = 1.0 - alpha_dt * (b_lin * sx.d1_0 - 0.5 * r);
                    tri_c[0] = -alpha_dt * (b_lin * sx.d1_p);
                    tri_r[0] = rhs[j];
                }
            } else if i == nx - 1 {
                if let Some(bc) = hi_bc {
                    tri_a[i] = 0.0;
                    tri_b[i] = 1.0;
                    tri_c[i] = 0.0;
                    tri_r[i] = bc;
                } else {
                    let b_lin = r - q;
                    tri_a[i] = -alpha_dt * (b_lin * sx.d1_m);
                    tri_b[i] = 1.0 - alpha_dt * (b_lin * sx.d1_0 - 0.5 * r);
                    tri_c[i] = 0.0;
                    tri_r[i] = rhs[i * nv + j];
                }
            } else {
                let l2 = lev[i] * lev[i];
                let a = 0.5 * l2 * vj;
                let b = r - q - a;
                tri_a[i] = -alpha_dt * (a * sx.d2_m + b * sx.d1_m);
                tri_b[i] = 1.0 - alpha_dt * (a * sx.d2_0 + b * sx.d1_0 - 0.5 * r);
                tri_c[i] = -alpha_dt * (a * sx.d2_p + b * sx.d1_p);
                tri_r[i] = rhs[i * nv + j];
            }
        }
        thomas_solve_inplace(tri_a, tri_b, tri_c, tri_r, tri_sol, tri_cp, tri_dp)?;
        for i in 0..nx {
            out[i * nv + j] = tri_sol[i];
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn solve_v_implicit(
    rhs: &[f64],
    v_grid: &[f64],
    vs: &[Stencil1D],
    kappa: f64,
    theta: f64,
    xi: f64,
    r: f64,
    alpha_dt: f64,
    dirichlet_lo: bool,
    dirichlet_hi: bool,
    nx: usize,
    nv: usize,
    out: &mut [f64],
    tri_a: &mut [f64],
    tri_b: &mut [f64],
    tri_c: &mut [f64],
    tri_r: &mut [f64],
    tri_sol: &mut [f64],
    tri_cp: &mut [f64],
    tri_dp: &mut [f64],
) -> Result<(), SlvError> {
    let xi2 = xi * xi;
    for i in 0..nx {
        if (i == 0 && dirichlet_lo) || (i == nx - 1 && dirichlet_hi) {
            for j in 0..nv {
                out[i * nv + j] = rhs[i * nv + j];
            }
            continue;
        }
        for j in 0..nv {
            let sv = vs[j];
            let vj = v_grid[j];
            if j == 0 {
                let b0 = kappa * theta;
                tri_a[0] = 0.0;
                tri_b[0] = 1.0 - alpha_dt * (b0 * sv.d1_0 - 0.5 * r);
                tri_c[0] = -alpha_dt * (b0 * sv.d1_p);
                tri_r[0] = rhs[i * nv];
            } else if j == nv - 1 {
                tri_a[j] = 0.0;
                tri_b[j] = 1.0 + alpha_dt * 0.5 * r;
                tri_c[j] = 0.0;
                tri_r[j] = rhs[i * nv + j];
            } else {
                let a = 0.5 * xi2 * vj;
                let b = kappa * (theta - vj);
                tri_a[j] = -alpha_dt * (a * sv.d2_m + b * sv.d1_m);
                tri_b[j] = 1.0 - alpha_dt * (a * sv.d2_0 + b * sv.d1_0 - 0.5 * r);
                tri_c[j] = -alpha_dt * (a * sv.d2_p + b * sv.d1_p);
                tri_r[j] = rhs[i * nv + j];
            }
        }
        thomas_solve_inplace(tri_a, tri_b, tri_c, tri_r, tri_sol, tri_cp, tri_dp)?;
        for j in 0..nv {
            out[i * nv + j] = tri_sol[j];
        }
    }
    Ok(())
}
