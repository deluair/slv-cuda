//! Heston Stochastic Local Volatility (SLV) Leverage Calibration (`HestonSLVFDMModel`):
//! 1. 2D Fokker-Planck Forward PDE density evolution on `(x = ln(S/S0), v)`.
//! 2. Guyon-Henry-Labordère (2012) Particle Method with multi-threaded QE-Andersen evolution
//!    and Nadaraya-Watson kernel regression for `E[v_t | S_t = K]`.

use crate::error::SlvError;
use crate::heston::{HestonParams, HestonSLVProcess, LeverageSurface, QeStepConsts};
use crate::math::{
    default_num_threads, parallel_for_chunks, thomas_solve_inplace, Xoshiro256PlusPlus,
};
use crate::ssvi::LocalVolSurface;

/// Configuration for 2D Fokker-Planck forward PDE SLV calibration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FokkerPlanckConfig {
    /// Number of log-spot cells (`>= 41`).
    pub nx: usize,
    /// Number of variance cells (`>= 25`).
    pub nv: usize,
    /// Number of forward time steps (`>= 20`).
    pub nt: usize,
    /// Maturity horizon `T > 0`.
    pub t_max: f64,
    /// Mixing parameter `eta in [0, 1]` (`0` = pure Dupire local vol, `1` = full Heston vol-of-vol).
    pub mixing: f64,
    /// Lower/upper bound clamp on calibrated leverage `L(S, t)`.
    pub leverage_bounds: (f64, f64),
}

impl Default for FokkerPlanckConfig {
    fn default() -> Self {
        Self {
            nx: 101,
            nv: 81,
            nt: 80,
            t_max: 1.0,
            mixing: 1.0,
            leverage_bounds: (0.2, 3.5),
        }
    }
}

/// Configuration for Guyon-Henry-Labordère (2012) Particle SLV calibration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParticleCalibConfig {
    /// Number of Monte Carlo particles (`>= 2000`).
    pub n_particles: usize,
    /// Number of calibration time steps (`>= 10`).
    pub n_steps: usize,
    /// Number of spot grid knots for tabulated leverage `L(S, t)`.
    pub n_spots: usize,
    /// Maturity horizon `T > 0`.
    pub t_max: f64,
    /// Mixing factor `eta in [0, 1]`.
    pub mixing: f64,
    /// Kernel smoothing bandwidth multiplier (standard deviations of log-spot cross-section).
    pub bandwidth_mult: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Lower/upper bound clamp on `L(S, t)`.
    pub leverage_bounds: (f64, f64),
}

impl Default for ParticleCalibConfig {
    fn default() -> Self {
        Self {
            n_particles: 32_768,
            n_steps: 50,
            n_spots: 61,
            t_max: 1.0,
            mixing: 1.0,
            bandwidth_mult: 1.25,
            seed: 42,
            leverage_bounds: (0.2, 3.5),
        }
    }
}

/// Result of `HestonSLVFDMModel` calibration (`process`, diagnostics).
#[derive(Debug, Clone)]
pub struct SlvCalibrationResult {
    /// Calibrated `HestonSLVProcess` ready for `FdHestonLocalVolEngine` and exotic Monte Carlo.
    pub process: HestonSLVProcess,
    /// Mass after clipping, before the final normalization (Fokker-Planck) or `1.0` (Particle).
    pub final_mass: f64,
    /// Largest absolute correction to unit mass across forward substeps.
    pub peak_mass_correction: f64,
    /// Integrated negative mass removed across all substeps.
    pub clipped_mass: f64,
    /// Minimum and maximum leverage values observed across the calibrated surface.
    pub leverage_range: (f64, f64),
}

/// QuantLib-equivalent `HestonSLVFDMModel` calibrating leverage `L(S, t) = sigma_Dup(S, t) / sqrt(E[v_t | S_t = S])`.
pub struct HestonSLVFDMModel;

impl HestonSLVFDMModel {
    /// Calibrate `HestonSLVProcess` using the **2D Fokker-Planck Forward PDE** (conservative finite-volume
    /// operator splitting in `(x, v)` with mixed-derivative explicit treatment and implicit 1D sweeps).
    pub fn calibrate_fokker_planck(
        heston: HestonParams,
        local_vol: &LocalVolSurface,
        cfg: FokkerPlanckConfig,
    ) -> Result<SlvCalibrationResult, SlvError> {
        if cfg.nx < 21
            || cfg.nv < 15
            || cfg.nt < 10
            || !cfg.t_max.is_finite()
            || cfg.t_max <= 0.0
            || !cfg.leverage_bounds.0.is_finite()
            || !cfg.leverage_bounds.1.is_finite()
            || cfg.leverage_bounds.0 <= 0.0
            || cfg.leverage_bounds.0 > cfg.leverage_bounds.1
        {
            return Err(SlvError::InvalidInput(
                "Invalid FokkerPlanckConfig grid dimensions".to_string(),
            ));
        }
        if !(0.0..=1.0).contains(&cfg.mixing) {
            return Err(SlvError::InvalidInput(
                "FokkerPlanckConfig mixing must be in [0, 1]".to_string(),
            ));
        }

        let mut eff_heston = heston;
        eff_heston.xi *= cfg.mixing;

        let nx = cfg.nx;
        let nv = cfg.nv;
        let nt = cfg.nt;
        let dt = cfg.t_max / (nt as f64);

        // Domain in log-spot x = ln(S / S0) and variance v
        let std_scale = (eff_heston.v0.max(eff_heston.theta) * cfg.t_max)
            .sqrt()
            .max(0.15);
        let x_half = (5.0 * std_scale).clamp(1.2, 3.0);
        let dx = (2.0 * x_half) / ((nx - 1) as f64);
        let x_grid: Vec<f64> = (0..nx).map(|i| -x_half + (i as f64) * dx).collect();
        let spots: Vec<f64> = x_grid.iter().map(|&x| eff_heston.spot * x.exp()).collect();

        let v_max = (eff_heston.v0.max(eff_heston.theta) * 2.5
            + 1.6 * eff_heston.xi * cfg.t_max.sqrt())
        .max(0.15);
        let dv = v_max / ((nv - 1) as f64);
        let v_grid: Vec<f64> = (0..nv).map(|j| 0.5 * dv + (j as f64) * dv).collect();

        // Initial density p(x, v, 0): exact bilinear Dirac deposition at (x = 0, v = v0)
        // preserving E[x] = 0 and E[v] = v0 without artificial initial variance broadening.
        let mut p = vec![0.0; nx * nv];
        let pos_x = (x_half / dx).clamp(0.0, (nx - 1) as f64 - 1e-9);
        let i0 = (pos_x.floor() as usize).min(nx - 2);
        let wx = pos_x - (i0 as f64);

        let pos_v = ((eff_heston.v0 - v_grid[0]) / dv).clamp(0.0, (nv - 1) as f64 - 1e-9);
        let j0 = (pos_v.floor() as usize).min(nv - 2);
        let wv = pos_v - (j0 as f64);

        let inv_cell = 1.0 / (dx * dv);
        p[i0 * nv + j0] = (1.0 - wx) * (1.0 - wv) * inv_cell;
        p[(i0 + 1) * nv + j0] = wx * (1.0 - wv) * inv_cell;
        p[i0 * nv + (j0 + 1)] = (1.0 - wx) * wv * inv_cell;
        p[(i0 + 1) * nv + (j0 + 1)] = wx * wv * inv_cell;

        let mut times = Vec::with_capacity(nt + 1);
        let mut lev_values = Vec::with_capacity((nt + 1) * nx);
        let (l_min, l_max) = cfg.leverage_bounds;

        // t = 0 leverage slice: L(S, 0) = sigma_Dup(S, 0) / sqrt(v0)
        times.push(0.0);
        let sqrt_v0 = eff_heston.v0.sqrt();
        for &s in &spots {
            let l0 = (local_vol.eval(s, 0.0) / sqrt_v0).clamp(l_min, l_max);
            lev_values.push(l0);
        }

        let mut lev_slice = lev_values[0..nx].to_vec();
        let mut p_next = vec![0.0; nx * nv];
        let mut y0 = vec![0.0; nx * nv];
        let mut y1 = vec![0.0; nx * nv];
        let mut y2 = vec![0.0; nx * nv];
        let mut a0_p = vec![0.0; nx * nv];
        let mut a1_p = vec![0.0; nx * nv];
        let mut a2_p = vec![0.0; nx * nv];
        let mut a0_y2 = vec![0.0; nx * nv];
        let mut rhs_buf = vec![0.0; nx * nv];

        // Reusable tridiagonal buffers
        let mut ax = vec![0.0; nx];
        let mut bx = vec![0.0; nx];
        let mut cx = vec![0.0; nx];
        let mut rx = vec![0.0; nx];
        let mut solx = vec![0.0; nx];
        let mut cpx = vec![0.0; nx];
        let mut dpx = vec![0.0; nx];

        let mut av = vec![0.0; nv];
        let mut bv = vec![0.0; nv];
        let mut cv = vec![0.0; nv];
        let mut rv = vec![0.0; nv];
        let mut solv = vec![0.0; nv];
        let mut cpv = vec![0.0; nv];
        let mut dpv = vec![0.0; nv];

        let mut l_min_seen = lev_slice.iter().copied().fold(f64::INFINITY, f64::min);
        let mut l_max_seen = lev_slice.iter().copied().fold(0.0, f64::max);

        let inv_dx = 1.0 / dx;
        let inv_dx2 = 1.0 / (dx * dx);
        let inv_dv = 1.0 / dv;
        let inv_dv2 = 1.0 / (dv * dv);
        let inv_4dxdv = 0.25 / (dx * dv);
        let xi2 = eff_heston.xi * eff_heston.xi;
        let rho_xi = eff_heston.rho * eff_heston.xi;
        let n_tot = nx * nv;

        let eval_fp_mixed = |p_in: &[f64], l_sl: &[f64], out: &mut [f64]| {
            out.fill(0.0);
            if eff_heston.xi <= 1e-12 || eff_heston.rho.abs() <= 1e-12 {
                return;
            }
            for i in 1..(nx - 1) {
                for j in 1..(nv - 1) {
                    // Transpose the interior mixed stencil. Each source has zero net flux.
                    let g = rho_xi * l_sl[i] * v_grid[j] * p_in[i * nv + j] * inv_4dxdv;
                    out[(i + 1) * nv + j + 1] += g;
                    out[(i + 1) * nv + j - 1] -= g;
                    out[(i - 1) * nv + j + 1] -= g;
                    out[(i - 1) * nv + j - 1] += g;
                }
            }
        };

        let eval_fp_x = |p_in: &[f64], l2_v: &[f64], out: &mut [f64]| {
            for j in 0..nv {
                for i in 0..nx {
                    let a_i = l2_v[i * nv + j];
                    let mu_i = eff_heston.r - eff_heston.q - 0.5 * a_i;
                    let mut flux_diff = 0.0;
                    if i + 1 < nx {
                        let a_p = l2_v[(i + 1) * nv + j];
                        let mu_p = eff_heston.r - eff_heston.q - 0.5 * a_p;
                        let mu_face = 0.5 * (mu_i + mu_p);
                        let a_face = 0.5 * (a_i + a_p);
                        let pec = (mu_face.abs() * dx) / a_face.max(1e-12);
                        let w_up = (pec - 1.5).clamp(0.0, 1.0);
                        let w_l = 0.5 * (1.0 - w_up) + if mu_face >= 0.0 { w_up } else { 0.0 };
                        let w_r = 0.5 * (1.0 - w_up) + if mu_face < 0.0 { w_up } else { 0.0 };
                        let f_r = mu_face * (w_l * p_in[i * nv + j] + w_r * p_in[(i + 1) * nv + j])
                            - 0.5
                                * (a_p * p_in[(i + 1) * nv + j] - a_i * p_in[i * nv + j])
                                * inv_dx;
                        flux_diff -= f_r * inv_dx;
                    }
                    if i > 0 {
                        let a_m = l2_v[(i - 1) * nv + j];
                        let mu_m = eff_heston.r - eff_heston.q - 0.5 * a_m;
                        let mu_face = 0.5 * (mu_m + mu_i);
                        let a_face = 0.5 * (a_m + a_i);
                        let pec = (mu_face.abs() * dx) / a_face.max(1e-12);
                        let w_up = (pec - 1.5).clamp(0.0, 1.0);
                        let w_l = 0.5 * (1.0 - w_up) + if mu_face >= 0.0 { w_up } else { 0.0 };
                        let w_r = 0.5 * (1.0 - w_up) + if mu_face < 0.0 { w_up } else { 0.0 };
                        let f_l = mu_face * (w_l * p_in[(i - 1) * nv + j] + w_r * p_in[i * nv + j])
                            - 0.5
                                * (a_i * p_in[i * nv + j] - a_m * p_in[(i - 1) * nv + j])
                                * inv_dx;
                        flux_diff += f_l * inv_dx;
                    }
                    out[i * nv + j] = flux_diff;
                }
            }
        };

        let eval_fp_v = |p_in: &[f64], out: &mut [f64]| {
            for i in 0..nx {
                for j in 0..nv {
                    let vj = v_grid[j];
                    let mu_v = eff_heston.kappa * (eff_heston.theta - vj);
                    let a_v = xi2 * vj;
                    let mut flux_diff = 0.0;
                    if j + 1 < nv {
                        let vp = v_grid[j + 1];
                        let mu_vp = eff_heston.kappa * (eff_heston.theta - vp);
                        let a_vp = xi2 * vp;
                        let mu_face = 0.5 * (mu_v + mu_vp);
                        let a_face = 0.5 * (a_v + a_vp);
                        let pec = (mu_face.abs() * dv) / a_face.max(1e-12);
                        let w_up = (pec - 1.5).clamp(0.0, 1.0);
                        let w_l = 0.5 * (1.0 - w_up) + if mu_face >= 0.0 { w_up } else { 0.0 };
                        let w_r = 0.5 * (1.0 - w_up) + if mu_face < 0.0 { w_up } else { 0.0 };
                        let f_r = mu_face * (w_l * p_in[i * nv + j] + w_r * p_in[i * nv + (j + 1)])
                            - 0.5
                                * (a_vp * p_in[i * nv + (j + 1)] - a_v * p_in[i * nv + j])
                                * inv_dv;
                        flux_diff -= f_r * inv_dv;
                    }
                    if j > 0 {
                        let vm = v_grid[j - 1];
                        let mu_vm = eff_heston.kappa * (eff_heston.theta - vm);
                        let a_vm = xi2 * vm;
                        let mu_face = 0.5 * (mu_vm + mu_v);
                        let a_face = 0.5 * (a_vm + a_v);
                        let pec = (mu_face.abs() * dv) / a_face.max(1e-12);
                        let w_up = (pec - 1.5).clamp(0.0, 1.0);
                        let w_l = 0.5 * (1.0 - w_up) + if mu_face >= 0.0 { w_up } else { 0.0 };
                        let w_r = 0.5 * (1.0 - w_up) + if mu_face < 0.0 { w_up } else { 0.0 };
                        let f_l = mu_face * (w_l * p_in[i * nv + (j - 1)] + w_r * p_in[i * nv + j])
                            - 0.5
                                * (a_v * p_in[i * nv + j] - a_vm * p_in[i * nv + (j - 1)])
                                * inv_dv;
                        flux_diff += f_l * inv_dv;
                    }
                    out[i * nv + j] = flux_diff;
                }
            }
        };

        let mut final_mass = 1.0;
        let mut peak_mass_correction = 0.0_f64;
        let mut clipped_mass = 0.0;
        let mut l2_v = vec![0.0; n_tot];
        let mut cond_v_slice = vec![eff_heston.v0; nx];

        for step in 1..=nt {
            let t_curr = (step as f64) * dt;
            let t_mid = t_curr - 0.5 * dt;
            for i in 0..nx {
                let l_mid =
                    (local_vol.eval(spots[i], t_mid) / cond_v_slice[i].sqrt()).clamp(l_min, l_max);
                lev_slice[i] = l_mid;
                for j in 0..nv {
                    l2_v[i * nv + j] = l_mid * l_mid * v_grid[j];
                }
            }

            // Use 2 damped Rannacher half-steps on initial Dirac steps, then 2nd-order Craig-Sneyd ADI
            let (n_sub, sub_dt, use_cs) = if step <= 2 {
                (2usize, 0.5 * dt, false)
            } else {
                (1usize, dt, true)
            };

            for _sub in 0..n_sub {
                if !use_cs {
                    eval_fp_mixed(&p, &lev_slice, &mut a0_p);
                    for idx in 0..n_tot {
                        y0[idx] = p[idx] + sub_dt * a0_p[idx];
                    }
                    // Implicit x sweep (alpha_dt = sub_dt)
                    for j in 0..nv {
                        for i in 0..nx {
                            let a_i = l2_v[i * nv + j];
                            let mu_i = eff_heston.r - eff_heston.q - 0.5 * a_i;
                            let (mut diag, mut sub, mut sup) = (1.0, 0.0, 0.0);
                            if i + 1 < nx {
                                let a_p = l2_v[(i + 1) * nv + j];
                                let mu_p = eff_heston.r - eff_heston.q - 0.5 * a_p;
                                let mu_face = 0.5 * (mu_i + mu_p);
                                let a_face = 0.5 * (a_i + a_p);
                                let pec = (mu_face.abs() * dx) / a_face.max(1e-12);
                                let w_up = (pec - 1.5).clamp(0.0, 1.0);
                                let w_l =
                                    0.5 * (1.0 - w_up) + if mu_face >= 0.0 { w_up } else { 0.0 };
                                let w_r =
                                    0.5 * (1.0 - w_up) + if mu_face < 0.0 { w_up } else { 0.0 };
                                diag += sub_dt * (mu_face * w_l * inv_dx + 0.5 * a_i * inv_dx2);
                                sup += sub_dt * (mu_face * w_r * inv_dx - 0.5 * a_p * inv_dx2);
                            }
                            if i > 0 {
                                let a_m = l2_v[(i - 1) * nv + j];
                                let mu_m = eff_heston.r - eff_heston.q - 0.5 * a_m;
                                let mu_face = 0.5 * (mu_m + mu_i);
                                let a_face = 0.5 * (a_m + a_i);
                                let pec = (mu_face.abs() * dx) / a_face.max(1e-12);
                                let w_up = (pec - 1.5).clamp(0.0, 1.0);
                                let w_l =
                                    0.5 * (1.0 - w_up) + if mu_face >= 0.0 { w_up } else { 0.0 };
                                let w_r =
                                    0.5 * (1.0 - w_up) + if mu_face < 0.0 { w_up } else { 0.0 };
                                sub += sub_dt * (-mu_face * w_l * inv_dx - 0.5 * a_m * inv_dx2);
                                diag += sub_dt * (-mu_face * w_r * inv_dx + 0.5 * a_i * inv_dx2);
                            }
                            ax[i] = sub;
                            bx[i] = diag;
                            cx[i] = sup;
                            rx[i] = y0[i * nv + j];
                        }
                        thomas_solve_inplace(&ax, &bx, &cx, &rx, &mut solx, &mut cpx, &mut dpx)?;
                        for i in 0..nx {
                            y1[i * nv + j] = solx[i];
                        }
                    }
                    // Implicit v sweep
                    for i in 0..nx {
                        for j in 0..nv {
                            let vj = v_grid[j];
                            let mu_v = eff_heston.kappa * (eff_heston.theta - vj);
                            let a_v = xi2 * vj;
                            let (mut diag, mut sub, mut sup) = (1.0, 0.0, 0.0);
                            if j + 1 < nv {
                                let vp = v_grid[j + 1];
                                let mu_vp = eff_heston.kappa * (eff_heston.theta - vp);
                                let a_vp = xi2 * vp;
                                let mu_face = 0.5 * (mu_v + mu_vp);
                                let a_face = 0.5 * (a_v + a_vp);
                                let pec = (mu_face.abs() * dv) / a_face.max(1e-12);
                                let w_up = (pec - 1.5).clamp(0.0, 1.0);
                                let w_l =
                                    0.5 * (1.0 - w_up) + if mu_face >= 0.0 { w_up } else { 0.0 };
                                let w_r =
                                    0.5 * (1.0 - w_up) + if mu_face < 0.0 { w_up } else { 0.0 };
                                diag += sub_dt * (mu_face * w_l * inv_dv + 0.5 * a_v * inv_dv2);
                                sup += sub_dt * (mu_face * w_r * inv_dv - 0.5 * a_vp * inv_dv2);
                            }
                            if j > 0 {
                                let vm = v_grid[j - 1];
                                let mu_vm = eff_heston.kappa * (eff_heston.theta - vm);
                                let a_vm = xi2 * vm;
                                let mu_face = 0.5 * (mu_vm + mu_v);
                                let a_face = 0.5 * (a_vm + a_v);
                                let pec = (mu_face.abs() * dv) / a_face.max(1e-12);
                                let w_up = (pec - 1.5).clamp(0.0, 1.0);
                                let w_l =
                                    0.5 * (1.0 - w_up) + if mu_face >= 0.0 { w_up } else { 0.0 };
                                let w_r =
                                    0.5 * (1.0 - w_up) + if mu_face < 0.0 { w_up } else { 0.0 };
                                sub += sub_dt * (-mu_face * w_l * inv_dv - 0.5 * a_vm * inv_dv2);
                                diag += sub_dt * (-mu_face * w_r * inv_dv + 0.5 * a_v * inv_dv2);
                            }
                            av[j] = sub;
                            bv[j] = diag;
                            cv[j] = sup;
                            rv[j] = y1[i * nv + j];
                        }
                        thomas_solve_inplace(&av, &bv, &cv, &rv, &mut solv, &mut cpv, &mut dpv)?;
                        for j in 0..nv {
                            p_next[i * nv + j] = solv[j];
                        }
                    }
                } else {
                    // 2nd-order Craig-Sneyd Forward ADI (theta = 0.5)
                    let adt = 0.5 * sub_dt;
                    eval_fp_mixed(&p, &lev_slice, &mut a0_p);
                    eval_fp_x(&p, &l2_v, &mut a1_p);
                    eval_fp_v(&p, &mut a2_p);
                    for idx in 0..n_tot {
                        y0[idx] = p[idx] + sub_dt * (a0_p[idx] + a1_p[idx] + a2_p[idx]);
                        rhs_buf[idx] = y0[idx] - adt * a1_p[idx];
                    }
                    // Solve (I - adt L_x) Y1 = rhs_buf
                    for j in 0..nv {
                        for i in 0..nx {
                            let a_i = l2_v[i * nv + j];
                            let mu_i = eff_heston.r - eff_heston.q - 0.5 * a_i;
                            let (mut diag, mut sub, mut sup) = (1.0, 0.0, 0.0);
                            if i + 1 < nx {
                                let a_p = l2_v[(i + 1) * nv + j];
                                let mu_p = eff_heston.r - eff_heston.q - 0.5 * a_p;
                                let mu_face = 0.5 * (mu_i + mu_p);
                                let a_face = 0.5 * (a_i + a_p);
                                let pec = (mu_face.abs() * dx) / a_face.max(1e-12);
                                let w_up = (pec - 1.5).clamp(0.0, 1.0);
                                let w_l =
                                    0.5 * (1.0 - w_up) + if mu_face >= 0.0 { w_up } else { 0.0 };
                                let w_r =
                                    0.5 * (1.0 - w_up) + if mu_face < 0.0 { w_up } else { 0.0 };
                                diag += adt * (mu_face * w_l * inv_dx + 0.5 * a_i * inv_dx2);
                                sup += adt * (mu_face * w_r * inv_dx - 0.5 * a_p * inv_dx2);
                            }
                            if i > 0 {
                                let a_m = l2_v[(i - 1) * nv + j];
                                let mu_m = eff_heston.r - eff_heston.q - 0.5 * a_m;
                                let mu_face = 0.5 * (mu_m + mu_i);
                                let a_face = 0.5 * (a_m + a_i);
                                let pec = (mu_face.abs() * dx) / a_face.max(1e-12);
                                let w_up = (pec - 1.5).clamp(0.0, 1.0);
                                let w_l =
                                    0.5 * (1.0 - w_up) + if mu_face >= 0.0 { w_up } else { 0.0 };
                                let w_r =
                                    0.5 * (1.0 - w_up) + if mu_face < 0.0 { w_up } else { 0.0 };
                                sub += adt * (-mu_face * w_l * inv_dx - 0.5 * a_m * inv_dx2);
                                diag += adt * (-mu_face * w_r * inv_dx + 0.5 * a_i * inv_dx2);
                            }
                            ax[i] = sub;
                            bx[i] = diag;
                            cx[i] = sup;
                            rx[i] = rhs_buf[i * nv + j];
                        }
                        thomas_solve_inplace(&ax, &bx, &cx, &rx, &mut solx, &mut cpx, &mut dpx)?;
                        for i in 0..nx {
                            y1[i * nv + j] = solx[i];
                        }
                    }
                    for idx in 0..n_tot {
                        rhs_buf[idx] = y1[idx] - adt * a2_p[idx];
                    }
                    // Solve (I - adt L_v) Y2 = rhs_buf
                    for i in 0..nx {
                        for j in 0..nv {
                            let vj = v_grid[j];
                            let mu_v = eff_heston.kappa * (eff_heston.theta - vj);
                            let a_v = xi2 * vj;
                            let (mut diag, mut sub, mut sup) = (1.0, 0.0, 0.0);
                            if j + 1 < nv {
                                let vp = v_grid[j + 1];
                                let mu_vp = eff_heston.kappa * (eff_heston.theta - vp);
                                let a_vp = xi2 * vp;
                                let mu_face = 0.5 * (mu_v + mu_vp);
                                let a_face = 0.5 * (a_v + a_vp);
                                let pec = (mu_face.abs() * dv) / a_face.max(1e-12);
                                let w_up = (pec - 1.5).clamp(0.0, 1.0);
                                let w_l =
                                    0.5 * (1.0 - w_up) + if mu_face >= 0.0 { w_up } else { 0.0 };
                                let w_r =
                                    0.5 * (1.0 - w_up) + if mu_face < 0.0 { w_up } else { 0.0 };
                                diag += adt * (mu_face * w_l * inv_dv + 0.5 * a_v * inv_dv2);
                                sup += adt * (mu_face * w_r * inv_dv - 0.5 * a_vp * inv_dv2);
                            }
                            if j > 0 {
                                let vm = v_grid[j - 1];
                                let mu_vm = eff_heston.kappa * (eff_heston.theta - vm);
                                let a_vm = xi2 * vm;
                                let mu_face = 0.5 * (mu_vm + mu_v);
                                let a_face = 0.5 * (a_vm + a_v);
                                let pec = (mu_face.abs() * dv) / a_face.max(1e-12);
                                let w_up = (pec - 1.5).clamp(0.0, 1.0);
                                let w_l =
                                    0.5 * (1.0 - w_up) + if mu_face >= 0.0 { w_up } else { 0.0 };
                                let w_r =
                                    0.5 * (1.0 - w_up) + if mu_face < 0.0 { w_up } else { 0.0 };
                                sub += adt * (-mu_face * w_l * inv_dv - 0.5 * a_vm * inv_dv2);
                                diag += adt * (-mu_face * w_r * inv_dv + 0.5 * a_v * inv_dv2);
                            }
                            av[j] = sub;
                            bv[j] = diag;
                            cv[j] = sup;
                            rv[j] = rhs_buf[i * nv + j];
                        }
                        thomas_solve_inplace(&av, &bv, &cv, &rv, &mut solv, &mut cpv, &mut dpv)?;
                        for j in 0..nv {
                            y2[i * nv + j] = solv[j];
                        }
                    }

                    // Predictor-corrector on mixed derivative A0
                    eval_fp_mixed(&y2, &lev_slice, &mut a0_y2);
                    for idx in 0..n_tot {
                        y0[idx] += 0.5 * sub_dt * (a0_y2[idx] - a0_p[idx]);
                        rhs_buf[idx] = y0[idx] - adt * a1_p[idx];
                    }
                    for j in 0..nv {
                        for i in 0..nx {
                            let a_i = l2_v[i * nv + j];
                            let mu_i = eff_heston.r - eff_heston.q - 0.5 * a_i;
                            let (mut diag, mut sub, mut sup) = (1.0, 0.0, 0.0);
                            if i + 1 < nx {
                                let a_p = l2_v[(i + 1) * nv + j];
                                let mu_p = eff_heston.r - eff_heston.q - 0.5 * a_p;
                                let mu_face = 0.5 * (mu_i + mu_p);
                                let a_face = 0.5 * (a_i + a_p);
                                let pec = (mu_face.abs() * dx) / a_face.max(1e-12);
                                let w_up = (pec - 1.5).clamp(0.0, 1.0);
                                let w_l =
                                    0.5 * (1.0 - w_up) + if mu_face >= 0.0 { w_up } else { 0.0 };
                                let w_r =
                                    0.5 * (1.0 - w_up) + if mu_face < 0.0 { w_up } else { 0.0 };
                                diag += adt * (mu_face * w_l * inv_dx + 0.5 * a_i * inv_dx2);
                                sup += adt * (mu_face * w_r * inv_dx - 0.5 * a_p * inv_dx2);
                            }
                            if i > 0 {
                                let a_m = l2_v[(i - 1) * nv + j];
                                let mu_m = eff_heston.r - eff_heston.q - 0.5 * a_m;
                                let mu_face = 0.5 * (mu_m + mu_i);
                                let a_face = 0.5 * (a_m + a_i);
                                let pec = (mu_face.abs() * dx) / a_face.max(1e-12);
                                let w_up = (pec - 1.5).clamp(0.0, 1.0);
                                let w_l =
                                    0.5 * (1.0 - w_up) + if mu_face >= 0.0 { w_up } else { 0.0 };
                                let w_r =
                                    0.5 * (1.0 - w_up) + if mu_face < 0.0 { w_up } else { 0.0 };
                                sub += adt * (-mu_face * w_l * inv_dx - 0.5 * a_m * inv_dx2);
                                diag += adt * (-mu_face * w_r * inv_dx + 0.5 * a_i * inv_dx2);
                            }
                            ax[i] = sub;
                            bx[i] = diag;
                            cx[i] = sup;
                            rx[i] = rhs_buf[i * nv + j];
                        }
                        thomas_solve_inplace(&ax, &bx, &cx, &rx, &mut solx, &mut cpx, &mut dpx)?;
                        for i in 0..nx {
                            y1[i * nv + j] = solx[i];
                        }
                    }
                    for idx in 0..n_tot {
                        rhs_buf[idx] = y1[idx] - adt * a2_p[idx];
                    }
                    for i in 0..nx {
                        for j in 0..nv {
                            let vj = v_grid[j];
                            let mu_v = eff_heston.kappa * (eff_heston.theta - vj);
                            let a_v = xi2 * vj;
                            let (mut diag, mut sub, mut sup) = (1.0, 0.0, 0.0);
                            if j + 1 < nv {
                                let vp = v_grid[j + 1];
                                let mu_vp = eff_heston.kappa * (eff_heston.theta - vp);
                                let a_vp = xi2 * vp;
                                let mu_face = 0.5 * (mu_v + mu_vp);
                                let a_face = 0.5 * (a_v + a_vp);
                                let pec = (mu_face.abs() * dv) / a_face.max(1e-12);
                                let w_up = (pec - 1.5).clamp(0.0, 1.0);
                                let w_l =
                                    0.5 * (1.0 - w_up) + if mu_face >= 0.0 { w_up } else { 0.0 };
                                let w_r =
                                    0.5 * (1.0 - w_up) + if mu_face < 0.0 { w_up } else { 0.0 };
                                diag += adt * (mu_face * w_l * inv_dv + 0.5 * a_v * inv_dv2);
                                sup += adt * (mu_face * w_r * inv_dv - 0.5 * a_vp * inv_dv2);
                            }
                            if j > 0 {
                                let vm = v_grid[j - 1];
                                let mu_vm = eff_heston.kappa * (eff_heston.theta - vm);
                                let a_vm = xi2 * vm;
                                let mu_face = 0.5 * (mu_vm + mu_v);
                                let a_face = 0.5 * (a_vm + a_v);
                                let pec = (mu_face.abs() * dv) / a_face.max(1e-12);
                                let w_up = (pec - 1.5).clamp(0.0, 1.0);
                                let w_l =
                                    0.5 * (1.0 - w_up) + if mu_face >= 0.0 { w_up } else { 0.0 };
                                let w_r =
                                    0.5 * (1.0 - w_up) + if mu_face < 0.0 { w_up } else { 0.0 };
                                sub += adt * (-mu_face * w_l * inv_dv - 0.5 * a_vm * inv_dv2);
                                diag += adt * (-mu_face * w_r * inv_dv + 0.5 * a_v * inv_dv2);
                            }
                            av[j] = sub;
                            bv[j] = diag;
                            cv[j] = sup;
                            rv[j] = rhs_buf[i * nv + j];
                        }
                        thomas_solve_inplace(&av, &bv, &cv, &rv, &mut solv, &mut cpv, &mut dpv)?;
                        for j in 0..nv {
                            p_next[i * nv + j] = solv[j];
                        }
                    }
                }

                // Renormalize small negative-truncation mass drift to maintain strict probability conservation
                let mut mass = 0.0;
                for val in &mut p_next {
                    if *val < 0.0 && val.is_finite() {
                        clipped_mass -= *val * dx * dv;
                        *val = 0.0;
                    }
                    mass += *val * dx * dv;
                }
                if mass <= 1e-12 || !mass.is_finite() {
                    return Err(SlvError::NumericalError(format!(
                        "Fokker-Planck density collapsed at step {step}: mass={mass}"
                    )));
                }
                for val in &mut p_next {
                    *val /= mass;
                }
                final_mass = mass;
                peak_mass_correction = peak_mass_correction.max((1.0 - mass).abs());
                std::mem::swap(&mut p, &mut p_next);
            }

            // Compute calibrated leverage at t_curr directly from evolved density p(x, v, t_curr)
            for i in 0..nx {
                let mut sum_p = 0.0;
                let mut sum_vp = 0.0;
                for j in 0..nv {
                    let pij = p[i * nv + j].max(0.0);
                    sum_p += pij;
                    sum_vp += v_grid[j] * pij;
                }
                let cond_v = if sum_p > 1e-10 {
                    (sum_vp / sum_p).max(1e-6)
                } else {
                    eff_heston.v0
                };
                cond_v_slice[i] = cond_v;
                let l_val = (local_vol.eval(spots[i], t_curr) / cond_v.sqrt()).clamp(l_min, l_max);
                lev_slice[i] = l_val;
                l_min_seen = l_min_seen.min(l_val);
                l_max_seen = l_max_seen.max(l_val);
            }

            times.push(t_curr);
            lev_values.extend_from_slice(&lev_slice);
        }

        let lev_surface = LeverageSurface {
            spots,
            times,
            values: lev_values,
        };
        let process = HestonSLVProcess::new(heston, lev_surface, cfg.mixing)?;
        Ok(SlvCalibrationResult {
            process,
            final_mass,
            peak_mass_correction,
            clipped_mass,
            leverage_range: (l_min_seen, l_max_seen),
        })
    }

    /// Calibrate `HestonSLVProcess` using the **Guyon-Henry-Labordère (2012) Particle Method**:
    /// evolves correlated QE-Andersen / log-Euler particles in parallel via `std::thread::scope`
    /// and estimates `E[v_t | S_t = K]` at every time step via Nadaraya-Watson quartic kernel regression.
    pub fn calibrate_particle(
        heston: HestonParams,
        local_vol: &LocalVolSurface,
        cfg: ParticleCalibConfig,
    ) -> Result<SlvCalibrationResult, SlvError> {
        if cfg.n_particles < 500
            || cfg.n_steps < 5
            || cfg.n_spots < 11
            || !cfg.t_max.is_finite()
            || cfg.t_max <= 0.0
            || !cfg.leverage_bounds.0.is_finite()
            || !cfg.leverage_bounds.1.is_finite()
            || cfg.leverage_bounds.0 <= 0.0
            || cfg.leverage_bounds.0 > cfg.leverage_bounds.1
        {
            return Err(SlvError::InvalidInput(
                "Invalid ParticleCalibConfig dimensions".to_string(),
            ));
        }
        if !(0.0..=1.0).contains(&cfg.mixing)
            || !cfg.bandwidth_mult.is_finite()
            || cfg.bandwidth_mult <= 0.0
        {
            return Err(SlvError::InvalidInput(
                "Invalid mixing or bandwidth_mult in ParticleCalibConfig".to_string(),
            ));
        }

        let mut eff_heston = heston;
        eff_heston.xi *= cfg.mixing;

        let n_p = cfg.n_particles;
        let n_steps = cfg.n_steps;
        let n_spots = cfg.n_spots;
        let dt = cfg.t_max / (n_steps as f64);
        let (l_min, l_max) = cfg.leverage_bounds;

        // Spot grid in log-moneyness centered at S0
        let std_scale = (eff_heston.v0.max(eff_heston.theta) * cfg.t_max)
            .sqrt()
            .max(0.15);
        let x_half = (4.5 * std_scale).clamp(1.0, 2.8);
        let dx = (2.0 * x_half) / ((n_spots - 1) as f64);
        let x_grid: Vec<f64> = (0..n_spots).map(|i| -x_half + (i as f64) * dx).collect();
        let spots: Vec<f64> = x_grid.iter().map(|&x| eff_heston.spot * x.exp()).collect();

        let mut times = Vec::with_capacity(n_steps + 1);
        let mut lev_values = Vec::with_capacity((n_steps + 1) * n_spots);
        times.push(0.0);
        let sqrt_v0 = eff_heston.v0.sqrt();
        for &s in &spots {
            lev_values.push((local_vol.eval(s, 0.0) / sqrt_v0).clamp(l_min, l_max));
        }

        // Contiguous SoA particle state
        let mut x_particles = vec![0.0_f64; n_p]; // x = ln(S / S0)
        let mut v_particles = vec![eff_heston.v0; n_p];
        let mut rngs: Vec<Xoshiro256PlusPlus> = (0..n_p)
            .map(|i| {
                Xoshiro256PlusPlus::new(cfg.seed ^ ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)))
            })
            .collect();

        // Fine projection grid for O(N_particles + N_bins) Nadaraya-Watson quartic kernel regression
        const N_BINS: usize = 241;
        let dx_bin = (2.0 * x_half) / ((N_BINS - 1) as f64);

        let n_threads = default_num_threads();
        let mut lev_slice = lev_values[0..n_spots].to_vec();
        let mut l_min_seen = lev_slice.iter().copied().fold(f64::INFINITY, f64::min);
        let mut l_max_seen = lev_slice.iter().copied().fold(0.0, f64::max);

        let qe = QeStepConsts::new(&eff_heston, dt);
        let chunk = n_p.div_ceil(n_threads);
        let mut bins = vec![([0.0; N_BINS], [0.0; N_BINS], 0.0, 0.0); n_p.div_ceil(chunk)];

        for step in 1..=n_steps {
            let t_curr = (step as f64) * dt;

            // Parallel particle step + variance & log-spot deposit into thread-local kernel bins
            let lev_ref = &lev_slice;

            // Split mutable slices cleanly via std::thread::scope
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(bins.len());
                for (((xc, vc), rc), (bin_w, bin_wv, sx, sx2)) in x_particles
                    .chunks_mut(chunk)
                    .zip(v_particles.chunks_mut(chunk))
                    .zip(rngs.chunks_mut(chunk))
                    .zip(&mut bins)
                {
                    handles.push(s.spawn(move || {
                        bin_w.fill(0.0);
                        bin_wv.fill(0.0);
                        let mut sum_x = 0.0_f64;
                        let mut sum_x2 = 0.0_f64;

                        for idx in 0..xc.len() {
                            let x_i = xc[idx];
                            let v_i = vc[idx].max(1e-8);

                            // Interpolate leverage on x_grid
                            let pos_g =
                                ((x_i + x_half) / dx).clamp(0.0, (n_spots - 1) as f64 - 1e-9);
                            let gi = (pos_g.floor() as usize).min(n_spots - 2);
                            let gf = pos_g - (gi as f64);
                            let lev = lev_ref[gi] + gf * (lev_ref[gi + 1] - lev_ref[gi]);

                            let (z1, z2) = rc[idx].next_normal_pair();
                            let (v_next, drift_c, lin_t, quad_t) = qe.step(v_i, lev, z1, z2);
                            let x_next = x_i + drift_c + lin_t + quad_t;

                            xc[idx] = x_next;
                            vc[idx] = v_next;
                            sum_x += x_next;
                            sum_x2 += x_next * x_next;

                            // Cloud-in-Cell deposit onto fine 1D bins for kernel regression
                            let pos_b =
                                ((x_next + x_half) / dx_bin).clamp(0.0, (N_BINS - 1) as f64 - 1e-9);
                            let bi = (pos_b.floor() as usize).min(N_BINS - 2);
                            let bf = pos_b - (bi as f64);
                            bin_w[bi] += 1.0 - bf;
                            bin_w[bi + 1] += bf;
                            bin_wv[bi] += (1.0 - bf) * v_next;
                            bin_wv[bi + 1] += bf * v_next;
                        }
                        *sx = sum_x;
                        *sx2 = sum_x2;
                    }));
                }
                for handle in handles {
                    handle
                        .join()
                        .map_err(|_| SlvError::NumericalError("Particle worker failed".into()))?;
                }
                Ok::<(), SlvError>(())
            })?;
            let mut total_w = [0.0; N_BINS];
            let mut total_wv = [0.0; N_BINS];
            let mut sum_x = 0.0;
            let mut sum_x2 = 0.0;
            for (bw, bwv, sx, sx2) in &bins {
                for b in 0..N_BINS {
                    total_w[b] += bw[b];
                    total_wv[b] += bwv[b];
                }
                sum_x += sx;
                sum_x2 += sx2;
            }

            let mean_x = sum_x / (n_p as f64);
            let std_x = (sum_x2 / (n_p as f64) - mean_x * mean_x).max(1e-6).sqrt();
            // Silverman rule-of-thumb bandwidth scaled by bandwidth_mult
            let bw =
                (cfg.bandwidth_mult * 1.06 * std_x * (n_p as f64).powf(-0.2)).max(2.0 * dx_bin);

            // Evaluate Nadaraya-Watson quartic kernel regression E[v_t | S_t = S_i] at each spot grid point
            let half_win = (bw / dx_bin).ceil() as isize;
            for i in 0..n_spots {
                let xi = x_grid[i];
                let center_b = ((xi + x_half) / dx_bin).round() as isize;
                let mut num = 0.0;
                let mut den = 0.0;
                let b_lo = (center_b - half_win).max(0) as usize;
                let b_hi = (center_b + half_win).min((N_BINS - 1) as isize) as usize;
                for b in b_lo..=b_hi {
                    let xb = -x_half + (b as f64) * dx_bin;
                    let u = (xi - xb) / bw;
                    if u.abs() < 1.0 {
                        let k_wt = (1.0 - u * u).powi(2);
                        num += k_wt * total_wv[b];
                        den += k_wt * total_w[b];
                    }
                }
                let cond_v = if den > 1e-6 {
                    (num / den).max(1e-6)
                } else {
                    eff_heston.v0
                };
                let lev = (local_vol.eval(spots[i], t_curr) / cond_v.sqrt()).clamp(l_min, l_max);
                lev_slice[i] = lev;
                l_min_seen = l_min_seen.min(lev);
                l_max_seen = l_max_seen.max(lev);
            }

            times.push(t_curr);
            lev_values.extend_from_slice(&lev_slice);
        }

        let lev_surface = LeverageSurface {
            spots,
            times,
            values: lev_values,
        };
        let process = HestonSLVProcess::new(heston, lev_surface, cfg.mixing)?;
        Ok(SlvCalibrationResult {
            process,
            final_mass: 1.0,
            peak_mass_correction: 0.0,
            clipped_mass: 0.0,
            leverage_range: (l_min_seen, l_max_seen),
        })
    }

    /// Quick multi-threaded SLV Monte Carlo vanilla European Call check to verify Dupire/SLV repricing parity.
    pub fn verify_vanilla_repricing(
        process: &HestonSLVProcess,
        strikes: &[f64],
        expiry: f64,
        n_paths: usize,
        n_steps: usize,
        seed: u64,
    ) -> Result<Vec<f64>, SlvError> {
        if strikes.is_empty() || expiry <= 0.0 || n_paths < 100 || n_steps < 5 {
            return Err(SlvError::InvalidInput(
                "Invalid inputs to verify_vanilla_repricing".to_string(),
            ));
        }
        let h = &process.heston;
        let lev = &process.leverage;
        let dt = expiry / (n_steps as f64);
        let df_r = (-h.r * expiry).exp();
        let half_paths = n_paths.div_ceil(2);
        let n_threads = default_num_threads();

        let qe = QeStepConsts::new(h, dt);
        let partial_sums = parallel_for_chunks(half_paths, n_threads, |tid, start, end| {
            let mut rng = Xoshiro256PlusPlus::new(
                seed ^ ((tid as u64 + 1).wrapping_mul(0x517c_c1b7_2722_0a95)),
            );
            let mut sums = vec![0.0_f64; strikes.len()];
            for _ in start..end {
                let mut x_p = 0.0_f64;
                let mut v_p = h.v0;
                let mut x_m = 0.0_f64;
                let mut v_m = h.v0;

                for step in 0..n_steps {
                    let t = (step as f64) * dt;
                    let (z1, z2) = rng.next_normal_pair();

                    // Antithetic pair (+Z, -Z)
                    for (sign, x_cur, v_cur) in
                        [(1.0, &mut x_p, &mut v_p), (-1.0, &mut x_m, &mut v_m)]
                    {
                        let zv = sign * z1;
                        let z_perp = sign * z2;
                        let s_cur = h.spot * x_cur.exp();
                        let l_val = lev.eval(s_cur, t);
                        let (v_next, drift_c, lin_t, quad_t) = qe.step(*v_cur, l_val, zv, z_perp);
                        *x_cur += drift_c + lin_t + quad_t;
                        *v_cur = v_next;
                    }
                }

                let s_t_p = h.spot * x_p.exp();
                let s_t_m = h.spot * x_m.exp();
                for (ki, &k) in strikes.iter().enumerate() {
                    sums[ki] += 0.5 * ((s_t_p - k).max(0.0) + (s_t_m - k).max(0.0));
                }
            }
            Ok(sums)
        })?;

        let mut totals = vec![0.0_f64; strikes.len()];
        for ps in partial_sums {
            for (ki, &val) in ps.iter().enumerate() {
                totals[ki] += val;
            }
        }
        let inv_n = df_r / (half_paths as f64);
        for val in &mut totals {
            *val *= inv_n;
        }
        Ok(totals)
    }
}
