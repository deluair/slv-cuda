#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! CLI entry point (`slv`) for `slv-core` stochastic local volatility, SSVI/Dupire,
//! 2D ADI PDE, and correlated multi-asset exotic Monte Carlo + AAD Greeks.

mod market;
use slv_core::{
    black_scholes_barrier_price, black_scholes_double_barrier_out_price, black_scholes_greeks,
    black_scholes_price, default_num_threads, AdiScheme, BarrierKind, ExoticPayoff, FdGridConfig,
    FdHestonLocalVolEngine, FokkerPlanckConfig, HestonParams, HestonSLVFDMModel, HestonSLVProcess,
    IvQuote, LeverageSurface, LocalVolSurface, McConfig, MultiAssetSlvModel, OptionType,
    ParticleCalibConfig, PdePayoffKind, SlvError, SlvMonteCarloEngine, SsviSurface,
};
use std::env;
use std::fs;
use std::process::ExitCode;
use std::time::Instant;

fn parse_flag_value(args: &[String], flag: &str) -> Option<String> {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return Some(args[i + 1].clone());
        }
    }
    None
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn sample_ssvi_quotes(spot: f64, r: f64, q: f64) -> Result<Vec<IvQuote>, SlvError> {
    // Generate realistic equity-skew SSVI market quotes across 4 expiries x 9 strikes
    let true_surf = SsviSurface::new(
        spot,
        r,
        q,
        -0.55,
        0.85,
        0.35,
        vec![0.25, 0.50, 1.00, 2.00],
        vec![0.0110, 0.0230, 0.0484, 0.1024],
    )?;
    let expiries = [0.25, 0.50, 1.00, 2.00];
    let moneyness = [0.75, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.25];
    let mut quotes = Vec::with_capacity(expiries.len() * moneyness.len());
    for &t in &expiries {
        let fwd = spot * ((r - q) * t).exp();
        for &m in &moneyness {
            let k = fwd * m;
            let iv = true_surf.implied_vol(k, t)?;
            quotes.push(IvQuote {
                expiry: t,
                strike: k,
                implied_vol: iv,
            });
        }
    }
    Ok(quotes)
}

fn run_parity() -> Result<String, SlvError> {
    let spot = 100.0;
    let r = 0.03;
    let q = 0.01;

    // 1. Heston COS vs Carr-Madan FFT vs 2D ADI Craig-Sneyd & Hundsdorfer-Verwer
    let heston = HestonParams::new(spot, r, q, 0.04, 2.0, 0.04, 0.30, -0.60)?;
    let lev_unity = LeverageSurface::unity(spot, 1.0)?;
    let heston_proc = HestonSLVProcess::new(heston, lev_unity, 1.0)?;

    let strikes = [85.0, 95.0, 100.0, 105.0, 115.0];
    let expiry = 1.0;

    let fft_prices = heston.price_fft_at_strikes(expiry, &strikes, OptionType::Call)?;
    let mut max_cos_fft_diff = 0.0_f64;
    let mut max_cos_pde_cs_diff = 0.0_f64;
    let mut max_cos_pde_hv_diff = 0.0_f64;

    for (idx, &k) in strikes.iter().enumerate() {
        let cos_p = heston.price_cos(k, expiry, OptionType::Call)?;
        let fft_p = fft_prices[idx];
        max_cos_fft_diff = max_cos_fft_diff.max((cos_p - fft_p).abs());

        let pde_cs = FdHestonLocalVolEngine::price(
            &heston_proc,
            k,
            expiry,
            OptionType::Call,
            PdePayoffKind::European,
            FdGridConfig {
                nx: 181,
                nv: 65,
                nt: 140,
                scheme: AdiScheme::CraigSneyd,
                rannacher_steps: 1,
            },
        )?;
        let pde_hv = FdHestonLocalVolEngine::price(
            &heston_proc,
            k,
            expiry,
            OptionType::Call,
            PdePayoffKind::European,
            FdGridConfig {
                nx: 181,
                nv: 65,
                nt: 140,
                scheme: AdiScheme::HundsdorferVerwer,
                rannacher_steps: 1,
            },
        )?;
        max_cos_pde_cs_diff = max_cos_pde_cs_diff.max((cos_p - pde_cs.price).abs());
        max_cos_pde_hv_diff = max_cos_pde_hv_diff.max((cos_p - pde_hv.price).abs());
    }

    // 2. Black-Scholes analytical vs 2D ADI PDE (zero vol-of-vol limit)
    let bs_vol = 0.22;
    let bs_heston = HestonParams::new(spot, r, q, bs_vol * bs_vol, 2.0, bs_vol * bs_vol, 0.0, 0.0)?;
    let bs_proc = HestonSLVProcess::new(bs_heston, LeverageSurface::unity(spot, 1.0)?, 1.0)?;
    let bs_exact = black_scholes_price(spot, 100.0, r, q, bs_vol, 1.0, OptionType::Call)?;
    let bs_pde = FdHestonLocalVolEngine::price(
        &bs_proc,
        100.0,
        1.0,
        OptionType::Call,
        PdePayoffKind::European,
        FdGridConfig {
            nx: 201,
            nv: 21,
            nt: 160,
            scheme: AdiScheme::CraigSneyd,
            rannacher_steps: 1,
        },
    )?;
    let bs_pde_diff = (bs_exact - bs_pde.price).abs();

    // 3. Analytical single & double barriers vs 2D ADI PDE
    let bar_exact = black_scholes_barrier_price(
        spot,
        100.0,
        85.0,
        r,
        q,
        bs_vol,
        1.0,
        OptionType::Call,
        BarrierKind::DownOut,
        0.0,
    )?;
    let bar_pde = FdHestonLocalVolEngine::price(
        &bs_proc,
        100.0,
        1.0,
        OptionType::Call,
        PdePayoffKind::SingleBarrier {
            kind: BarrierKind::DownOut,
            barrier: 85.0,
            rebate: 0.0,
        },
        FdGridConfig {
            nx: 221,
            nv: 25,
            nt: 160,
            scheme: AdiScheme::CraigSneyd,
            rannacher_steps: 4,
        },
    )?;
    let barrier_pde_diff = (bar_exact - bar_pde.price).abs();

    let dbar_exact = black_scholes_double_barrier_out_price(
        spot,
        100.0,
        80.0,
        125.0,
        r,
        q,
        bs_vol,
        1.0,
        OptionType::Call,
    )?;
    let dbar_pde = FdHestonLocalVolEngine::price(
        &bs_proc,
        100.0,
        1.0,
        OptionType::Call,
        PdePayoffKind::DoubleBarrierOut {
            lower_barrier: 80.0,
            upper_barrier: 125.0,
        },
        FdGridConfig {
            nx: 221,
            nv: 25,
            nt: 160,
            scheme: AdiScheme::CraigSneyd,
            rannacher_steps: 4,
        },
    )?;
    let double_barrier_pde_diff = (dbar_exact - dbar_pde.price).abs();

    // 4. SSVI Calibration + Arbitrage-free + Dupire/SLV Vanilla Repricing Parity
    let quotes = sample_ssvi_quotes(spot, r, q)?;
    let ssvi = SsviSurface::calibrate(spot, r, q, &quotes)?;
    let arb = ssvi.check_arbitrage();
    let local_vol = LocalVolSurface::from_ssvi(&ssvi, 91, 41, 0.35, 2.5, 1.0)?;

    let slv_fp = HestonSLVFDMModel::calibrate_fokker_planck(
        heston,
        &local_vol,
        FokkerPlanckConfig {
            nx: 101,
            nv: 81,
            nt: 80,
            t_max: 1.0,
            mixing: 0.65,
            leverage_bounds: (0.25, 3.0),
        },
    )?;
    let slv_part = HestonSLVFDMModel::calibrate_particle(
        heston,
        &local_vol,
        ParticleCalibConfig {
            n_particles: 32_768,
            n_steps: 50,
            n_spots: 61,
            t_max: 1.0,
            mixing: 0.65,
            bandwidth_mult: 1.25,
            seed: 42,
            leverage_bounds: (0.25, 3.0),
        },
    )?;

    let mut max_slv_dupire_diff = 0.0_f64;
    for &k in &[90.0, 100.0, 110.0] {
        let iv_mkt = ssvi.implied_vol(k, 1.0)?;
        let bs_ref = black_scholes_price(spot, k, r, q, iv_mkt, 1.0, OptionType::Call)?;
        let pde_fp = FdHestonLocalVolEngine::price(
            &slv_fp.process,
            k,
            1.0,
            OptionType::Call,
            PdePayoffKind::European,
            FdGridConfig::default(),
        )?;
        let pde_pt = FdHestonLocalVolEngine::price(
            &slv_part.process,
            k,
            1.0,
            OptionType::Call,
            PdePayoffKind::European,
            FdGridConfig::default(),
        )?;
        max_slv_dupire_diff = max_slv_dupire_diff
            .max((bs_ref - pde_fp.price).abs())
            .max((bs_ref - pde_pt.price).abs());
    }

    // 5. Pathwise AAD Delta/Vega vs exact Black-Scholes Greeks
    let (_, bs_delta, bs_gamma, bs_vega) =
        black_scholes_greeks(spot, 100.0, r, q, bs_vol, 1.0, OptionType::Call)?;
    let mc_bs = SlvMonteCarloEngine::price_with_greeks(
        &MultiAssetSlvModel::single(bs_proc)?,
        &ExoticPayoff::Vanilla {
            opt_type: OptionType::Call,
            strike: 100.0,
            expiry: 1.0,
        },
        McConfig {
            n_paths: 65_536,
            n_steps: 24,
            use_sobol: true,
            seed: 7,
            brownian_bridge: false,
            aad_smooth_eps: 0.005,
        },
    )?;
    let mc_bs_price_diff = (mc_bs.price - bs_exact).abs();
    let mc_bs_delta_diff = (mc_bs.deltas[0] - bs_delta).abs();
    let mc_bs_vega_diff = (mc_bs.vegas[0] - bs_vega).abs();
    let mc_bs_gamma_diff = (mc_bs.cross_gamma[0] - bs_gamma).abs();

    Ok(format!(
        "{{\n\
  \"cos_fft_max_diff\": {max_cos_fft_diff:.12e},\n\
  \"cos_pde_cs_max_diff\": {max_cos_pde_cs_diff:.12e},\n\
  \"cos_pde_hv_max_diff\": {max_cos_pde_hv_diff:.12e},\n\
  \"bs_pde_diff\": {bs_pde_diff:.12e},\n\
  \"barrier_pde_diff\": {barrier_pde_diff:.12e},\n\
  \"double_barrier_pde_diff\": {double_barrier_pde_diff:.12e},\n\
  \"ssvi_arbitrage_free\": {},\n\
  \"ssvi_min_g_density\": {:.12e},\n\
  \"ssvi_min_dw_dt\": {:.12e},\n\
  \"fp_peak_mass_correction\": {:.12e},\n\
  \"fp_clipped_mass\": {:.12e},\n\
  \"slv_fp_final_mass\": {:.12e},\n\
  \"slv_dupire_reprice_max_diff\": {max_slv_dupire_diff:.12e},\n\
  \"mc_bs_price_diff\": {mc_bs_price_diff:.12e},\n\
  \"mc_bs_delta_diff\": {mc_bs_delta_diff:.12e},\n\
  \"mc_bs_vega_diff\": {mc_bs_vega_diff:.12e},\n\
  \"mc_bs_gamma_diff\": {mc_bs_gamma_diff:.12e}\n\
}}",
        arb.is_arbitrage_free,
        arb.min_g_density,
        arb.min_dw_dt,
        slv_fp.peak_mass_correction,
        slv_fp.clipped_mass,
        slv_fp.final_mass,
    ))
}

fn run_bench(
    n_paths: usize,
    n_steps: usize,
    nx: usize,
    nv: usize,
    nt: usize,
) -> Result<String, SlvError> {
    let t0 = Instant::now();
    let spot = 100.0;
    let r = 0.035;
    let q1 = 0.015;

    // 1. 2D ADI Craig-Sneyd PDE pricing (Heston SLV European Call K=100, T=1.0)
    let heston1 = HestonParams::new(spot, r, q1, 0.04, 2.0, 0.0484, 0.35, -0.60)?;
    let lev1 = LeverageSurface::unity(spot, 2.0)?;
    let proc1 = HestonSLVProcess::new(heston1, lev1.clone(), 0.70)?;

    let pde_cfg_cs = FdGridConfig {
        nx,
        nv,
        nt,
        scheme: AdiScheme::CraigSneyd,
        rannacher_steps: 2,
    };
    let pde_euro_cs = FdHestonLocalVolEngine::price(
        &proc1,
        100.0,
        1.0,
        OptionType::Call,
        PdePayoffKind::European,
        pde_cfg_cs,
    )?;

    // 2. Multi-threaded Correlated 3-Asset Worst-of Phoenix MC + Pathwise/AAD Greeks
    let heston2 = HestonParams::new(100.0, r, 0.01, 0.05, 1.8, 0.055, 0.32, -0.50)?;
    let heston3 = HestonParams::new(100.0, r, 0.02, 0.036, 2.2, 0.042, 0.28, -0.55)?;
    let proc2 = HestonSLVProcess::new(heston2, lev1.clone(), 0.70)?;
    let proc3 = HestonSLVProcess::new(heston3, lev1, 0.70)?;
    let corr = vec![1.0, 0.65, 0.45, 0.65, 1.0, 0.55, 0.45, 0.55, 1.0];
    let model3 = MultiAssetSlvModel::new(vec![proc1, proc2, proc3], corr)?;

    let mc_cfg = McConfig {
        n_paths,
        n_steps,
        use_sobol: false,
        seed: 2026,
        brownian_bridge: false,
        aad_smooth_eps: 0.005,
    };
    let phoenix = SlvMonteCarloEngine::price_with_greeks(
        &model3,
        &ExoticPayoff::WorstOfPhoenix {
            obs_times: vec![0.5, 1.0, 1.5, 2.0],
            autocall_level: 1.00,
            coupon_barrier: 0.75,
            coupon_rate: 0.03,
            memory_coupon: true,
            knock_in_barrier: 0.65,
            put_strike_level: 1.00,
            notional: 100.0,
        },
        mc_cfg,
    )?;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let threads = default_num_threads();

    Ok(format!(
        "{{\n\
  \"threads\": {threads},\n\
  \"elapsed_ms\": {elapsed_ms:.4},\n\
  \"pde_euro_cs_price\": {:.10},\n\
  \"pde_euro_cs_delta\": {:.10},\n\
  \"phoenix_price\": {:.10},\n\
  \"phoenix_std_error\": {:.10},\n\
  \"phoenix_delta0\": {:.10},\n\
  \"phoenix_delta1\": {:.10},\n\
  \"phoenix_delta2\": {:.10},\n\
  \"phoenix_vega0\": {:.10},\n\
  \"phoenix_cross_gamma_01\": {:.10}\n\
}}",
        pde_euro_cs.price,
        pde_euro_cs.delta,
        phoenix.price,
        phoenix.std_error,
        phoenix.deltas[0],
        phoenix.deltas[1],
        phoenix.deltas[2],
        phoenix.vegas[0],
        phoenix.cross_gamma[1],
    ))
}

fn run_mc_exotics(n_paths: usize, n_steps: usize) -> Result<String, SlvError> {
    let spot = 100.0;
    let r = 0.03;
    let q = 0.01;
    let heston = HestonParams::new(spot, r, q, 0.04, 2.0, 0.04, 0.30, -0.60)?;
    let proc = HestonSLVProcess::new(heston, LeverageSurface::unity(spot, 2.0)?, 1.0)?;
    let model1 = MultiAssetSlvModel::single(proc.clone())?;

    let mc_cfg = McConfig {
        n_paths,
        n_steps,
        use_sobol: true,
        seed: 77,
        brownian_bridge: true,
        aad_smooth_eps: 0.005,
    };

    let barrier = SlvMonteCarloEngine::price_with_greeks(
        &model1,
        &ExoticPayoff::DiscreteBarrier {
            opt_type: OptionType::Call,
            kind: BarrierKind::DownOut,
            strike: 100.0,
            barrier: 85.0,
            rebate: 0.0,
            monitoring_times: (1..=12).map(|m| m as f64 / 12.0).collect(),
            expiry: 1.0,
        },
        mc_cfg,
    )?;

    let dnt = SlvMonteCarloEngine::price_with_greeks(
        &model1,
        &ExoticPayoff::DoubleNoTouch {
            lower_barrier: 82.0,
            upper_barrier: 122.0,
            notional: 100.0,
            monitoring_times: (1..=12).map(|m| m as f64 / 12.0).collect(),
            expiry: 1.0,
        },
        mc_cfg,
    )?;

    let cliquet = SlvMonteCarloEngine::price_with_greeks(
        &model1,
        &ExoticPayoff::Cliquet {
            reset_times: vec![0.25, 0.50, 0.75, 1.00],
            local_floor: -0.05,
            local_cap: 0.08,
            global_floor: 0.0,
            global_cap: 0.25,
            notional: 100.0,
        },
        mc_cfg,
    )?;

    let tarf = SlvMonteCarloEngine::price_with_greeks(
        &model1,
        &ExoticPayoff::Tarf {
            fixing_times: vec![0.25, 0.50, 0.75, 1.00],
            strike: 100.0,
            notional_per_fixing: 1.0,
            target_cap: 12.0,
            downside_leverage: 2.0,
            downside_trigger: Some(92.0),
        },
        mc_cfg,
    )?;

    Ok(format!(
        "{{\n\
  \"discrete_barrier_price\": {:.8},\n\
  \"discrete_barrier_delta\": {:.8},\n\
  \"dnt_price\": {:.8},\n\
  \"dnt_delta\": {:.8},\n\
  \"cliquet_price\": {:.8},\n\
  \"cliquet_delta\": {:.8},\n\
  \"cliquet_vega\": {:.8},\n\
  \"tarf_price\": {:.8},\n\
  \"tarf_delta\": {:.8}\n\
}}",
        barrier.price,
        barrier.deltas[0],
        dnt.price,
        dnt.deltas[0],
        cliquet.price,
        cliquet.deltas[0],
        cliquet.vegas[0],
        tarf.price,
        tarf.deltas[0],
    ))
}

fn run_core(args: &[String]) -> Result<(), SlvError> {
    if has_flag(args, "--help") || has_flag(args, "-h") {
        println!(
            "slv - Stochastic Local Volatility & Exotic Derivatives Engine\n\
             Usage:\n\
               slv --mode parity\n\
               slv --mode bench [--paths 32768] [--steps 64] [--nx 121] [--nv 51] [--nt 80] [--out path.json]\n\
               slv --mode mc-exotics [--paths 16384] [--steps 48]\n\
               slv --mode replay --input chain.csv --history industry.csv\n\
               slv --mode market --input chain.csv|chain.json\n\
               slv --mode ssvi-dupire [--input chain.csv]\n\
               slv --mode slv-calibrate [--input chain.csv]\n\
               slv --mode fdm-price"
        );
        return Ok(());
    }

    let mode = parse_flag_value(args, "--mode").unwrap_or_else(|| "parity".to_string());
    let numeric = |flag: &str, default: usize| -> Result<usize, SlvError> {
        if !has_flag(args, flag) {
            return Ok(default);
        }
        parse_flag_value(args, flag)
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| SlvError::InvalidInput(format!("Invalid {flag}")))
    };
    let n_paths = numeric("--paths", 32_768)?;
    let n_steps = numeric("--steps", 64)?;
    let nx = numeric("--nx", 121)?;
    let nv = numeric("--nv", 51)?;
    let nt = numeric("--nt", 80)?;
    if has_flag(args, "--input")
        && (!matches!(
            mode.as_str(),
            "market" | "replay" | "ssvi-dupire" | "slv-calibrate"
        ) || parse_flag_value(args, "--input").is_none())
    {
        return Err(SlvError::InvalidInput(
            "Missing input path or mode does not accept --input".into(),
        ));
    }

    let out_json = match mode.as_str() {
        "parity" => run_parity()?,
        "replay" => market::replay(
            &parse_flag_value(args, "--input")
                .ok_or_else(|| SlvError::InvalidInput("Missing --input".into()))?,
            &parse_flag_value(args, "--history")
                .ok_or_else(|| SlvError::InvalidInput("Missing --history".into()))?,
            parse_flag_value(args, "--dump"),
        )?,
        "market" | "ssvi-dupire" if mode == "market" || has_flag(args, "--input") => market::fit(
            &parse_flag_value(args, "--input")
                .ok_or_else(|| SlvError::InvalidInput("Missing --input".into()))?,
        )?
        .1
        .to_string(),
        "bench" => run_bench(n_paths, n_steps, nx, nv, nt)?,
        "mc-exotics" => run_mc_exotics(n_paths, n_steps)?,
        "ssvi-dupire" => {
            let quotes = sample_ssvi_quotes(100.0, 0.03, 0.01)?;
            let ssvi = SsviSurface::calibrate(100.0, 0.03, 0.01, &quotes)?;
            let arb = ssvi.check_arbitrage();
            let lv = ssvi.local_vol(100.0, 1.0)?;
            format!(
                "{{\"rho\": {:.6}, \"eta\": {:.6}, \"gamma\": {:.6}, \"local_vol_atm_1y\": {:.6}, \"arbitrage_free\": {}}}",
                ssvi.rho, ssvi.eta, ssvi.gamma, lv, arb.is_arbitrage_free
            )
        }
        "slv-calibrate" => {
            let (ssvi, horizon) = if let Some(path) = parse_flag_value(args, "--input") {
                let (fit, _) = market::fit(&path)?;
                let t = fit.expiries[0];
                (fit, t)
            } else {
                let quotes = sample_ssvi_quotes(100.0, 0.03, 0.01)?;
                (SsviSurface::calibrate(100.0, 0.03, 0.01, &quotes)?, 1.0)
            };
            let lv = LocalVolSurface::from_ssvi(&ssvi, 321, 97, 0.4, 2.5, horizon)?;
            let variance = ssvi.theta_and_deriv(horizon).0 / horizon;
            let heston = HestonParams::new(
                ssvi.spot, ssvi.r, ssvi.q, variance, 2.0, variance, 0.35, -0.60,
            )?;
            let fp = HestonSLVFDMModel::calibrate_fokker_planck(
                heston,
                &lv,
                FokkerPlanckConfig {
                    nx: 241,
                    nv: 121,
                    nt: 160,
                    t_max: horizon,
                    ..Default::default()
                },
            )?;
            let pt = HestonSLVFDMModel::calibrate_particle(
                heston,
                &lv,
                ParticleCalibConfig {
                    n_spots: 161,
                    n_steps: 96,
                    t_max: horizon,
                    ..Default::default()
                },
            )?;
            let k = ssvi.forward(horizon);
            let iv = ssvi.implied_vol(k, horizon)?;
            let reference =
                black_scholes_price(ssvi.spot, k, ssvi.r, ssvi.q, iv, horizon, OptionType::Call)?;
            let price = |process: &HestonSLVProcess, scheme| {
                FdHestonLocalVolEngine::price(
                    process,
                    k,
                    horizon,
                    OptionType::Call,
                    PdePayoffKind::European,
                    FdGridConfig {
                        nx: 301,
                        nv: 101,
                        nt: 160,
                        scheme,
                        ..Default::default()
                    },
                )
                .map(|v| v.price)
            };
            serde_json::json!({"fp_mass":fp.final_mass,"peak_mass_correction":fp.peak_mass_correction,"clipped_mass":fp.clipped_mass,"fp_lev_range":fp.leverage_range,"particle_lev_range":pt.leverage_range,
                "strike":k,"expiry":horizon,"ssvi_call":reference,"fp_cs":price(&fp.process,AdiScheme::CraigSneyd)?,"fp_mcs":price(&fp.process,AdiScheme::ModifiedCraigSneyd)?,"fp_hv":price(&fp.process,AdiScheme::HundsdorferVerwer)?,"particle_hv":price(&pt.process,AdiScheme::HundsdorferVerwer)?}).to_string()
        }
        "fdm-price" => {
            let heston = HestonParams::new(100.0, 0.03, 0.01, 0.04, 2.0, 0.04, 0.30, -0.60)?;
            let proc = HestonSLVProcess::new(heston, LeverageSurface::unity(100.0, 1.0)?, 1.0)?;
            let res_cs = FdHestonLocalVolEngine::price(
                &proc,
                100.0,
                1.0,
                OptionType::Call,
                PdePayoffKind::European,
                FdGridConfig {
                    nx,
                    nv,
                    nt,
                    scheme: AdiScheme::CraigSneyd,
                    rannacher_steps: 4,
                },
            )?;
            let res_hv = FdHestonLocalVolEngine::price(
                &proc,
                100.0,
                1.0,
                OptionType::Call,
                PdePayoffKind::European,
                FdGridConfig {
                    nx,
                    nv,
                    nt,
                    scheme: AdiScheme::HundsdorferVerwer,
                    rannacher_steps: 4,
                },
            )?;
            format!(
                "{{\"craig_sneyd_price\": {:.8}, \"craig_sneyd_delta\": {:.8}, \"hv_price\": {:.8}, \"hv_delta\": {:.8}}}",
                res_cs.price, res_cs.delta, res_hv.price, res_hv.delta
            )
        }
        other => {
            return Err(SlvError::InvalidInput(format!("Unknown --mode '{other}'")));
        }
    };

    if let Some(out_path) = parse_flag_value(args, "--out") {
        fs::write(&out_path, format!("{out_json}\n"))
            .map_err(|e| SlvError::InvalidInput(format!("Failed writing {out_path}: {e}")))?;
    }
    println!("{out_json}");
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run_core(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("slv error: {err}");
            ExitCode::FAILURE
        }
    }
}
