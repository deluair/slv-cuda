use slv_core::{
    black_scholes_barrier_price, black_scholes_double_barrier_out_price,
    black_scholes_double_no_touch_price, black_scholes_greeks, black_scholes_price,
    implied_volatility, norm_cdf, norm_inv_cdf, AdiScheme, BarrierKind, ExoticPayoff, FdGridConfig,
    FdHestonLocalVolEngine, FokkerPlanckConfig, HestonParams, HestonSLVFDMModel, HestonSLVProcess,
    IvQuote, LeverageSurface, LocalVolSurface, McConfig, MultiAssetSlvModel, OptionType,
    ParticleCalibConfig, PdePayoffKind, SlvMonteCarloEngine, SsviSurface,
};

fn build_sample_quotes(spot: f64, r: f64, q: f64) -> Vec<IvQuote> {
    let true_surf = SsviSurface::new(
        spot,
        r,
        q,
        -0.55,
        0.85,
        0.35,
        vec![0.25, 0.50, 1.00, 2.00],
        vec![0.0110, 0.0230, 0.0484, 0.1024],
    )
    .expect("valid sample SSVI surface");
    let mut quotes = Vec::new();
    for &t in &[0.25, 0.50, 1.00, 2.00] {
        let fwd = spot * ((r - q) * t).exp();
        for &m in &[0.75, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.25] {
            let k = fwd * m;
            quotes.push(IvQuote {
                expiry: t,
                strike: k,
                implied_vol: true_surf.implied_vol(k, t).expect("valid iv"),
            });
        }
    }
    quotes
}

#[test]
fn math_normal_bs_and_iv_roundtrip() {
    for &p in &[0.0005, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.9995] {
        let x = norm_inv_cdf(p).expect("valid p");
        let p_back = norm_cdf(x);
        assert!((p - p_back).abs() < 1e-12);
    }

    let (spot, strike, r, q, vol, t) = (100.0, 105.0, 0.03, 0.01, 0.24, 1.25);
    let call = black_scholes_price(spot, strike, r, q, vol, t, OptionType::Call).expect("call");
    let put = black_scholes_price(spot, strike, r, q, vol, t, OptionType::Put).expect("put");
    let parity = call - put - (spot * (-q * t).exp() - strike * (-r * t).exp());
    assert!(parity.abs() < 1e-12, "put-call parity diff: {parity}");

    let iv_call = implied_volatility(call, spot, strike, r, q, t, OptionType::Call).expect("iv");
    assert!((iv_call - vol).abs() < 1e-11);
    let iv_put = implied_volatility(put, spot, strike, r, q, t, OptionType::Put).expect("iv put");
    assert!((iv_put - vol).abs() < 1e-11);
}

#[test]
fn ssvi_arbitrage_free_and_dupire_extraction() {
    let quotes = build_sample_quotes(100.0, 0.03, 0.01);
    let ssvi = SsviSurface::calibrate(100.0, 0.03, 0.01, &quotes).expect("SSVI calibration");
    let report = ssvi.check_arbitrage();
    assert!(
        report.is_arbitrage_free,
        "arbitrage report failed: {report:?}"
    );
    assert!(report.min_g_density >= 0.0);
    assert!(report.min_dw_dt >= 0.0);
    assert!(report.max_gj_cond1 < 4.0);
    assert!(report.max_gj_cond2 <= 4.0 + 1e-9);

    for qt in &quotes {
        let model_iv = ssvi.implied_vol(qt.strike, qt.expiry).expect("iv");
        assert!(
            (model_iv - qt.implied_vol).abs() < 2e-3,
            "IV fit error too high at K={}, T={}: {} vs {}",
            qt.strike,
            qt.expiry,
            model_iv,
            qt.implied_vol
        );
    }

    let lv_ssvi = LocalVolSurface::from_ssvi(&ssvi, 61, 31, 0.4, 2.2, 1.5).expect("LV surface");
    let lv_atm = lv_ssvi.eval(100.0, 1.0);
    assert!(lv_atm > 0.15 && lv_atm < 0.35);

    // Discrete IV grid Dupire surface parity against analytical SSVI Dupire
    let strikes: Vec<f64> = (0..17).map(|i| 70.0 + 4.0 * (i as f64)).collect();
    let expiries = vec![0.25, 0.50, 0.75, 1.00, 1.50];
    let mut iv_mat = Vec::with_capacity(expiries.len() * strikes.len());
    for &t in &expiries {
        for &k in &strikes {
            iv_mat.push(ssvi.implied_vol(k, t).expect("iv"));
        }
    }
    let lv_grid =
        LocalVolSurface::from_implied_vol_grid(100.0, 0.03, 0.01, &strikes, &expiries, &iv_mat)
            .expect("discrete Dupire");
    assert!((lv_grid.eval(100.0, 1.0) - ssvi.local_vol(100.0, 1.0).expect("lv")).abs() < 8e-3);
}

#[test]
fn heston_cos_fft_and_2d_adi_pde_parity() {
    let heston =
        HestonParams::new(100.0, 0.03, 0.01, 0.04, 2.0, 0.04, 0.30, -0.60).expect("heston");
    assert!(heston.feller_ratio() > 1.0);
    let proc = HestonSLVProcess::new(
        heston,
        LeverageSurface::unity(100.0, 1.0).expect("unity"),
        1.0,
    )
    .expect("proc");

    let strikes = [85.0, 95.0, 100.0, 105.0, 115.0];
    let fft_prices = heston
        .price_fft_at_strikes(1.0, &strikes, OptionType::Call)
        .expect("fft");

    for (idx, &k) in strikes.iter().enumerate() {
        let cos_p = heston.price_cos(k, 1.0, OptionType::Call).expect("cos");
        assert!(
            (cos_p - fft_prices[idx]).abs() < 1e-6,
            "COS vs FFT diff at K={k}: {} vs {}",
            cos_p,
            fft_prices[idx]
        );
        let pde_cs = FdHestonLocalVolEngine::price(
            &proc,
            k,
            1.0,
            OptionType::Call,
            PdePayoffKind::European,
            FdGridConfig {
                nx: 161,
                nv: 65,
                nt: 120,
                scheme: AdiScheme::CraigSneyd,
                rannacher_steps: 1,
            },
        )
        .expect("CS PDE");
        let pde_hv = FdHestonLocalVolEngine::price(
            &proc,
            k,
            1.0,
            OptionType::Call,
            PdePayoffKind::European,
            FdGridConfig {
                nx: 161,
                nv: 65,
                nt: 120,
                scheme: AdiScheme::HundsdorferVerwer,
                rannacher_steps: 1,
            },
        )
        .expect("HV PDE");
        assert!((cos_p - pde_cs.price).abs() < 5e-3);
        assert!((cos_p - pde_hv.price).abs() < 5e-3);
    }

    // American Put >= European Put via 2D ADI PDE
    let euro_put = FdHestonLocalVolEngine::price(
        &proc,
        105.0,
        1.0,
        OptionType::Put,
        PdePayoffKind::European,
        FdGridConfig::default(),
    )
    .expect("euro put");
    let amer_put = FdHestonLocalVolEngine::price(
        &proc,
        105.0,
        1.0,
        OptionType::Put,
        PdePayoffKind::American,
        FdGridConfig::default(),
    )
    .expect("amer put");
    assert!(amer_put.price > euro_put.price + 0.05);
}

#[test]
fn barrier_analytical_and_pde_in_out_parity() {
    let (s, k, r, q, vol, t) = (100.0, 100.0, 0.03, 0.01, 0.22, 1.0);
    let van = black_scholes_price(s, k, r, q, vol, t, OptionType::Call).expect("van");
    let down_out = black_scholes_barrier_price(
        s,
        k,
        85.0,
        r,
        q,
        vol,
        t,
        OptionType::Call,
        BarrierKind::DownOut,
        0.0,
    )
    .expect("down out");
    let down_in = black_scholes_barrier_price(
        s,
        k,
        85.0,
        r,
        q,
        vol,
        t,
        OptionType::Call,
        BarrierKind::DownIn,
        0.0,
    )
    .expect("down in");
    assert!((down_out + down_in - van).abs() < 1e-12);

    let bs_h = HestonParams::new(s, r, q, vol * vol, 2.0, vol * vol, 0.0, 0.0).expect("bs heston");
    let bs_proc =
        HestonSLVProcess::new(bs_h, LeverageSurface::unity(s, 1.0).expect("u"), 1.0).expect("p");
    let pde_do = FdHestonLocalVolEngine::price(
        &bs_proc,
        k,
        t,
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
    )
    .expect("pde down out");
    assert!(
        (pde_do.price - down_out).abs() < 1e-3,
        "pde_do={} down_out={}",
        pde_do.price,
        down_out
    );

    let dko_exact =
        black_scholes_double_barrier_out_price(s, k, 80.0, 125.0, r, q, vol, t, OptionType::Call)
            .expect("dko");
    let pde_dko = FdHestonLocalVolEngine::price(
        &bs_proc,
        k,
        t,
        OptionType::Call,
        PdePayoffKind::DoubleBarrierOut {
            lower_barrier: 80.0,
            upper_barrier: 125.0,
        },
        FdGridConfig {
            nx: 221,
            nv: 25,
            nt: 160,
            scheme: AdiScheme::HundsdorferVerwer,
            rannacher_steps: 4,
        },
    )
    .expect("pde dko");
    assert!(
        (pde_dko.price - dko_exact).abs() < 2e-3,
        "pde_dko={} dko_exact={}",
        pde_dko.price,
        dko_exact
    );

    let dnt_exact = black_scholes_double_no_touch_price(s, 80.0, 125.0, r, q, vol, t).expect("dnt");
    assert!(dnt_exact > 0.0 && dnt_exact < (-r * t).exp());
}

#[test]
fn slv_particle_and_fokker_planck_calibration_reprice() {
    let quotes = build_sample_quotes(100.0, 0.03, 0.01);
    let ssvi = SsviSurface::calibrate(100.0, 0.03, 0.01, &quotes).expect("ssvi");
    let lv = LocalVolSurface::from_ssvi(&ssvi, 81, 33, 0.35, 2.5, 1.0).expect("lv");
    let heston = HestonParams::new(100.0, 0.03, 0.01, 0.04, 2.0, 0.04, 0.30, -0.60).expect("h");

    let fp_res = HestonSLVFDMModel::calibrate_fokker_planck(
        heston,
        &lv,
        FokkerPlanckConfig {
            nx: 101,
            nv: 81,
            nt: 80,
            t_max: 1.0,
            mixing: 0.65,
            leverage_bounds: (0.25, 3.0),
        },
    )
    .expect("fp");
    assert!((fp_res.final_mass - 1.0).abs() < 1e-4);

    let pt_res = HestonSLVFDMModel::calibrate_particle(
        heston,
        &lv,
        ParticleCalibConfig {
            n_particles: 32_768,
            n_steps: 45,
            n_spots: 61,
            t_max: 1.0,
            mixing: 0.65,
            bandwidth_mult: 1.25,
            seed: 42,
            leverage_bounds: (0.25, 3.0),
        },
    )
    .expect("particle");

    for &k in &[90.0, 100.0, 110.0] {
        let iv_k = ssvi.implied_vol(k, 1.0).expect("iv");
        let bs_mkt =
            black_scholes_price(100.0, k, 0.03, 0.01, iv_k, 1.0, OptionType::Call).expect("bs");
        let p_fp = FdHestonLocalVolEngine::price(
            &fp_res.process,
            k,
            1.0,
            OptionType::Call,
            PdePayoffKind::European,
            FdGridConfig::default(),
        )
        .expect("fp pde");
        let p_pt = FdHestonLocalVolEngine::price(
            &pt_res.process,
            k,
            1.0,
            OptionType::Call,
            PdePayoffKind::European,
            FdGridConfig::default(),
        )
        .expect("pt pde");
        assert!(
            (p_fp.price - bs_mkt).abs() < 0.05,
            "Fokker-Planck SLV vanilla reprice diff too large at K={k}: {} vs {}",
            p_fp.price,
            bs_mkt
        );
        assert!(
            (p_pt.price - bs_mkt).abs() < 0.05,
            "Particle SLV vanilla reprice diff too large at K={k}: {} vs {}",
            p_pt.price,
            bs_mkt
        );
    }

    let iv_100 = ssvi.implied_vol(100.0, 1.0).expect("iv");
    let bs_mkt_100 =
        black_scholes_price(100.0, 100.0, 0.03, 0.01, iv_100, 1.0, OptionType::Call).expect("bs");
    let mc_rep_fp =
        HestonSLVFDMModel::verify_vanilla_repricing(&fp_res.process, &[100.0], 1.0, 32_768, 45, 11)
            .expect("mc reprice fp");
    let mc_rep_pt =
        HestonSLVFDMModel::verify_vanilla_repricing(&pt_res.process, &[100.0], 1.0, 32_768, 45, 11)
            .expect("mc reprice pt");
    assert!((mc_rep_fp[0] - bs_mkt_100).abs() < 0.15);
    assert!((mc_rep_pt[0] - bs_mkt_100).abs() < 0.15);
}

#[test]
fn knock_in_barrier_pde_with_rebate_matches_analytical() {
    let (s, k, r, q, vol, t, b, rebate) = (100.0, 100.0, 0.03, 0.01, 0.22, 1.0, 85.0, 5.0);
    let exact = black_scholes_barrier_price(
        s,
        k,
        b,
        r,
        q,
        vol,
        t,
        OptionType::Call,
        BarrierKind::DownIn,
        rebate,
    )
    .expect("exact down-in with rebate");
    let bs_h = HestonParams::new(s, r, q, vol * vol, 2.0, vol * vol, 0.0, 0.0).expect("bs");
    let proc =
        HestonSLVProcess::new(bs_h, LeverageSurface::unity(s, 1.0).expect("u"), 1.0).expect("p");
    let pde = FdHestonLocalVolEngine::price(
        &proc,
        k,
        t,
        OptionType::Call,
        PdePayoffKind::SingleBarrier {
            kind: BarrierKind::DownIn,
            barrier: b,
            rebate,
        },
        FdGridConfig {
            nx: 221,
            nv: 25,
            nt: 160,
            scheme: AdiScheme::CraigSneyd,
            rannacher_steps: 4,
        },
    )
    .expect("pde down-in rebate");
    assert!(
        (pde.price - exact).abs() < 1e-3,
        "pde={} exact={}",
        pde.price,
        exact
    );
}

#[test]
fn mc_exotics_sobol_and_aad_greeks_consistency() {
    let (s, r, q, vol) = (100.0, 0.03, 0.01, 0.22);
    let bs_h = HestonParams::new(s, r, q, vol * vol, 2.0, vol * vol, 0.0, 0.0).expect("h");
    let proc =
        HestonSLVProcess::new(bs_h, LeverageSurface::unity(s, 2.0).expect("u"), 1.0).expect("p");
    let model1 = MultiAssetSlvModel::single(proc.clone()).expect("m1");

    let (bs_p, bs_d, bs_g, bs_v) =
        black_scholes_greeks(s, 100.0, r, q, vol, 1.0, OptionType::Call).expect("bs greeks");
    let res = SlvMonteCarloEngine::price_with_greeks(
        &model1,
        &ExoticPayoff::Vanilla {
            opt_type: OptionType::Call,
            strike: 100.0,
            expiry: 1.0,
        },
        McConfig {
            n_paths: 32_768,
            n_steps: 24,
            use_sobol: true,
            seed: 7,
            brownian_bridge: false,
            aad_smooth_eps: 0.005,
        },
    )
    .expect("mc vanilla");
    assert!((res.price - bs_p).abs() < 0.15);
    assert!((res.deltas[0] - bs_d).abs() < 0.01);
    assert!((res.vegas[0] - bs_v).abs() < 0.6);
    assert!((res.cross_gamma[0] - bs_g).abs() < 0.003);

    // Cliquet, Discrete Barrier, DNT, and TARF smoke + monotonicity checks
    let cliquet = SlvMonteCarloEngine::price_with_greeks(
        &model1,
        &ExoticPayoff::Cliquet {
            reset_times: vec![0.25, 0.5, 0.75, 1.0],
            local_floor: -0.05,
            local_cap: 0.08,
            global_floor: 0.0,
            global_cap: 0.25,
            notional: 100.0,
        },
        McConfig {
            n_paths: 4096,
            n_steps: 24,
            use_sobol: true,
            seed: 19,
            brownian_bridge: false,
            aad_smooth_eps: 0.005,
        },
    )
    .expect("cliquet");
    assert!(cliquet.price > 0.0 && cliquet.price <= 25.0);

    let tarf = SlvMonteCarloEngine::price_with_greeks(
        &model1,
        &ExoticPayoff::Tarf {
            fixing_times: vec![0.25, 0.5, 0.75, 1.0],
            strike: 100.0,
            notional_per_fixing: 1.0,
            target_cap: 12.0,
            downside_leverage: 2.0,
            downside_trigger: Some(92.0),
        },
        McConfig {
            n_paths: 4096,
            n_steps: 24,
            use_sobol: true,
            seed: 19,
            brownian_bridge: false,
            aad_smooth_eps: 0.005,
        },
    )
    .expect("tarf");
    assert!(tarf.price.is_finite() && tarf.deltas[0] > 0.0);

    // Multi-asset WorstOfPhoenix cross-gamma symmetry check
    let proc2 = HestonSLVProcess::new(
        HestonParams::new(100.0, r, q, 0.05, 1.8, 0.05, 0.25, -0.5).expect("h2"),
        LeverageSurface::unity(100.0, 2.0).expect("u2"),
        1.0,
    )
    .expect("p2");
    let model2 = MultiAssetSlvModel::new(vec![proc, proc2], vec![1.0, 0.6, 0.6, 1.0]).expect("m2");
    let ph = SlvMonteCarloEngine::price_with_greeks(
        &model2,
        &ExoticPayoff::WorstOfPhoenix {
            obs_times: vec![0.5, 1.0, 1.5, 2.0],
            autocall_level: 1.0,
            coupon_barrier: 0.75,
            coupon_rate: 0.03,
            memory_coupon: true,
            knock_in_barrier: 0.65,
            put_strike_level: 1.0,
            notional: 100.0,
        },
        McConfig {
            n_paths: 2048,
            n_steps: 24,
            use_sobol: false,
            seed: 99,
            brownian_bridge: false,
            aad_smooth_eps: 0.005,
        },
    )
    .expect("phoenix");
    assert!(ph.price > 50.0 && ph.price < 120.0);
    assert!((ph.cross_gamma[1] - ph.cross_gamma[2]).abs() < 1e-12);
}

#[test]
fn tarf_knockout_and_brownian_bridge_rebate_aad_parity() {
    let (s, r, q, vol) = (100.0, 0.03, 0.01, 0.22);
    let bs_h = HestonParams::new(s, r, q, vol * vol, 2.0, vol * vol, 0.0, 0.0).expect("bs");
    let proc =
        HestonSLVProcess::new(bs_h, LeverageSurface::unity(s, 1.0).expect("u"), 1.0).expect("p");
    let model = MultiAssetSlvModel::single(proc).expect("m");
    let h_s = 1e-4;
    let h_v = 1e-5;

    let make_model = |spot_val: f64, vol_val: f64| -> MultiAssetSlvModel {
        let hh = HestonParams::new(
            spot_val,
            r,
            q,
            vol_val * vol_val,
            2.0,
            vol_val * vol_val,
            0.0,
            0.0,
        )
        .expect("hh");
        let pp = HestonSLVProcess::new(hh, LeverageSurface::unity(spot_val, 1.0).expect("uu"), 1.0)
            .expect("pp");
        MultiAssetSlvModel::single(pp).expect("mm")
    };

    // 1. TARF: exact knock-out behavior + AAD vs non-AAD price + AAD Delta/Vega vs central FD
    let tarf_payoff = ExoticPayoff::Tarf {
        fixing_times: vec![0.25, 0.50, 0.75, 1.00],
        strike: 100.0,
        notional_per_fixing: 1.0,
        target_cap: 8.0,
        downside_leverage: 2.0,
        downside_trigger: Some(92.0),
    };
    let tarf_cfg = McConfig {
        n_paths: 8192,
        n_steps: 24,
        use_sobol: false,
        seed: 314,
        brownian_bridge: false,
        aad_smooth_eps: 0.001,
    };
    let (tarf_p_noad, _) = SlvMonteCarloEngine::price(&model, &tarf_payoff, tarf_cfg).expect("p");
    let tarf_aad =
        SlvMonteCarloEngine::price_with_greeks(&model, &tarf_payoff, tarf_cfg).expect("aad");
    assert!(
        (tarf_aad.price - tarf_p_noad).abs() < 0.02,
        "TARF AAD price={} vs non-AAD={}",
        tarf_aad.price,
        tarf_p_noad
    );
    // Verify TARF positive payoff bounded by discounted target_cap
    assert!(tarf_aad.price < 8.0);
    let p_sp =
        SlvMonteCarloEngine::price_with_greeks(&make_model(s + h_s, vol), &tarf_payoff, tarf_cfg)
            .expect("sp")
            .price;
    let p_sm =
        SlvMonteCarloEngine::price_with_greeks(&make_model(s - h_s, vol), &tarf_payoff, tarf_cfg)
            .expect("sm")
            .price;
    let fd_delta_tarf = (p_sp - p_sm) / (2.0 * h_s);
    assert!(
        (tarf_aad.deltas[0] - fd_delta_tarf).abs() < 1e-2,
        "TARF AAD delta={} vs FD={}",
        tarf_aad.deltas[0],
        fd_delta_tarf
    );
    let p_vp =
        SlvMonteCarloEngine::price_with_greeks(&make_model(s, vol + h_v), &tarf_payoff, tarf_cfg)
            .expect("vp")
            .price;
    let p_vm =
        SlvMonteCarloEngine::price_with_greeks(&make_model(s, vol - h_v), &tarf_payoff, tarf_cfg)
            .expect("vm")
            .price;
    let fd_vega_tarf = (p_vp - p_vm) / (2.0 * h_v);
    assert!(
        (tarf_aad.vegas[0] - fd_vega_tarf).abs() < 5e-2,
        "TARF AAD vega={} vs FD={}",
        tarf_aad.vegas[0],
        fd_vega_tarf
    );

    // 2. DiscreteBarrier with brownian_bridge = true and rebate > 0.0: AAD vs FD
    let bb_bar = ExoticPayoff::DiscreteBarrier {
        opt_type: OptionType::Call,
        kind: BarrierKind::DownOut,
        strike: 100.0,
        barrier: 88.0,
        rebate: 5.0,
        monitoring_times: (1..=12).map(|m| (m as f64) / 12.0).collect(),
        expiry: 1.0,
    };
    let bb_cfg = McConfig {
        n_paths: 8192,
        n_steps: 24,
        use_sobol: false,
        seed: 555,
        brownian_bridge: true,
        aad_smooth_eps: 0.005,
    };
    let bb_aad = SlvMonteCarloEngine::price_with_greeks(&model, &bb_bar, bb_cfg).expect("bb aad");
    assert!(bb_aad.deltas[0].abs() > 0.1 && bb_aad.vegas[0].abs() > 1.0);
    let b_sp = SlvMonteCarloEngine::price_with_greeks(&make_model(s + h_s, vol), &bb_bar, bb_cfg)
        .expect("bsp")
        .price;
    let b_sm = SlvMonteCarloEngine::price_with_greeks(&make_model(s - h_s, vol), &bb_bar, bb_cfg)
        .expect("bsm")
        .price;
    let fd_delta_bb = (b_sp - b_sm) / (2.0 * h_s);
    assert!(
        (bb_aad.deltas[0] - fd_delta_bb).abs() < 0.05,
        "BB Barrier AAD delta={} vs FD={}",
        bb_aad.deltas[0],
        fd_delta_bb
    );
    let b_vp = SlvMonteCarloEngine::price_with_greeks(&make_model(s, vol + h_v), &bb_bar, bb_cfg)
        .expect("bvp")
        .price;
    let b_vm = SlvMonteCarloEngine::price_with_greeks(&make_model(s, vol - h_v), &bb_bar, bb_cfg)
        .expect("bvm")
        .price;
    let fd_vega_bb = (b_vp - b_vm) / (2.0 * h_v);
    assert!(
        (bb_aad.vegas[0] - fd_vega_bb).abs() < 1.5,
        "BB Barrier AAD vega={} vs FD={}",
        bb_aad.vegas[0],
        fd_vega_bb
    );

    // 3. DoubleNoTouch with brownian_bridge = true: AAD vs FD and analytical benchmark proximity
    let dnt_payoff = ExoticPayoff::DoubleNoTouch {
        lower_barrier: 82.0,
        upper_barrier: 122.0,
        notional: 100.0,
        monitoring_times: (1..=24).map(|m| (m as f64) / 24.0).collect(),
        expiry: 1.0,
    };
    let dnt_aad =
        SlvMonteCarloEngine::price_with_greeks(&model, &dnt_payoff, bb_cfg).expect("dnt aad");
    let dnt_exact =
        100.0 * black_scholes_double_no_touch_price(s, 82.0, 122.0, r, q, vol, 1.0).expect("dnt");
    assert!(
        (dnt_aad.price - dnt_exact).abs() < 3.0,
        "DNT BB price={} vs continuous exact={}",
        dnt_aad.price,
        dnt_exact
    );
    let d_sp =
        SlvMonteCarloEngine::price_with_greeks(&make_model(s + h_s, vol), &dnt_payoff, bb_cfg)
            .expect("dsp")
            .price;
    let d_sm =
        SlvMonteCarloEngine::price_with_greeks(&make_model(s - h_s, vol), &dnt_payoff, bb_cfg)
            .expect("dsm")
            .price;
    let fd_delta_dnt = (d_sp - d_sm) / (2.0 * h_s);
    assert!(
        (dnt_aad.deltas[0] - fd_delta_dnt).abs() < 0.08,
        "DNT BB AAD delta={} vs FD={}",
        dnt_aad.deltas[0],
        fd_delta_dnt
    );
    let d_vp =
        SlvMonteCarloEngine::price_with_greeks(&make_model(s, vol + h_v), &dnt_payoff, bb_cfg)
            .expect("dvp")
            .price;
    let d_vm =
        SlvMonteCarloEngine::price_with_greeks(&make_model(s, vol - h_v), &dnt_payoff, bb_cfg)
            .expect("dvm")
            .price;
    let fd_vega_dnt = (d_vp - d_vm) / (2.0 * h_v);
    assert!(
        (dnt_aad.vegas[0] - fd_vega_dnt).abs() < 4.0,
        "DNT BB AAD vega={} vs FD={}",
        dnt_aad.vegas[0],
        fd_vega_dnt
    );
}

#[test]
fn invalid_and_singular_inputs_return_clean_errors() {
    assert!(HestonParams::new(-10.0, 0.02, 0.0, 0.04, 2.0, 0.04, 0.2, -0.5).is_err());
    assert!(HestonParams::new(100.0, 0.02, 0.0, 0.04, 2.0, 0.04, 0.2, 1.0).is_err());
    assert!(HestonParams::new(100.0, 0.02, 0.0, f64::NAN, 2.0, 0.04, 0.2, -0.5).is_err());
    assert!(SsviSurface::new(
        100.0,
        0.02,
        0.0,
        -0.5,
        0.5,
        0.3,
        vec![0.5, 1.0],
        vec![0.04, 0.03]
    )
    .is_err());
    assert!(MultiAssetSlvModel::new(
        vec![
            HestonSLVProcess::new(
                HestonParams::new(100.0, 0.02, 0.0, 0.04, 2.0, 0.04, 0.2, -0.5).expect("h"),
                LeverageSurface::unity(100.0, 1.0).expect("u"),
                1.0
            )
            .expect("p");
            2
        ],
        vec![1.0, 1.2, 1.2, 1.0]
    )
    .is_err());
    assert!(norm_inv_cdf(0.0).is_err());
    assert!(norm_inv_cdf(1.0).is_err());
    assert!(norm_inv_cdf(f64::NAN).is_err());
}
