#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! `slv-core`: Portable, multi-threaded Pure Rust (`std`-only) Quantitative Finance engine
//! for Stochastic Local Volatility (SLV), SSVI/Dupire surfaces, 2D ADI PDE pricing, and
//! Correlated Multi-Asset Exotic Monte Carlo with Pathwise/AAD Greeks.
//!
//! # Modules
//! - [`ssvi`]: Gatheral-Jacquier (2014) arbitrage-free SSVI implied volatility calibration and Dupire (1994) [`LocalVolSurface`].
//! - [`heston`]: Albrecher Little-Heston-Trap characteristic function, Fang-Oosterlee COS & Carr-Madan FFT pricing, and [`HestonSLVProcess`].
//! - [`slv_calib`]: [`HestonSLVFDMModel`] calibrating leverage `L(S, t)` via 2D Fokker-Planck forward PDE and Guyon-Henry-Labordère (2012) Particle Method.
//! - [`adi_pde`]: [`FdHestonLocalVolEngine`] implementing Craig-Sneyd, Modified Craig-Sneyd, and Hundsdorfer-Verwer 2D ADI PDE solvers.
//! - [`mc_exotics`]: [`SlvMonteCarloEngine`] with Sobol QMC, antithetic variates, `std::thread::scope` parallelism, and Reverse-Mode AAD Greeks.

pub mod adi_pde;
pub mod error;
pub mod heston;
pub mod math;
pub mod mc_exotics;
pub mod slv_calib;
pub mod ssvi;

pub use adi_pde::{AdiScheme, FdGridConfig, FdHestonLocalVolEngine, PdePayoffKind, PdePriceResult};
pub use error::SlvError;
pub use heston::{HestonParams, HestonSLVProcess, LeverageSurface};
pub use math::{
    black_scholes_barrier_price, black_scholes_double_barrier_out_price,
    black_scholes_double_no_touch_price, black_scholes_greeks, black_scholes_price,
    default_num_threads, implied_volatility, norm_cdf, norm_inv_cdf, norm_pdf, BarrierKind,
    Complex64, CubicSpline1D, OptionType, SobolGenerator, Xoshiro256PlusPlus,
};
pub use mc_exotics::{
    ExoticPayoff, McConfig, McGreeksResult, MultiAssetSlvModel, SlvMonteCarloEngine,
};
pub use slv_calib::{
    FokkerPlanckConfig, HestonSLVFDMModel, ParticleCalibConfig, SlvCalibrationResult,
};
pub use ssvi::{ArbitrageReport, IvQuote, LocalVolSurface, SsviSurface};
pub mod replay;
