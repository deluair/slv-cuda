# slv-cuda

Portable, multi-threaded Pure Rust (`std`-only, `#![forbid(unsafe_code)]`) Quantitative Finance engine for Stochastic Local Volatility (SLV), replacing QuantLib / Bloomberg `OVME` / Numerix GPU workflows (`LocalVolSurface`, `HestonSLVProcess`, `HestonSLVFDMModel`, `FdHestonLocalVolEngine`, `BarrierOption` & Multi-Asset Exotics) with contiguous `Vec<f64>` SoA kernels, Sobol QMC, Reverse-Mode AAD, and `std::thread::scope` parallelism.

## Capabilities

1. **Arbitrage-Free SSVI Implied Vol & Dupire Local Vol (`crates/slv-core/src/ssvi.rs`):**
   - Multi-expiry **Gatheral-Jacquier (2014) SSVI** calibration via damped Levenberg-Marquardt enforcing analytical butterfly ($\theta\varphi(\theta)(1+|\rho|)<4$, $\theta\varphi(\theta)^2(1+|\rho|)\le 4$) and calendar ($\partial_T w \ge 0$) no-arbitrage bounds.
   - Exact **Dupire (1994)** `LocalVolSurface` extraction directly from analytical SSVI derivatives or discrete implied-volatility matrices via natural cubic splines.
2. **Heston Stochastic Volatility & SLV Leverage Calibration (`heston.rs`, `slv_calib.rs`):**
   - Albrecher "Little Heston Trap" characteristic function with **Fang-Oosterlee (2008) COS** and **Carr-Madan (1999) radix-2 FFT** European option pricing.
   - **`HestonSLVFDMModel`** calibrating leverage $L(S, t) = \sigma_{\text{Dup}}(S, t) / \sqrt{E[v_t \mid S_t = S]}$ using BOTH:
     - **2D Fokker-Planck Forward PDE** density evolution (mass-conserving finite-volume splitting).
     - **Guyon-Henry-Labordère (2012) Particle Method** (multi-threaded Andersen QE evolution with Cloud-in-Cell Nadaraya-Watson quartic kernel regression).
3. **2D ADI Finite-Difference PDE Solvers (`adi_pde.rs`):**
   - **`FdHestonLocalVolEngine`** with non-uniform `sinh`-clustered $(x, v)$ grids and Rannacher start-up supporting **Craig-Sneyd**, **Modified Craig-Sneyd**, and **Hundsdorfer-Verwer** 2D ADI schemes.
   - Prices European, American (early-exercise projection), Single-Barrier (Down/Up, In/Out with exact In-Out parity), and Double-Barrier Knock-Out options, plus grid-interpolated Delta, Gamma, and $dV/dv_0$.
4. **Correlated Multi-Asset Monte Carlo & Reverse-Mode AAD Greeks (`mc_exotics.rs`):**
   - **`SlvMonteCarloEngine`** using `std::thread::scope`, Joe-Kuo Sobol QMC (up to 320 dims via verified `GF(2)` primitive polynomials) + antithetic variates + Andersen (2008) martingale-corrected QE discretization.
   - Prices **Discrete-Monitored Barriers** (with optional Brownian-bridge continuity correction), **Double No-Touch (DNT)**, **Cliquets**, **Worst-of Autocallable / Phoenix Notes** (snowball memory coupons + knock-in put), and **Target Accrual Redemption Forwards (TARFs)** with EKI triggers.
   - Computes **Reverse-Mode AAD** spot **Deltas**, **Vegas**, and CRN pathwise-adjoint **Cross-Gamma** matrices.

## Workspace Layout

- `crates/slv-core` — Zero-dependency `std`-only core library (`#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, zero `.unwrap()`/`.expect()`/`panic!`).
- `crates/slv-cli` — CLI binary `slv` (`--mode parity|bench|ssvi-dupire|slv-calibrate|fdm-price|mc-exotics`).
- `benchmarks/` — Deterministic workload generator (`generate_data.py`), strict IEEE-754 C reference (`c_ref.c`), vectorized NumPy reference (`python_ref.py`), and benchmark/parity suite (`run_benchmarks.py`).
- `scripts/verify.sh` — Local 6-gate verification runner (`cargo fmt`, `clippy -D warnings`, `cargo test --release`, `ruff`, live `--check` benchmarks, zero-leakage & zero-hosted-CI guards).

## Quick Start

```bash
# Build & run full local verification suite
./scripts/verify.sh

# Run numerical parity checks (BS, Heston COS vs FFT, Barriers, SSVI, SLV, AAD)
cargo run --release -p slv-cli -- --mode parity

# Price exotic payoffs (Discrete Barrier, DNT, Cliquet, TARF) with Sobol QMC + AAD Greeks
cargo run --release -p slv-cli -- --mode mc-exotics --paths 16384 --steps 48
```

## Measured Benchmark & Parity (`Apple M5`)

Workload (`benchmarks/workload.json`): **2D ADI Craig-Sneyd PDE** (`121 x 51 x 80` grid, Rannacher start-up) + **3-Asset Correlated Heston-SLV Worst-of Phoenix Autocallable** Monte Carlo (`32,768` antithetic paths x `48` steps) with Reverse-Mode AAD **Deltas**, **Vega**, and **Cross-Gamma** (`1 + 2M = 7` passes).

- **Rust (`slv`):** Multi-threaded via `std::thread::scope` (**10 threads** on Apple M5).
- **C Reference (`benchmarks/c_ref.c`):** Single-threaded strict IEEE-754 (`clang -O3 -mcpu=native -Wall -Wextra -Werror -lm`, no `-ffast-math`).
- **Python Reference (`benchmarks/python_ref.py`):** Vectorized NumPy (single-process).

| Engine | Median Time (ms) | Peak RSS (MiB) | Speedup vs Baseline | Notes |
|---|---|---|---|---|
| **Rust (`slv`, 10 threads)** | **778.8761** | **3.344** | **1.000x** | `std::thread::scope` CPU parallel |
| **C (`clang -O3`, 1 thread)** | 6709.7425 | 2.281 | **8.615x** faster | Single-threaded strict IEEE-754 |
| **Python (NumPy)** | 5167.9666 | 106.141 | **6.635x** faster | Vectorized NumPy AD |

### Numerical Parity Summary (`benchmarks/results.json`)

- **3-Way Engine Parity (Rust vs C `-O3` vs NumPy) + Heston COS vs Carr-Madan FFT:**
  - `max_abs_diff`: **`2.15e-07`**
  - `max_rel_diff`: **`2.15e-08`**
  - `cos_fft_max_diff`: **`2.150165219206e-07`**
- **2D ADI PDE & Analytical Benchmarks:**
  - `cos_pde_cs_max_diff` (Craig-Sneyd vs Heston COS): `0.001226303622698`
  - `cos_pde_hv_max_diff` (Hundsdorfer-Verwer vs Heston COS): `0.001263939425726`
  - `bs_pde_diff` (2D ADI vs Black-Scholes): `0.002805521355867`
  - `barrier_pde_diff` (Down-and-Out vs Rubinstein-Reiner): `0.0001868817224437`
  - `double_barrier_pde_diff` (DKO vs Ikeda-Kunitomo): `0.0005543808851023`
- **SSVI & SLV Calibration:**
  - `ssvi_arbitrage_free`: `true`
  - `slv_fp_final_mass` (Fokker-Planck mass conservation): `0.9999999971734`
  - `slv_dupire_reprice_max_diff`: `0.03013364307514`
