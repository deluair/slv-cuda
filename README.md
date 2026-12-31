# slv-cuda

Rust CPU library and CLI for SSVI calibration, Dupire local volatility, Heston stochastic local volatility and path-dependent options. The empirical example fits a single SPX smile, calibrates two leverage surfaces and compares their ATM call prices. A second example replays historical industry returns through a three-asset Phoenix note.

## Run locally

Build with stable Rust and Cargo. Verification also uses Clang, uv, Python 3.11 or later, NumPy and SciPy. The runner includes R when `Rscript` is on PATH.

```bash
cargo build --release --locked
chain=data/spx_2013_06_24_chain.csv
target/release/slv --mode market --input "$chain"
target/release/slv --mode slv-calibrate --input "$chain"
target/release/slv --mode replay --input "$chain" --history data/industry.csv
target/release/slv --mode mc-exotics --paths 16384 --steps 48
./scripts/verify.sh
```

`market` reads a headered CSV or a JSON array of objects with `S0,T,strike,bid_c,ask_c,bid_p,ask_p`. Supply one spot and expiry, with time in years and prices in index points. Missing fields in a row represented by blanks, NA, NaN or JSON null count toward `missing`. A missing column, crossed market, duplicate retained strike or rank-deficient carry fit fails the run. A zero bid on either side excludes the pair. The history file requires ascending YYYYMMDD dates and complete decimal simple returns. A missing return breaks a path and stops the replay.

## Empirical findings

The [June 24, 2013 SPX chain](data/spx_2013_06_24_chain.csv) has 53 days to expiry. The supplied year fraction is 0.145205. The CLI infers both discount factors from call minus put midpoints using column-pivoted QR. It inverts the out-of-the-money side at each strike and fits SSVI with equal IV weights. The [manifest](data/MANIFEST.md) records the original RND and French archives, transformations and checksums.

The ATM strike is the fitted forward. The forward-density and particle calibrations use the same assumed Heston dynamics. Both produce a higher ATM call price than the fitted smile. The final normalized density alone understates the numerical correction required during evolution.

| SPX chain or model output | Value |
|---|---:|
| Quotes used / total | 146 / 173 |
| Zero-bid exclusions | 27 |
| Parity forward (index points) | 1568.144282 |
| ATM implied volatility | 17.706105% |
| ATM Dupire volatility | 17.477982% |
| IV RMSE (percentage points) | 0.446960 |
| Maximum absolute IV error (percentage points) | 1.531889 |
| ATM forward call from SSVI (index points) | 42.157057 |
| Forward calibration, CS / MCS / HV (index points) | 42.400539 / 42.400450 / 42.400171 |
| Particle calibration, HV (index points) | 42.491677 |
| Peak absolute mass correction per substep | 2.034785% |
| Cumulative negative mass clipped | 0.04891603 |

| Historical Phoenix cash per unit | Value |
|---|---:|
| Start dates / start years | 6,497 / 26 |
| Mean including principal | 1.01110311 |
| Bartlett HAC standard error | 0.00915197 |
| Circular block bootstrap standard error | 0.00905453 |

## Same-host results

Apple M5 Max, arm64. 7 threads each for Rust and Clang, one for vectorized NumPy. 64 warm-ups and nine timed runs. Speedup divides each median by the Rust median. Errors are relative to Rust in absolute units.

| Kernel | Rows | Engine | Median ms | Speedup | Mean checksum | Mean error | Max row error |
|---|---:|---|---:|---:|---:|---:|---:|
| Dupire | 330,652 | rust | 0.102125 | 1.000x | 0.176167632199878 | 0.000e+00 | 0.000e+00 |
| Dupire | 330,652 | clang | 0.128000 | 1.253x | 0.176167632199878 | 0.000e+00 | 1.665e-16 |
| Dupire | 330,652 | numpy | 1.808084 | 17.705x | 0.176167632199878 | 0.000e+00 | 1.665e-16 |
| Phoenix | 318,353 | rust | 0.372500 | 1.000x | 1.011103112803411 | 0.000e+00 | 0.000e+00 |
| Phoenix | 318,353 | clang | 0.367958 | 0.988x | 1.011103112803411 | 0.000e+00 | 0.000e+00 |
| Phoenix | 318,353 | numpy | 7.353083 | 19.740x | 1.011103112803411 | 0.000e+00 | 0.000e+00 |

[Raw measurements](benchmarks/results.json) include all samples, host, compiler flags, versions, model checks and input hashes. The recorded host had no `Rscript`. Rust was faster on Dupire. Clang's Phoenix median was slightly lower, with overlapping individual timings. These are kernel measurements. They do not measure complete calibration, Monte Carlo pricing, CUDA or a commercial system.

- **Dupire** applies each of the [49 industry portfolios' daily returns](data/industry.csv) from January 2000 through October 2026 as a spot shock to the same fitted smile. For a strike initially at the forward, the shocked log-moneyness is `-log1p(return)`. The derivative holds log-moneyness fixed. This stress calculation does not reconstruct historical SPX surfaces.
- **Phoenix** uses each consecutive triple of industry columns with wraparound, each possible start and 12 observations spaced 21 trading sessions apart. A worst performer at or above 75% pays a 1% coupon plus arrears. At or above 100% the note redeems at par. A reading below 65% exposes principal at maturity to the final worst performance, capped at par. Cash includes principal, without discounting or reinvestment. These overlapping historical outcomes are neither independent trades nor risk-neutral prices.
- **Uncertainty** uses the equally weighted basket mean for each start. The Bartlett HAC estimate includes 251 lags. The circular bootstrap uses 1,024 resamples of 252-session blocks with seed 42. HC0 through HC3 and CRV1 through CRV3 by start year appear in the JSON as sensitivity checks. The HC estimates ignore serial dependence and calendar-year clusters can share returns.
- **Timing** excludes file parsing, calibration, compounding, log conversion, worker creation, inference and output. Native workers receive equal partitions in Rust and C. Each sample spans the earliest start to the last finish. NumPy evaluates full arrays in one process. C uses native Clang optimization and disabled implicit FP contraction. Rust uses explicit fused operations in the reduced Dupire formula. The runner checks every result and the arithmetic mean against Rust with absolute tolerance `1e-10`. SciPy separately checks the market IV fit. Regenerate with `uv run --with numpy --with scipy benchmarks/run_benchmarks.py`. Use `--check` to preserve the receipt.

## Model scope and limitations

- [SSVI](crates/slv-core/src/ssvi.rs) uses a monotone cubic ATM variance curve, constrained Levenberg-Marquardt, an analytic Jacobian and damped QR. The library accepts multiple expiries. A single expiry cannot identify both power-law parameters, so the CLI fixes gamma at 0.5. Its local volatility depends on the assumed linear ATM variance term structure. The analytic surface and spline IV grid reject invalid Dupire variance.
- [Leverage calibration](crates/slv-core/src/slv_calib.rs) uses a split forward PDE or QE particles with binned quartic kernel regression. The example sets initial and long-run variance to fitted ATM variance per year, mean reversion to 2, vol of vol to 0.35 and correlation to -0.60. These are scenario assumptions. Both leverage grids reach their upper bound of 3.5. The PDE clips negative density and renormalizes each substep. Cumulative clipping sums corrections over time.
- [Backward pricing](crates/slv-core/src/adi_pde.rs) supports Craig-Sneyd (CS), modified Craig-Sneyd (MCS) and Hundsdorfer-Verwer (HV) with Rannacher startup, early exercise and continuous barriers. [Heston COS and FFT](crates/slv-core/src/heston.rs) and analytic barrier checks have separate discretization tolerances.
- [Monte Carlo](crates/slv-core/src/mc_exotics.rs) supports discrete barriers, double no-touch, cliquets, memory Phoenix notes and TARFs. Bridge mode treats every substep as continuously monitored. The double-barrier bridge uses a product approximation. AAD smooths triggers. Vega scales diffusion terms with the variance path and QE drift frozen. Cross-gamma uses common-random-number bumps of adjoint deltas. The pair-based error is heuristic under deterministic Sobol sampling. Dimensions above 21 use generated direction numbers through 320, then the engine falls back to pseudorandom draws.
- `parity`, `bench`, `fdm-price`, `mc-exotics` and calibration modes without an input file use built-in model examples. The [local gate](scripts/verify.sh) runs empirical comparisons separately. No GPU or installed QuantLib comparison was performed.
