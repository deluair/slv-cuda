# Codebase ledger

## 2026-12-30 | Verified architecture

The workspace contains a standard-library-only Rust core and a CLI with CSV and JSON readers. The release profile already used optimization level 3, fat LTO and one codegen unit at baseline `9faa23f`. All calculations run on CPU. Local verification lives in [scripts/verify.sh](../scripts/verify.sh).

[Input provenance](../data/MANIFEST.md) covers paired SPX quotes and 49 industry portfolios. Prices are index points, interest and dividend rates are continuously compounded, volatility and simple returns are decimal fractions, maturities are years. The staged SPX rate, dividend and IV fields have unconfirmed derivations and are excluded from the fit.

## 2026-12-30 | Resolved

- SSVI previously formed normal equations using finite differences, fitted two confounded parameters on a single expiry and allocated secants per interpolation. The fit now uses an analytic Jacobian, augmented pivoted QR, a fixed single-expiry exponent and local harmonic slopes. Global wing bounds supplement the diagnostic grid. Invalid Dupire density and time slopes return errors.
- The forward mixed stencil formerly lost boundary mass. Its transpose deposits zero net source mass. Forward diagnostics now report cumulative negative mass, peak normalization and final pre-normalization mass. Particle steps reuse QE coefficients and histograms. Worker failures propagate.
- MCS formerly collapsed into CS at theta 0.5. MCS uses one third. The backward solver reuses sweep buffers and variance coefficients. Expired barriers use the trigger, and analytical and PDE cash rebates settle at expiry.
- Discrete Monte Carlo no longer injects expiry into the contract schedule. Bridge monitoring covers all integration steps. Cholesky spot drivers are rotated into the QE basis. Memory coupon balances participate in reverse differentiation. Price-only runs skip tape recording. Pair statistics use centered moments. Sobol polynomial lookup is cached.
- The previous synthetic cross-engine timing included process startup, compared different thread counts and pooled model discretization with implementation error. [The receipt](../benchmarks/results.json) now records full empirical output comparisons and separate model checks. The historical replay uses contiguous asset histories, disjoint basket partitions and scoped threads. Runner metadata stays ignored.
- Manual checks used the actual chain as CSV and JSON. Null and NaN entries were counted. Duplicate, deficient, crossed and malformed inputs failed. Independent NumPy calculations checked start-year cluster corrections, HC estimates and the Bartlett window. Independent circular resampling reproduced the bootstrap standard error to within 2e-17.

## 2026-12-30 | Open limitations

- High. The supplied chain identifies one smile. Term structure and Heston dynamics are assumptions. Both leverage fits reach the upper bound, and the forward density requires clipping. Check grid convergence and independent maturities before trading use.
- Medium. The bridge double-survival approximation, smoothed indicators and frozen-variance diffusion sensitivity differ from full model recalibration risk. Deterministic Sobol path dispersion does not estimate randomized QMC error.
- Medium. The measured kernels cover fixed-expiry Dupire and historical Phoenix cash. Full ADI and stochastic AAD are checked locally against analytical limits and invariants. No direct commercial, QuantLib or GPU runtime comparison is available. R was absent on the measurement host.

## 2026-12-30 | Verification

`./scripts/verify.sh` exited 0 on the measurement host. All ten release integration checks passed, along with formatting, Clippy, Ruff, manifest checksums, saved-table consistency and live nine-sample Rust/Clang/NumPy parity. The largest absolute row error was 1.67e-16 or less. The saved Phoenix median trails Clang by about 1.2%. A blocked implementation was slower and was discarded. No hosted workflows or tracked runner files were found.
