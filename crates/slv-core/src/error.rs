//! Error types for `slv-core`.

use std::fmt;

/// Unified error type returned by all `slv-core` calibration, PDE, and Monte Carlo routines.
#[derive(Debug, Clone, PartialEq)]
pub enum SlvError {
    /// Invalid model, grid, option, or market input parameter.
    InvalidInput(String),
    /// Surface or SLV calibration failed to converge or violated arbitrage constraints.
    CalibrationFailed(String),
    /// Numerical breakdown such as non-positive-definite covariance or singular tridiagonal system.
    NumericalError(String),
}

impl fmt::Display for SlvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "InvalidInput: {msg}"),
            Self::CalibrationFailed(msg) => write!(f, "CalibrationFailed: {msg}"),
            Self::NumericalError(msg) => write!(f, "NumericalError: {msg}"),
        }
    }
}

impl std::error::Error for SlvError {}
