use std::path::PathBuf;

/// Errors of reflex.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{path}: {source}")]
    Io { path: PathBuf, source: std::io::Error },
    #[error("{path}, line {line}: {msg}")]
    Data { path: PathBuf, line: usize, msg: String },
    #[error("invalid data: {0}")]
    Invalid(String),
    #[error("not a reflex model: {0}")]
    Format(String),
    #[error(transparent)]
    Tensor(#[from] candle_core::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
