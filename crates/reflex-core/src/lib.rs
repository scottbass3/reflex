//! reflex learns a decision from examples of raw JSON, with no feature engineering, and
//! decides in well under a millisecond on one CPU core.
//!
//! ```no_run
//! use reflex_core::{Dataset, Model, TrainConfig, Trainer};
//!
//! let data = Dataset::from_jsonl("examples.jsonl")?;
//! let model = Trainer::new(TrainConfig::default()).fit(&data)?;
//! model.save("bot.reflex")?;
//!
//! let model = Model::load("bot.reflex")?;
//! let d = model.decide(&serde_json::json!({"player": {"x": 1.0}, "objects": []}))?;
//! println!("{} ({:.2})", d.label, d.p(&d.label));
//! # Ok::<(), reflex_core::Error>(())
//! ```
//!
//! Each object, array element and group of root scalars of an input becomes one token;
//! a transformer reads the set of tokens. See [`schema`] for the rules.

mod data;
mod error;
mod metrics;
mod model;
mod net;
mod params;
pub mod schema;
mod train;

pub use data::{Dataset, Example};
pub use error::{Error, Result};
pub use metrics::Evaluation;
pub use model::{read_info, Decision, Model, ModelInfo, TrainReport, FORMAT};
pub use net::NetConfig;
pub use schema::{Schema, SchemaOptions};
pub use train::{Progress, TrainConfig, Trainer};
