//! Training examples: JSON Lines with `input`, `label`, and optional `group` and `weight`.

use crate::error::{Error, Result};
use serde::Serialize;
use serde_json::Value;
use std::io::BufRead;
use std::path::Path;

/// One labeled input.
#[derive(Debug, Clone, Serialize)]
pub struct Example {
    pub input: Value,
    pub label: String,
    /// examples of a group stay on the same side of the train/validation split
    pub group: Option<String>,
    pub weight: f32,
}

impl Example {
    pub fn new(input: Value, label: impl Into<String>) -> Example {
        Example {
            input,
            label: label.into(),
            group: None,
            weight: 1.0,
        }
    }

    pub fn with_group(mut self, group: impl Into<String>) -> Example {
        self.group = Some(group.into());
        self
    }

    /// Reads one JSON object `{"input": ..., "label": ..., "group"?: ..., "weight"?: ...}`.
    /// Labels and groups may be strings or numbers.
    pub fn from_value(mut v: Value) -> std::result::Result<Example, String> {
        let input = v.get_mut("input").map(Value::take).ok_or("missing \"input\"")?;
        let as_text = |x: &Value| match x {
            Value::String(s) => Some(s.clone()),
            Value::Number(n) => Some(n.to_string()),
            Value::Bool(b) => Some(b.to_string()),
            _ => None,
        };
        let label = v
            .get("label")
            .and_then(as_text)
            .ok_or("missing or invalid \"label\" (string or number)")?;
        let group = v.get("group").and_then(as_text);
        let weight = match v.get("weight") {
            None | Some(Value::Null) => 1.0,
            Some(w) => w
                .as_f64()
                .filter(|w| *w >= 0.0)
                .ok_or("\"weight\" must be a non-negative number")? as f32,
        };
        Ok(Example {
            input,
            label,
            group,
            weight,
        })
    }
}

/// A set of examples.
#[derive(Debug, Clone, Default)]
pub struct Dataset {
    pub examples: Vec<Example>,
}

impl Dataset {
    pub fn new(examples: Vec<Example>) -> Dataset {
        Dataset { examples }
    }

    /// Reads a JSON Lines file; blank lines are skipped.
    pub fn from_jsonl(path: impl AsRef<Path>) -> Result<Dataset> {
        let path = path.as_ref();
        let io = |source| Error::Io {
            path: path.to_path_buf(),
            source,
        };
        let f = std::fs::File::open(path).map_err(io)?;
        let mut examples = Vec::new();
        for (i, line) in std::io::BufReader::new(f).lines().enumerate() {
            let line = line.map_err(io)?;
            if line.trim().is_empty() {
                continue;
            }
            let data = |msg: String| Error::Data {
                path: path.to_path_buf(),
                line: i + 1,
                msg,
            };
            let v: Value = serde_json::from_str(&line).map_err(|e| data(e.to_string()))?;
            examples.push(Example::from_value(v).map_err(|m| data(m.to_string()))?);
        }
        Ok(Dataset { examples })
    }

    pub fn len(&self) -> usize {
        self.examples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.examples.is_empty()
    }

    /// Distinct labels, sorted.
    pub fn labels(&self) -> Vec<String> {
        let mut l: Vec<String> = self.examples.iter().map(|e| e.label.clone()).collect();
        l.sort();
        l.dedup();
        l
    }
}
