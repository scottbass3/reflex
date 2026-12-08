//! A trained model: decide, evaluate, save, load.
//!
//! File format: one safetensors file. The weights are its tensors; the schema and the
//! model information (labels, network configuration, calibration, training report) are
//! JSON strings in its metadata header, under `reflex.schema` and `reflex.info`.

use crate::data::Dataset;
use crate::error::{Error, Result};
use crate::metrics::{self, Evaluation};
use crate::net::{Batch, Mode, Net, NetConfig};
use crate::params::Params;
use crate::schema::{Encoded, Schema, SchemaOptions};
use candle_core::{Device, Tensor};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

/// Version of the file format written by this crate.
pub const FORMAT: &str = "reflex/1";

/// How a model was trained.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct TrainReport {
    pub examples: usize,
    pub train: usize,
    pub validation: usize,
    /// optimizer steps done, and the one whose weights were kept
    pub steps: usize,
    pub best_step: usize,
    pub seconds: f64,
    pub val_accuracy: f64,
    pub val_macro_f1: f64,
    pub params: usize,
    pub seed: u64,
    pub threads: usize,
}

/// Everything about a model except its weights and schema.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ModelInfo {
    pub format: String,
    pub reflex_version: String,
    pub labels: Vec<String>,
    pub net: NetConfig,
    pub schema_options: SchemaOptions,
    /// softmax temperature fitted on the validation split
    pub temperature: f32,
    pub report: Option<TrainReport>,
}

/// A decision and the probability of each label.
#[derive(Serialize, Debug, Clone, PartialEq)]
pub struct Decision {
    pub label: String,
    pub p: BTreeMap<String, f32>,
}

impl Decision {
    /// Probability of a label (0 for an unknown one).
    pub fn p(&self, label: &str) -> f32 {
        self.p.get(label).copied().unwrap_or(0.0)
    }
}

/// A trained model. Cheap to share between threads (`Send + Sync`).
pub struct Model {
    net: Net,
    tensors: HashMap<String, Tensor>,
    schema: Schema,
    info: ModelInfo,
    dev: Device,
}

/// Logits of encoded documents, chunks of 256 spread over `threads` threads.
pub(crate) fn logits(
    net: &Net,
    schema: &Schema,
    docs: &[Encoded],
    dev: &Device,
    threads: usize,
) -> Result<Vec<Vec<f32>>> {
    let chunks: Vec<&[Encoded]> = docs.chunks(256).collect();
    let per = chunks.len().div_ceil(threads.max(1)).max(1);
    let parts: Vec<Result<Vec<Vec<f32>>>> = std::thread::scope(|s| {
        let hs: Vec<_> = chunks
            .chunks(per)
            .map(|group| {
                s.spawn(move || -> Result<Vec<Vec<f32>>> {
                    let mut out = Vec::new();
                    for chunk in group {
                        let refs: Vec<&Encoded> = chunk.iter().collect();
                        let bt = Batch::new(&refs, schema, net.cfg.pair_rel, dev)?;
                        out.extend(net.forward(&bt, &Mode::Eval)?.to_vec2::<f32>()?);
                    }
                    Ok(out)
                })
            })
            .collect();
        hs.into_iter()
            .map(|h| h.join().expect("inference thread panicked"))
            .collect()
    });
    let mut out = Vec::with_capacity(docs.len());
    for p in parts {
        out.extend(p?);
    }
    Ok(out)
}

pub(crate) fn softmax(logits: &[f32], temperature: f32) -> Vec<f32> {
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = logits.iter().map(|&x| ((x - m) / temperature).exp()).collect();
    let s: f32 = e.iter().sum();
    e.iter().map(|x| x / s).collect()
}

pub(crate) fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b })
        .0 as u32
}

fn meta(path: &Path, bytes: &[u8]) -> Result<(ModelInfo, Schema)> {
    let bad = |m: &str| Error::Format(format!("{}: {m}", path.display()));
    let (_, header) = safetensors::SafeTensors::read_metadata(bytes).map_err(|e| bad(&e.to_string()))?;
    let m = header.metadata().as_ref().ok_or_else(|| bad("no metadata"))?;
    let info: ModelInfo = serde_json::from_str(m.get("reflex.info").ok_or_else(|| bad("no reflex.info"))?)?;
    if info.format != FORMAT {
        return Err(bad(&format!("format {}, this version reads {FORMAT}", info.format)));
    }
    let schema: Schema = serde_json::from_str(m.get("reflex.schema").ok_or_else(|| bad("no reflex.schema"))?)?;
    Ok((info, schema))
}

/// Reads the information and the schema of a model file without loading its weights.
pub fn read_info(path: impl AsRef<Path>) -> Result<(ModelInfo, Schema)> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|source| Error::Io {
        path: path.to_path_buf(),
        source,
    })?;
    meta(path, &bytes)
}

impl Model {
    pub(crate) fn from_parts(info: ModelInfo, schema: Schema, tensors: HashMap<String, Tensor>) -> Result<Model> {
        let dev = Device::Cpu;
        let net = Net::new(info.net.clone(), &schema, &Params::loaded(tensors.clone(), &dev))?;
        Ok(Model {
            net,
            tensors,
            schema,
            info,
            dev,
        })
    }

    /// Loads a model file.
    pub fn load(path: impl AsRef<Path>) -> Result<Model> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let (info, schema) = meta(path, &bytes)?;
        let tensors = candle_core::safetensors::load_buffer(&bytes, &Device::Cpu)?;
        Model::from_parts(info, schema, tensors)
    }

    /// Writes the model to one file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let mut m = HashMap::new();
        m.insert("reflex.info".to_string(), serde_json::to_string(&self.info)?);
        m.insert("reflex.schema".to_string(), serde_json::to_string(&self.schema)?);
        safetensors::serialize_to_file(&self.tensors, Some(m), path).map_err(|e| Error::Io {
            path: path.to_path_buf(),
            source: std::io::Error::other(e.to_string()),
        })
    }

    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    pub fn schema(&self) -> &Schema {
        &self.schema
    }

    pub fn labels(&self) -> &[String] {
        &self.info.labels
    }

    /// Number of parameters.
    pub fn params(&self) -> usize {
        self.tensors.values().map(|t| t.elem_count()).sum()
    }

    fn decision(&self, logits: &[f32]) -> Decision {
        let p = softmax(logits, self.info.temperature);
        let best = argmax(&p) as usize;
        Decision {
            label: self.info.labels[best].clone(),
            p: self.info.labels.iter().cloned().zip(p).collect(),
        }
    }

    /// Decides for one input.
    pub fn decide(&self, input: &Value) -> Result<Decision> {
        let e = self.schema.encode(input);
        let bt = Batch::new(&[&e], &self.schema, self.net.cfg.pair_rel, &self.dev)?;
        let l = self.net.forward(&bt, &Mode::Eval)?.squeeze(0)?.to_vec1::<f32>()?;
        Ok(self.decision(&l))
    }

    /// Decides for several inputs, on `threads` threads (0 = all cores).
    pub fn decide_batch(&self, inputs: &[Value], threads: usize) -> Result<Vec<Decision>> {
        let docs: Vec<Encoded> = inputs.iter().map(|v| self.schema.encode(v)).collect();
        let l = logits(
            &self.net,
            &self.schema,
            &docs,
            &self.dev,
            crate::train::threads(threads),
        )?;
        Ok(l.iter().map(|x| self.decision(x)).collect())
    }

    /// Accuracy, macro-F1, calibration error and confusion matrix on labeled examples.
    pub fn evaluate(&self, data: &Dataset, threads: usize) -> Result<Evaluation> {
        let labels = &self.info.labels;
        let ix: HashMap<&str, u32> = labels.iter().enumerate().map(|(i, l)| (l.as_str(), i as u32)).collect();
        let known: Vec<_> = data
            .examples
            .iter()
            .filter(|e| ix.contains_key(e.label.as_str()))
            .collect();
        let docs: Vec<Encoded> = known.iter().map(|e| self.schema.encode(&e.input)).collect();
        let gold: Vec<u32> = known.iter().map(|e| ix[e.label.as_str()]).collect();
        let l = logits(
            &self.net,
            &self.schema,
            &docs,
            &self.dev,
            crate::train::threads(threads),
        )?;
        let probs: Vec<Vec<f32>> = l.iter().map(|x| softmax(x, self.info.temperature)).collect();
        let pred: Vec<u32> = probs.iter().map(|p| argmax(p)).collect();
        let mut confusion = vec![vec![0usize; labels.len()]; labels.len()];
        for (&p, &g) in pred.iter().zip(&gold) {
            confusion[g as usize][p as usize] += 1;
        }
        let top: Vec<f32> = probs.iter().map(|p| p.iter().cloned().fold(0.0, f32::max)).collect();
        let correct: Vec<bool> = pred.iter().zip(&gold).map(|(p, g)| p == g).collect();
        Ok(Evaluation {
            examples: known.len(),
            accuracy: metrics::accuracy(&pred, &gold),
            macro_f1: metrics::macro_f1(&pred, &gold, labels.len()),
            calibration_error: metrics::calibration_error(&top, &correct),
            labels: labels.clone(),
            confusion,
            unknown_labels: data.examples.len() - known.len(),
        })
    }
}

#[allow(dead_code)]
fn _assert_send_sync() {
    fn f<T: Send + Sync>() {}
    f::<Model>();
}
