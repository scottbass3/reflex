//! Parameters of the network: created from a seeded generator for training, or taken
//! from a loaded file. candle's own initializers draw from an unseeded generator on the
//! CPU, which would make training impossible to reproduce.

use candle_core::{DType, Device, Result, Shape, Tensor, Var};
use candle_nn::{Embedding, Linear, VarMap};
use rand::rngs::StdRng;
use rand::Rng;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Copy)]
pub(crate) enum Init {
    Const(f32),
    Normal(f32),
    Uniform(f32),
}

enum Source {
    Fresh { vm: VarMap, rng: Box<Mutex<StdRng>> },
    Loaded(HashMap<String, Tensor>),
}

/// Hands out named parameters, under a prefix (`block0.qkv.weight`).
#[derive(Clone)]
pub(crate) struct Params {
    src: Arc<Source>,
    dev: Device,
    prefix: String,
}

/// Standard normal sample (Box-Muller), so that no extra dependency is needed.
pub(crate) fn normal(rng: &mut StdRng) -> f32 {
    let u1: f32 = rng.gen_range(f32::EPSILON..1.0);
    let u2: f32 = rng.gen();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
}

impl Params {
    pub fn fresh(rng: StdRng, dev: &Device) -> Params {
        let src = Source::Fresh {
            vm: VarMap::new(),
            rng: Box::new(Mutex::new(rng)),
        };
        Params {
            src: Arc::new(src),
            dev: dev.clone(),
            prefix: String::new(),
        }
    }

    pub fn loaded(tensors: HashMap<String, Tensor>, dev: &Device) -> Params {
        Params {
            src: Arc::new(Source::Loaded(tensors)),
            dev: dev.clone(),
            prefix: String::new(),
        }
    }

    pub fn pp(&self, name: &str) -> Params {
        let prefix = if self.prefix.is_empty() {
            name.to_string()
        } else {
            format!("{}.{name}", self.prefix)
        };
        Params {
            src: self.src.clone(),
            dev: self.dev.clone(),
            prefix,
        }
    }

    /// The trainable variables, sorted by name (training only).
    pub fn vars(&self) -> Vec<(String, Var)> {
        match &*self.src {
            Source::Fresh { vm, .. } => {
                let mut v: Vec<(String, Var)> = vm
                    .data()
                    .lock()
                    .expect("var map")
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                v.sort_by(|a, b| a.0.cmp(&b.0));
                v
            }
            Source::Loaded(_) => Vec::new(),
        }
    }

    pub fn get(&self, shape: impl Into<Shape>, name: &str, init: Init) -> Result<Tensor> {
        let shape = shape.into();
        let full = if self.prefix.is_empty() {
            name.to_string()
        } else {
            format!("{}.{name}", self.prefix)
        };
        match &*self.src {
            Source::Loaded(m) => {
                let t = m
                    .get(&full)
                    .ok_or_else(|| candle_core::Error::Msg(format!("missing tensor {full}")))?;
                if t.shape() != &shape {
                    candle_core::bail!("tensor {full}: shape {:?}, expected {:?}", t.shape(), shape);
                }
                t.to_dtype(DType::F32)
            }
            Source::Fresh { vm, rng } => {
                let n = shape.elem_count();
                let mut rng = rng.lock().expect("rng");
                let v: Vec<f32> = match init {
                    Init::Const(c) => vec![c; n],
                    Init::Normal(s) => (0..n).map(|_| normal(&mut rng) * s).collect(),
                    Init::Uniform(b) => (0..n).map(|_| rng.gen_range(-b..=b)).collect(),
                };
                let var = Var::from_tensor(&Tensor::from_vec(v, shape, &self.dev)?)?;
                vm.data().lock().expect("var map").insert(full, var.clone());
                Ok(var.as_tensor().clone())
            }
        }
    }

    /// Linear layer, initialized as candle's `linear` (Kaiming normal weights, uniform bias).
    pub fn linear(&self, name: &str, din: usize, dout: usize) -> Result<Linear> {
        let p = self.pp(name);
        let w = p.get((dout, din), "weight", Init::Normal((2.0 / din as f32).sqrt()))?;
        let b = p.get(dout, "bias", Init::Uniform(1.0 / (din as f32).sqrt()))?;
        Ok(Linear::new(w, Some(b)))
    }

    pub fn embedding(&self, name: &str, rows: usize, d: usize) -> Result<Embedding> {
        let w = self.pp(name).get((rows, d), "weight", Init::Normal(1.0))?;
        Ok(Embedding::new(w, d))
    }
}
