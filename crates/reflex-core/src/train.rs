//! Training: schema inference, data-parallel AdamW with early stopping on a validation
//! split, then temperature calibration.
//!
//! candle runs element-wise CPU operations on one thread, so each step splits the batch
//! into one micro-batch per thread and sums the gradients, in a fixed order: with the
//! same seed and the same number of threads, training gives the same model.

use crate::data::Dataset;
use crate::error::{Error, Result};
use crate::metrics;
use crate::model::{argmax, logits, softmax, Model, ModelInfo, TrainReport, FORMAT};
use crate::net::{Batch, Mode, Net, NetConfig};
use crate::params::Params;
use crate::schema::{Encoded, Schema, SchemaOptions};
use candle_core::backprop::GradStore;
use candle_core::{Device, Tensor, D};
use candle_nn::{AdamW, Optimizer, ParamsAdamW};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::HashMap;
use std::time::Instant;

/// Training settings. Start from [`TrainConfig::default`] or [`TrainConfig::preset`].
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct TrainConfig {
    /// width of the tokens
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    /// hidden width of the feed-forward layers
    pub ff: usize,
    /// frequencies of the periodic embedding of each number, and their spread
    pub freqs: usize,
    pub sigma: f32,
    /// residual MLP on each token before the attention
    pub token_mlp: bool,
    /// fields relative to the entities that occur once per input
    pub anchors: bool,
    /// relations between every pair of entities in the attention (slower)
    pub pair_relations: bool,
    pub dropout: f32,
    /// standard deviation of the noise added to the normalized numbers
    pub noise: f32,
    pub label_smoothing: f32,
    pub learning_rate: f64,
    pub weight_decay: f64,
    pub batch: usize,
    pub max_steps: usize,
    /// stops after this many minutes, if set
    pub max_minutes: Option<f64>,
    /// stops after this many evaluations without improvement
    pub patience: usize,
    /// share of the examples (or of the groups) kept for validation
    pub validation: f32,
    /// 0 = all cores
    pub threads: usize,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            d: 64,
            layers: 3,
            heads: 4,
            ff: 128,
            freqs: 16,
            sigma: 1.0,
            token_mlp: true,
            anchors: true,
            pair_relations: false,
            dropout: 0.0,
            noise: 0.0,
            label_smoothing: 0.0,
            learning_rate: 1e-3,
            weight_decay: 0.01,
            batch: 256,
            max_steps: 15_000,
            max_minutes: None,
            patience: 10,
            validation: 0.1,
            threads: 0,
            seed: 1,
        }
    }
}

impl TrainConfig {
    /// Names accepted by [`TrainConfig::preset`].
    pub const PRESETS: [&'static str; 3] = ["default", "fast", "small-data"];

    /// `default`; `fast`: a smaller network, fewer steps; `small-data`: regularized for a
    /// few thousand examples.
    pub fn preset(name: &str) -> Option<TrainConfig> {
        let d = TrainConfig::default();
        match name {
            "default" => Some(d),
            "fast" => Some(TrainConfig {
                d: 32,
                layers: 2,
                ff: 64,
                max_steps: 5_000,
                ..d
            }),
            "small-data" => Some(TrainConfig {
                sigma: 0.3,
                dropout: 0.1,
                noise: 0.1,
                weight_decay: 0.05,
                ..d
            }),
            _ => None,
        }
    }
}

/// Where training stands, after each evaluation.
#[derive(Debug, Clone, Serialize)]
pub struct Progress {
    pub step: usize,
    pub max_steps: usize,
    /// mean training loss since the previous evaluation
    pub loss: f64,
    pub val_accuracy: f64,
    pub best_val_accuracy: f64,
    pub seconds: f64,
}

/// Number of threads for 0 = all cores.
pub(crate) fn threads(n: usize) -> usize {
    if n > 0 {
        n
    } else {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    }
}

/// Splits indices into (train, validation), keeping groups together.
fn split(data: &Dataset, share: f32, rng: &mut StdRng) -> (Vec<usize>, Vec<usize>) {
    let n = data.len();
    let n_val = ((n as f32 * share).round() as usize).clamp(1, n - 1);
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut ix: HashMap<&str, usize> = HashMap::new();
    for (i, e) in data.examples.iter().enumerate() {
        match &e.group {
            Some(g) => {
                let k = *ix.entry(g.as_str()).or_insert_with(|| {
                    groups.push(Vec::new());
                    groups.len() - 1
                });
                groups[k].push(i);
            }
            None => groups.push(vec![i]),
        }
    }
    groups.shuffle(rng);
    let (mut train, mut val) = (Vec::new(), Vec::new());
    for g in groups {
        if val.len() < n_val {
            val.extend(g);
        } else {
            train.extend(g);
        }
    }
    if train.is_empty() {
        // one group holds nearly everything: give training the rest of the validation
        train = val.split_off(n_val.min(val.len() - 1));
    }
    train.sort();
    val.sort();
    (train, val)
}

/// Callback receiving the training progress.
type ProgressFn<'a> = Box<dyn FnMut(&Progress) + 'a>;

/// Trains a model on a dataset.
pub struct Trainer<'a> {
    cfg: TrainConfig,
    on_progress: Option<ProgressFn<'a>>,
}

impl<'a> Trainer<'a> {
    pub fn new(cfg: TrainConfig) -> Self {
        Trainer { cfg, on_progress: None }
    }

    /// Called after each evaluation on the validation split.
    pub fn on_progress(mut self, f: impl FnMut(&Progress) + 'a) -> Self {
        self.on_progress = Some(Box::new(f));
        self
    }

    pub fn fit(mut self, data: &Dataset) -> Result<Model> {
        let c = self.cfg.clone();
        if data.len() < 2 {
            return Err(Error::Invalid("at least two examples are needed".into()));
        }
        let labels = data.labels();
        if labels.len() < 2 {
            return Err(Error::Invalid(format!(
                "at least two distinct labels are needed, found {labels:?}"
            )));
        }
        if !(0.0..1.0).contains(&c.validation) || c.validation == 0.0 {
            return Err(Error::Invalid("validation must be between 0 and 1".into()));
        }
        if c.d % c.heads != 0 {
            return Err(Error::Invalid(format!(
                "d ({}) must be a multiple of heads ({})",
                c.d, c.heads
            )));
        }
        let label_ix: HashMap<&str, u32> = labels.iter().enumerate().map(|(i, l)| (l.as_str(), i as u32)).collect();
        let mut rng = StdRng::seed_from_u64(c.seed);
        let (tr, va) = split(data, c.validation, &mut rng);
        let opts = SchemaOptions {
            anchors: c.anchors,
            pairs: c.pair_relations,
        };
        let schema = Schema::fit(tr.iter().map(|&i| &data.examples[i].input), opts);
        let enc =
            |ix: &[usize]| -> Vec<Encoded> { ix.iter().map(|&i| schema.encode(&data.examples[i].input)).collect() };
        let (etr, eva) = (enc(&tr), enc(&va));
        let label_of =
            |ix: &[usize]| -> Vec<u32> { ix.iter().map(|&i| label_ix[data.examples[i].label.as_str()]).collect() };
        let (ytr, yva) = (label_of(&tr), label_of(&va));
        let wtr: Vec<f32> = tr.iter().map(|&i| data.examples[i].weight).collect();
        let wva: Vec<f32> = va.iter().map(|&i| data.examples[i].weight).collect();

        let net_cfg = NetConfig {
            d: c.d,
            layers: c.layers,
            heads: c.heads,
            ff: c.ff,
            freqs: c.freqs,
            sigma: c.sigma,
            n_labels: labels.len(),
            token_mlp: c.token_mlp,
            pair_rel: c.pair_relations && schema.has_pairs(),
            dropout: c.dropout,
            noise: c.noise,
        };
        let dev = Device::Cpu;
        let params = Params::fresh(StdRng::seed_from_u64(c.seed ^ 0x5eed_5eed), &dev);
        let net = Net::new(net_cfg.clone(), &schema, &params)?;
        let vars = params.vars();
        let n_params: usize = vars.iter().map(|(_, v)| v.elem_count()).sum();
        let mut opt = AdamW::new(
            vars.iter().map(|(_, v)| v.clone()).collect(),
            ParamsAdamW {
                lr: c.learning_rate,
                beta1: 0.9,
                beta2: 0.98,
                eps: 1e-8,
                weight_decay: c.weight_decay,
            },
        )?;
        let workers = threads(c.threads);
        let bs = c.batch.min(etr.len()).max(1);
        let eval_every = (etr.len() / bs).clamp(100, 1000).min(c.max_steps.max(1));
        let warmup = 200.min(c.max_steps / 10).max(1);

        let t0 = Instant::now();
        let mut order: Vec<usize> = (0..etr.len()).collect();
        let mut batches: Vec<Vec<usize>> = Vec::new();
        let (mut step, mut best, mut best_step, mut since_best, mut pos) = (0usize, -1.0f64, 0usize, 0usize, 0usize);
        let mut best_weights: Option<HashMap<String, Tensor>> = None;
        let mut loss_acc = 0.0;
        loop {
            if pos >= batches.len() {
                // batches of similar sizes (less padding): shuffle, sort windows of 32
                // batches by token count, cut, shuffle the batches
                order.shuffle(&mut rng);
                batches.clear();
                for window in order.chunks(bs * 32) {
                    let mut w = window.to_vec();
                    w.sort_by_key(|&i| etr[i].slots.len());
                    batches.extend(
                        w.chunks(bs)
                            .filter(|ch| ch.len() == bs || order.len() < bs)
                            .map(|ch| ch.to_vec()),
                    );
                }
                batches.shuffle(&mut rng);
                pos = 0;
            }
            let idx = &batches[pos][..];
            pos += 1;
            let total_w: f32 = idx.iter().map(|&i| wtr[i]).sum::<f32>().max(1e-12);
            let results: Vec<Result<(GradStore, f64)>> = std::thread::scope(|s| {
                let hs: Vec<_> = idx
                    .chunks(idx.len().div_ceil(workers))
                    .enumerate()
                    .map(|(w, ch)| {
                        let (net, schema, etr, ytr, wtr, dev) = (&net, &schema, &etr, &ytr, &wtr, &dev);
                        let seed = c.seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ ((step as u64) << 16) ^ w as u64;
                        s.spawn(move || -> Result<(GradStore, f64)> {
                            let rng = RefCell::new(StdRng::seed_from_u64(seed));
                            let docs: Vec<&Encoded> = ch.iter().map(|&i| &etr[i]).collect();
                            let y =
                                Tensor::from_vec(ch.iter().map(|&i| ytr[i]).collect::<Vec<u32>>(), (ch.len(), 1), dev)?;
                            let wt = Tensor::from_vec(
                                ch.iter().map(|&i| wtr[i] / total_w).collect::<Vec<f32>>(),
                                ch.len(),
                                dev,
                            )?;
                            let bt = Batch::new(&docs, schema, net.cfg.pair_rel, dev)?;
                            let logp = candle_nn::ops::log_softmax(&net.forward(&bt, &Mode::Train(&rng))?, D::Minus1)?;
                            let nll = logp.gather(&y, 1)?.squeeze(1)?.neg()?;
                            let mut per = nll;
                            if c.label_smoothing > 0.0 {
                                let u = logp.mean(1)?.neg()?;
                                let ls = c.label_smoothing as f64;
                                per = ((per * (1.0 - ls))? + (u * ls)?)?;
                            }
                            let loss = (per * wt)?.sum_all()?;
                            let lv = loss.to_scalar::<f32>()? as f64;
                            Ok((loss.backward()?, lv))
                        })
                    })
                    .collect();
                hs.into_iter()
                    .map(|h| h.join().expect("training thread panicked"))
                    .collect()
            });
            let mut stores = Vec::with_capacity(results.len());
            let mut loss_v = 0.0;
            for r in results {
                let (g, l) = r?;
                stores.push(g);
                loss_v += l;
            }
            let mut grads = stores.remove(0);
            for (_, v) in &vars {
                let t = v.as_tensor();
                let mut acc = grads.get(t).cloned();
                for g in &stores {
                    if let Some(x) = g.get(t) {
                        acc = Some(match acc {
                            Some(a) => (a + x)?,
                            None => x.clone(),
                        });
                    }
                }
                if let Some(a) = acc {
                    grads.insert(t, a);
                }
            }
            let lr = if step < warmup {
                c.learning_rate * (step + 1) as f64 / warmup as f64
            } else {
                let p = (step - warmup) as f64 / (c.max_steps - warmup).max(1) as f64;
                c.learning_rate * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * p.min(1.0)).cos()))
            };
            opt.set_learning_rate(lr);
            opt.step(&grads)?;
            loss_acc += loss_v;
            step += 1;
            if step % eval_every == 0 || step >= c.max_steps {
                let l = logits(&net, &schema, &eva, &dev, workers)?;
                let pred: Vec<u32> = l.iter().map(|x| argmax(x)).collect();
                let acc = metrics::accuracy(&pred, &yva);
                let secs = t0.elapsed().as_secs_f64();
                if acc > best {
                    best = acc;
                    best_step = step;
                    since_best = 0;
                    let mut m = HashMap::new();
                    for (k, v) in &vars {
                        m.insert(k.clone(), v.as_tensor().copy()?);
                    }
                    best_weights = Some(m);
                } else {
                    since_best += 1;
                }
                if let Some(f) = self.on_progress.as_mut() {
                    f(&Progress {
                        step,
                        max_steps: c.max_steps,
                        loss: loss_acc / eval_every as f64,
                        val_accuracy: acc,
                        best_val_accuracy: best,
                        seconds: secs,
                    });
                }
                loss_acc = 0.0;
                let out_of_time = c.max_minutes.is_some_and(|m| secs / 60.0 > m);
                if since_best >= c.patience || step >= c.max_steps || out_of_time {
                    break;
                }
            }
        }
        let seconds = t0.elapsed().as_secs_f64();
        let weights = best_weights.expect("at least one evaluation");
        let best_net = Net::new(net_cfg.clone(), &schema, &Params::loaded(weights.clone(), &dev))?;
        let l = logits(&best_net, &schema, &eva, &dev, workers)?;
        let temperature = calibrate(&l, &yva, &wva);
        let pred: Vec<u32> = l.iter().map(|x| argmax(x)).collect();
        let report = TrainReport {
            examples: data.len(),
            train: etr.len(),
            validation: eva.len(),
            steps: step,
            best_step,
            seconds,
            val_accuracy: best,
            val_macro_f1: metrics::macro_f1(&pred, &yva, labels.len()),
            params: n_params,
            seed: c.seed,
            threads: workers,
        };
        let info = ModelInfo {
            format: FORMAT.to_string(),
            reflex_version: env!("CARGO_PKG_VERSION").to_string(),
            labels,
            net: net_cfg,
            schema_options: opts,
            temperature,
            report: Some(report),
        };
        Model::from_parts(info, schema, weights)
    }
}

/// Softmax temperature minimizing the weighted negative log-likelihood on validation.
fn calibrate(logits: &[Vec<f32>], gold: &[u32], w: &[f32]) -> f32 {
    let nll = |t: f32| -> f64 {
        logits
            .iter()
            .zip(gold)
            .zip(w)
            .map(|((l, &g), &w)| -(softmax(l, t)[g as usize].max(1e-12) as f64).ln() * w as f64)
            .sum()
    };
    (0..=48)
        .map(|i| 0.25f32 * 2f32.powf(i as f32 / 8.0)) // 0.25 .. 16
        .map(|t| (t, nll(t)))
        .fold((1.0, f64::INFINITY), |b, x| if x.1 < b.1 { x } else { b })
        .0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Example;
    use serde_json::json;

    #[test]
    fn split_keeps_groups_together() {
        let ex: Vec<Example> = (0..100)
            .map(|i| Example::new(json!({"i": i}), "a").with_group(format!("g{}", i / 10)))
            .collect();
        let (tr, va) = split(&Dataset::new(ex.clone()), 0.2, &mut StdRng::seed_from_u64(3));
        assert_eq!(tr.len() + va.len(), 100);
        assert_eq!(va.len(), 20);
        let g = |v: &[usize]| {
            v.iter()
                .map(|&i| ex[i].group.clone().unwrap())
                .collect::<std::collections::HashSet<_>>()
        };
        assert!(g(&tr).is_disjoint(&g(&va)));
    }

    #[test]
    fn calibration_softens_overconfident_logits() {
        // right two times out of three with logits that claim certainty
        let l = vec![vec![10.0, 0.0], vec![10.0, 0.0], vec![10.0, 0.0]];
        let t = calibrate(&l, &[0, 0, 1], &[1.0, 1.0, 1.0]);
        assert!(t > 4.0, "temperature {t}");
    }
}
