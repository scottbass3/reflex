//! The network: token embeddings, a pre-LN transformer encoder with relation-aware
//! attention, and a classification head on a CLS token.
//!
//! token = slot embedding + sum over its numeric fields of PLR(value)
//!       + sum over its categorical fields of an embedding, then an optional residual MLP.
//! PLR (periodic, linear, ReLU; Gorishniy et al. 2022): v -> [sin 2πcv, cos 2πcv] with
//! learned frequencies c per field, then a per-field linear layer and ReLU.
//!
//! Pair relations: for tokens i and j, the pair features (scaled differences of their
//! comparable numbers, equality of their comparable strings, presence masks, i == j) go
//! through a small MLP shared by the layers. Each layer turns the result into an
//! attention bias per head and into a value added to what i reads from j
//! (relation-aware attention, Shaw et al. 2018).

use crate::params::{normal, Init, Params};
use crate::schema::{Encoded, Schema};
use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{Embedding, Linear};
use rand::rngs::StdRng;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;

const PAIR_HIDDEN: usize = 64;
const PAIR_DIM: usize = 32;

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct NetConfig {
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub ff: usize,
    pub freqs: usize,
    pub sigma: f32,
    pub n_labels: usize,
    pub token_mlp: bool,
    pub pair_rel: bool,
    pub dropout: f32,
    pub noise: f32,
}

/// Training draws dropout masks and input noise from its own seeded generator.
pub(crate) enum Mode<'a> {
    Eval,
    Train(&'a RefCell<StdRng>),
}

fn dropout(x: &Tensor, p: f32, mode: &Mode) -> Result<Tensor> {
    match mode {
        Mode::Train(rng) if p > 0.0 => {
            let mut rng = rng.borrow_mut();
            let keep = 1.0 / (1.0 - p);
            let m: Vec<f32> = (0..x.elem_count())
                .map(|_| if rng.gen::<f32>() < p { 0.0 } else { keep })
                .collect();
            x * Tensor::from_vec(m, x.shape(), x.device())?
        }
        _ => Ok(x.clone()),
    }
}

/// Numeric fields of the tokens of one slot: only the fields that slot has.
pub(crate) struct SlotGroup {
    fields: Tensor, // [Fs] u32, global field ids
    vals: Tensor,   // [Ns,Fs] f32
    mask: Tensor,   // [Ns,Fs] f32
}

pub(crate) struct Batch {
    b: usize,
    t: usize,
    slots: Tensor,          // [B,T] u32
    groups: Vec<SlotGroup>, // one per slot present in the batch
    perm: Tensor,           // [B*T] u32: row of each token in [zero; group rows...]
    cat_ids: Tensor,        // [B,T,Fc] u32
    cat_mask: Tensor,       // [B,T,Fc,1]
    attn: Tensor,           // [B,1,1,T+1] additive
    rel: Option<Tensor>,    // [B,T+1,T+1,P] pair features (row/column 0 = CLS, zeros)
}

impl Batch {
    pub fn new(docs: &[&Encoded], schema: &Schema, pairs: bool, dev: &Device) -> Result<Batch> {
        let b = docs.len();
        let t = docs.iter().map(|e| e.slots.len()).max().unwrap_or(0).max(1);
        let fc = schema.cat_fields.len().max(1);
        let slot_fields = schema.slot_fields();
        let mut local = vec![0usize; schema.num_fields.len()];
        for fs in &slot_fields {
            for (j, &f) in fs.iter().enumerate() {
                local[f as usize] = j;
            }
        }
        let ns = slot_fields.len();
        let mut gvals: Vec<Vec<f32>> = vec![Vec::new(); ns];
        let mut gmask: Vec<Vec<f32>> = vec![Vec::new(); ns];
        let mut grows = vec![0usize; ns];
        let mut tok_row: Vec<(usize, usize)> = vec![(usize::MAX, 0); b * t];
        let mut slots = vec![0u32; b * t];
        let mut ci = vec![0u32; b * t * fc];
        let mut cm = vec![0f32; b * t * fc];
        let mut attn = vec![0f32; b * (t + 1)];
        for (i, e) in docs.iter().enumerate() {
            for j in 0..t {
                if j >= e.slots.len() {
                    attn[i * (t + 1) + 1 + j] = -1e9;
                    continue;
                }
                let s = e.slots[j] as usize;
                slots[i * t + j] = s as u32;
                let nf = slot_fields[s].len();
                if nf > 0 {
                    let base = gvals[s].len();
                    gvals[s].resize(base + nf, 0.0);
                    gmask[s].resize(base + nf, 0.0);
                    for &(k, v) in &e.nums[j] {
                        let o = base + local[k as usize];
                        gvals[s][o] = v;
                        gmask[s][o] = 1.0;
                    }
                    tok_row[i * t + j] = (s, grows[s]);
                    grows[s] += 1;
                }
                for &(k, r) in &e.cats[j] {
                    let o = (i * t + j) * fc + k as usize;
                    ci[o] = r;
                    cm[o] = 1.0;
                }
            }
        }
        let mut offset = vec![0usize; ns];
        let mut next = 1usize; // row 0 = zeros (padding, slots without numeric fields)
        let mut groups = Vec::new();
        for s in 0..ns {
            if grows[s] == 0 {
                continue;
            }
            offset[s] = next;
            next += grows[s];
            let nf = slot_fields[s].len();
            let ids: Vec<u32> = slot_fields[s].iter().map(|&f| f as u32).collect();
            groups.push(SlotGroup {
                fields: Tensor::from_vec(ids, nf, dev)?,
                vals: Tensor::from_vec(std::mem::take(&mut gvals[s]), (grows[s], nf), dev)?,
                mask: Tensor::from_vec(std::mem::take(&mut gmask[s]), (grows[s], nf), dev)?,
            });
        }
        let perm: Vec<u32> = tok_row
            .iter()
            .map(|&(s, r)| if s == usize::MAX { 0 } else { (offset[s] + r) as u32 })
            .collect();
        let rel = if pairs && schema.has_pairs() {
            Some(pair_tensor(docs, schema, t, dev)?)
        } else {
            None
        };
        Ok(Batch {
            b,
            t,
            slots: Tensor::from_vec(slots, (b, t), dev)?,
            groups,
            perm: Tensor::from_vec(perm, b * t, dev)?,
            cat_ids: Tensor::from_vec(ci, (b, t, fc), dev)?,
            cat_mask: Tensor::from_vec(cm, (b, t, fc, 1), dev)?,
            attn: Tensor::from_vec(attn, (b, 1, 1, t + 1), dev)?,
            rel,
        })
    }
}

fn pair_tensor(docs: &[&Encoded], schema: &Schema, t: usize, dev: &Device) -> Result<Tensor> {
    let p = schema.pair_features();
    let t1 = t + 1;
    let (kn, kc) = (schema.pair_num.len(), schema.pair_cat.len());
    let mut r = vec![0f32; docs.len() * t1 * t1 * p];
    for (i, e) in docs.iter().enumerate() {
        let n = e.slots.len();
        // dense per-token values for this document
        let mut dn = vec![f32::NAN; n * kn];
        let mut dc = vec![None::<u64>; n * kc];
        for a in 0..n {
            for &(k, v) in &e.pair_num[a] {
                dn[a * kn + k as usize] = v;
            }
            for &(k, h) in &e.pair_cat[a] {
                dc[a * kc + k as usize] = Some(h);
            }
        }
        for a in 0..n {
            for c in 0..n {
                let o = ((i * t1 + a + 1) * t1 + c + 1) * p;
                for k in 0..kn {
                    let (x, y) = (dn[a * kn + k], dn[c * kn + k]);
                    if !x.is_nan() && !y.is_nan() {
                        r[o + 2 * k] = (x - y).clamp(-10.0, 10.0);
                        r[o + 2 * k + 1] = 1.0;
                    }
                }
                for k in 0..kc {
                    if let (Some(x), Some(y)) = (dc[a * kc + k], dc[c * kc + k]) {
                        r[o + 2 * kn + 2 * k] = if x == y { 1.0 } else { 0.0 };
                        r[o + 2 * kn + 2 * k + 1] = 1.0;
                    }
                }
                if a == c {
                    r[o + p - 1] = 1.0;
                }
            }
        }
    }
    Tensor::from_vec(r, (docs.len(), t1, t1, p), dev)
}

struct Norm {
    w: Tensor,
    b: Tensor,
}

impl Norm {
    fn new(d: usize, p: Params) -> Result<Self> {
        Ok(Norm {
            w: p.get(d, "weight", Init::Const(1.0))?,
            b: p.get(d, "bias", Init::Const(0.0))?,
        })
    }
    // primitive ops, so that autograd goes through it
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mean = x.mean_keepdim(D::Minus1)?;
        let xc = x.broadcast_sub(&mean)?;
        let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
        let xn = xc.broadcast_div(&(var + 1e-5)?.sqrt()?)?;
        xn.broadcast_mul(&self.w)?.broadcast_add(&self.b)
    }
}

struct Block {
    ln1: Norm,
    qkv: Linear,
    proj: Linear,
    ln2: Norm,
    fc1: Linear,
    fc2: Linear,
    heads: usize,
    p: f32,
    // pair encoding -> bias per head; -> value per head ([H,dr,dh] weight, [H,1,dh] bias)
    rel: Option<(Linear, Tensor, Tensor)>,
}

impl Block {
    fn new(c: &NetConfig, p: Params) -> Result<Self> {
        let rel = if c.pair_rel {
            let dh = c.d / c.heads;
            let bound = 1.0 / (PAIR_DIM as f32).sqrt();
            Some((
                p.linear("rel_bias", PAIR_DIM, c.heads)?,
                p.get((c.heads, PAIR_DIM, dh), "rel_value.weight", Init::Uniform(bound))?,
                p.get((c.heads, 1, dh), "rel_value.bias", Init::Const(0.0))?,
            ))
        } else {
            None
        };
        Ok(Block {
            ln1: Norm::new(c.d, p.pp("ln1"))?,
            qkv: p.linear("qkv", c.d, 3 * c.d)?,
            proj: p.linear("proj", c.d, c.d)?,
            ln2: Norm::new(c.d, p.pp("ln2"))?,
            fc1: p.linear("fc1", c.d, c.ff)?,
            fc2: p.linear("fc2", c.ff, c.d)?,
            heads: c.heads,
            p: c.dropout,
            rel,
        })
    }

    fn forward(&self, x: &Tensor, mask: &Tensor, rel: Option<&Tensor>, mode: &Mode) -> Result<Tensor> {
        let (b, t, d) = x.dims3()?;
        let h = self.heads;
        let dh = d / h;
        let y = self.ln1.forward(x)?;
        let qkv = self
            .qkv
            .forward(&y)?
            .reshape((b, t, 3, h, dh))?
            .permute((2, 0, 3, 1, 4))?;
        let q = qkv.get(0)?.contiguous()?;
        let k = qkv.get(1)?.contiguous()?;
        let v = qkv.get(2)?.contiguous()?;
        let mut att = (q.matmul(&k.t()?.contiguous()?)? * (1.0 / (dh as f64).sqrt()))?;
        let pair = match (&self.rel, rel) {
            (Some(l), Some(r)) => Some((l, r)),
            _ => None,
        };
        if let Some(((lb, _, _), r)) = pair {
            att = (att + lb.forward(r)?.permute((0, 3, 1, 2))?)?; // [B,T,T,H] -> [B,H,T,T]
        }
        let att = candle_nn::ops::softmax(&att.broadcast_add(mask)?, D::Minus1)?;
        let mut o = att.matmul(&v)?; // [B,H,T,dh]
        if let Some(((_, wv, bv), r)) = pair {
            // what i reads from j also carries the relation (i, j):
            // sum_j att[h,i,j] (r[i,j] W_h + b_h) = (sum_j att[h,i,j] r[i,j]) W_h + b_h
            let dr = r.dim(3)?;
            let s = att.permute((0, 2, 1, 3))?.contiguous()?.matmul(r)?; // [B,T,H,dr]
            let s = s.permute((2, 0, 1, 3))?.contiguous()?.reshape((h, b * t, dr))?;
            let ov = s
                .matmul(wv)?
                .broadcast_add(bv)?
                .reshape((h, b, t, dh))?
                .permute((1, 0, 2, 3))?;
            o = (o + ov)?;
        }
        let o = o.transpose(1, 2)?.reshape((b, t, d))?;
        let x = (x + dropout(&self.proj.forward(&o)?, self.p, mode)?)?;
        let y = self.ln2.forward(&x)?;
        let y = self.fc2.forward(&self.fc1.forward(&y)?.gelu()?)?;
        x + dropout(&y, self.p, mode)?
    }
}

pub(crate) struct Net {
    pub cfg: NetConfig,
    freq: Tensor,  // [F,1,K]
    num_w: Tensor, // [F,2K,d]
    num_b: Tensor, // [F,1,d]
    cat: Embedding,
    slot: Embedding,
    cls: Tensor, // [1,1,d]
    tok_mlp: Option<(Norm, Linear, Linear)>,
    pair: Option<(Linear, Linear)>,
    blocks: Vec<Block>,
    ln_f: Norm,
    head: Linear,
}

impl Net {
    pub fn new(cfg: NetConfig, schema: &Schema, p: &Params) -> Result<Self> {
        let f = schema.num_fields.len().max(1);
        let (k, d) = (cfg.freqs, cfg.d);
        let freq = p.get((f, 1, k), "num.freq", Init::Normal(cfg.sigma))?;
        let num_w = p.get((f, 2 * k, d), "num.w", Init::Uniform(1.0 / ((2 * k) as f32).sqrt()))?;
        let num_b = p.get((f, 1, d), "num.b", Init::Const(0.0))?;
        let cat = p.embedding("cat", schema.cat_rows.max(1), d)?;
        let slot = p.embedding("slot", schema.slots.len().max(1), d)?;
        let cls = p.get((1, 1, d), "cls", Init::Normal(0.02))?;
        let tok_mlp = if cfg.token_mlp {
            Some((
                Norm::new(d, p.pp("tok_mlp.ln"))?,
                p.linear("tok_mlp.fc1", d, cfg.ff)?,
                p.linear("tok_mlp.fc2", cfg.ff, d)?,
            ))
        } else {
            None
        };
        let pair = if cfg.pair_rel {
            Some((
                p.linear("pair.fc1", schema.pair_features(), PAIR_HIDDEN)?,
                p.linear("pair.fc2", PAIR_HIDDEN, PAIR_DIM)?,
            ))
        } else {
            None
        };
        let blocks = (0..cfg.layers)
            .map(|i| Block::new(&cfg, p.pp(&format!("block{i}"))))
            .collect::<Result<Vec<_>>>()?;
        let ln_f = Norm::new(d, p.pp("ln_f"))?;
        let head = p.linear("head", d, cfg.n_labels)?;
        Ok(Net {
            cfg,
            freq,
            num_w,
            num_b,
            cat,
            slot,
            cls,
            tok_mlp,
            pair,
            blocks,
            ln_f,
            head,
        })
    }

    /// Logits [B, n_labels].
    pub fn forward(&self, bt: &Batch, mode: &Mode) -> Result<Tensor> {
        let (b, t, d) = (bt.b, bt.t, self.cfg.d);
        let dev = bt.perm.device();
        // numeric fields, slot by slot: [Fs,Ns,1] * [Fs,1,K] -> PLR -> [Ns,d]
        let two_pi = 2.0 * std::f64::consts::PI;
        let mut parts = vec![Tensor::zeros((1, d), DType::F32, dev)?];
        for g in &bt.groups {
            let freq = (self.freq.index_select(&g.fields, 0)? * two_pi)?;
            let w = self.num_w.index_select(&g.fields, 0)?;
            let bias = self.num_b.index_select(&g.fields, 0)?;
            let mut v = g.vals.t()?.contiguous()?.unsqueeze(2)?;
            if let Mode::Train(rng) = mode {
                if self.cfg.noise > 0.0 {
                    let mut rng = rng.borrow_mut();
                    let n: Vec<f32> = (0..v.elem_count()).map(|_| normal(&mut rng) * self.cfg.noise).collect();
                    let noise = Tensor::from_vec(n, v.shape(), dev)?;
                    v = (v + noise)?;
                }
            }
            let ang = v.broadcast_mul(&freq)?;
            let feats = Tensor::cat(&[ang.sin()?, ang.cos()?], 2)?;
            let h = feats.matmul(&w)?.broadcast_add(&bias)?.relu()?;
            let m = g.mask.t()?.contiguous()?.unsqueeze(2)?;
            parts.push(h.broadcast_mul(&m)?.sum(0)?);
        }
        let hnum = Tensor::cat(&parts, 0)?.index_select(&bt.perm, 0)?.reshape((b, t, d))?;
        let fc = bt.cat_ids.dim(2)?;
        let hcat = self
            .cat
            .forward(&bt.cat_ids.flatten_all()?)?
            .reshape((b, t, fc, d))?
            .broadcast_mul(&bt.cat_mask)?
            .sum(2)?;
        let hslot = self.slot.forward(&bt.slots)?;
        let mut tok = ((hnum + hcat)? + hslot)?;
        if let Some((ln, fc1, fc2)) = &self.tok_mlp {
            let y = fc2.forward(&fc1.forward(&ln.forward(&tok)?)?.gelu()?)?;
            tok = (tok + dropout(&y, self.cfg.dropout, mode)?)?;
        }
        let tok = dropout(&tok, self.cfg.dropout, mode)?;
        let cls = self.cls.broadcast_as((b, 1, d))?;
        let mut x = Tensor::cat(&[&cls, &tok], 1)?;
        let rel = match (&self.pair, &bt.rel) {
            (Some((fc1, fc2)), Some(r)) => Some(fc2.forward(&fc1.forward(r)?.gelu()?)?),
            _ => None,
        };
        for blk in &self.blocks {
            x = blk.forward(&x, &bt.attn, rel.as_ref(), mode)?;
        }
        let pooled = self.ln_f.forward(&x.narrow(1, 0, 1)?.squeeze(1)?)?;
        self.head.forward(&pooled)
    }
}
