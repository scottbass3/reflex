//! Turns any JSON document into a set of tokens, without knowing its meaning.
//!
//! Rules, applied to the root object:
//! - a key whose value is an object gives one token (slot = the key);
//! - a key whose value is an array gives one token per element (slot = `key[]`);
//! - the root's own scalars share one token (slot = `$`).
//!
//! Inside a token, nested scalars become fields named by their path (`objects[].x`).
//! Strings are categorical fields, numbers and booleans numeric ones. Array order is
//! not encoded: an array of entities is a set.
//!
//! Anchors (optional): a slot that occurs at most once per document (an object such as
//! `player`, or the root) is an anchor. Every other token gets, for each field it
//! shares by name with an anchor, the difference with the anchor's value and the
//! anchor's value itself (numbers), or an equality flag (strings).
//!
//! Pair relations (optional): a field name, without its slot prefix, that occurs in at
//! least two tokens of one document is comparable. The model gets, for every pair of
//! tokens, the scaled differences of their comparable numbers and the equality of their
//! comparable strings.
//!
//! The schema (slots, fields, normalization, vocabularies) is inferred from training
//! data. At inference an unknown slot or field is ignored, and an unknown string maps to
//! its field's "unknown" entry.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::OnceLock;

#[derive(Debug, Clone)]
enum Leaf {
    Num(f64),
    Str(String),
}

#[derive(Debug, Clone)]
struct RawToken {
    slot: String,
    leaves: Vec<(String, Leaf)>,
}

fn flatten(v: &Value, path: &str, out: &mut Vec<(String, Leaf)>) {
    match v {
        Value::Null => {}
        Value::Bool(b) => out.push((path.to_string(), Leaf::Num(if *b { 1.0 } else { 0.0 }))),
        Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                out.push((path.to_string(), Leaf::Num(f)))
            }
        }
        Value::String(s) => out.push((path.to_string(), Leaf::Str(s.clone()))),
        Value::Object(m) => {
            for (k, x) in m {
                flatten(x, &format!("{path}.{k}"), out);
            }
        }
        Value::Array(a) => {
            // arrays nested inside a token: positional fields
            for (i, x) in a.iter().enumerate() {
                flatten(x, &format!("{path}[{i}]"), out);
            }
        }
    }
}

fn raw_tokens(doc: &Value) -> Vec<RawToken> {
    let mut toks = Vec::new();
    let mut root = Vec::new();
    let push_array = |key: &str, a: &Vec<Value>, toks: &mut Vec<RawToken>| {
        let slot = format!("{key}[]");
        for x in a {
            let mut leaves = Vec::new();
            match x {
                Value::Object(_) | Value::Array(_) => flatten(x, &slot, &mut leaves),
                _ => flatten(x, &format!("{slot}.value"), &mut leaves),
            }
            toks.push(RawToken {
                slot: slot.clone(),
                leaves,
            });
        }
    };
    match doc {
        Value::Object(m) => {
            for (k, v) in m {
                match v {
                    Value::Object(_) => {
                        let mut leaves = Vec::new();
                        flatten(v, k, &mut leaves);
                        toks.push(RawToken {
                            slot: k.clone(),
                            leaves,
                        });
                    }
                    Value::Array(a) => push_array(k, a, &mut toks),
                    _ => flatten(v, k, &mut root),
                }
            }
        }
        Value::Array(a) => push_array("$", a, &mut toks),
        _ => flatten(doc, "$value", &mut root),
    }
    if !root.is_empty() {
        toks.push(RawToken {
            slot: "$".into(),
            leaves: root,
        });
    }
    toks
}

/// Field name without its slot prefix: `objects[].x` -> `x`, `player.x` -> `x`.
fn short_name<'a>(path: &'a str, slot: &str) -> &'a str {
    if slot == "$" {
        return path;
    }
    path.strip_prefix(slot)
        .and_then(|p| p.strip_prefix('.'))
        .unwrap_or(path)
}

/// Adds the anchor fields to the non-anchor tokens (see the module comment).
fn add_anchor_fields(toks: &mut [RawToken], anchors: &[String]) {
    if anchors.is_empty() {
        return;
    }
    let anchor_toks: Vec<RawToken> = toks.iter().filter(|t| anchors.contains(&t.slot)).cloned().collect();
    for t in toks.iter_mut() {
        if anchors.contains(&t.slot) {
            continue;
        }
        let mut extra = Vec::new();
        for a in &anchor_toks {
            for (p, v) in &t.leaves {
                let k = short_name(p, &t.slot);
                let Some((_, av)) = a.leaves.iter().find(|(ap, _)| short_name(ap, &a.slot) == k) else {
                    continue;
                };
                let base = format!("{}~{}", t.slot, a.slot);
                match (v, av) {
                    (Leaf::Num(x), Leaf::Num(y)) => {
                        extra.push((format!("{base}.d.{k}"), Leaf::Num(x - y)));
                        extra.push((format!("{base}.a.{k}"), Leaf::Num(*y)));
                    }
                    (Leaf::Str(x), Leaf::Str(y)) => {
                        extra.push((format!("{base}.eq.{k}"), Leaf::Num(if x == y { 1.0 } else { 0.0 })));
                    }
                    _ => {}
                }
            }
        }
        t.leaves.extend(extra);
    }
}

fn tokens(doc: &Value, anchors: &[String]) -> Vec<RawToken> {
    let mut t = raw_tokens(doc);
    add_anchor_fields(&mut t, anchors);
    t
}

fn hash_str(v: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    v.hash(&mut h);
    h.finish()
}

#[derive(Default)]
struct Welford {
    n: f64,
    mean: f64,
    m2: f64,
}

impl Welford {
    fn push(&mut self, x: f64) {
        self.n += 1.0;
        let d = x - self.mean;
        self.mean += d / self.n;
        self.m2 += d * (x - self.mean);
    }
    fn std(&self) -> f32 {
        let var = if self.n > 1.0 { self.m2 / (self.n - 1.0) } else { 0.0 };
        (var.sqrt() as f32).max(1e-3)
    }
}

/// What the schema derives on top of the raw tokens.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchemaOptions {
    /// fields relative to the slots that occur at most once per document
    pub anchors: bool,
    /// comparable fields for the pair relations of the attention
    pub pairs: bool,
}

impl Default for SchemaOptions {
    fn default() -> Self {
        SchemaOptions {
            anchors: true,
            pairs: true,
        }
    }
}

/// Lookup tables, rebuilt after loading.
#[derive(Debug, Clone, Default)]
struct Index {
    slot: HashMap<String, u32>,
    num: HashMap<String, u16>,
    cat: HashMap<String, u16>,
    pair_num: HashMap<String, u16>,
    pair_cat: HashMap<String, u16>,
}

/// The structure inferred from the training inputs.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Schema {
    pub slots: Vec<String>,
    pub num_fields: Vec<String>,
    pub num_mean: Vec<f32>,
    pub num_std: Vec<f32>,
    /// slot of each numeric field (a field only ever appears in one slot)
    pub num_slot: Vec<u32>,
    pub cat_fields: Vec<String>,
    /// per categorical field: value -> row in the shared table (row 0 = absent)
    pub cat_vocab: Vec<HashMap<String, u32>>,
    /// per categorical field: row of its "unknown value"
    pub cat_unk: Vec<u32>,
    pub cat_rows: usize,
    /// slots used as anchors (empty when the option is off)
    pub anchors: Vec<String>,
    /// comparable numeric field names and their scale (pooled standard deviation)
    pub pair_num: Vec<String>,
    pub pair_num_scale: Vec<f32>,
    /// comparable string field names
    pub pair_cat: Vec<String>,
    #[serde(skip)]
    index: OnceLock<Index>,
}

/// One encoded document: tokens with sparse fields.
#[derive(Debug, Clone, Default)]
pub struct Encoded {
    pub slots: Vec<u32>,
    /// per token: (numeric field id, normalized value)
    pub nums: Vec<Vec<(u16, f32)>>,
    /// per token: (categorical field id, table row)
    pub cats: Vec<Vec<(u16, u32)>>,
    /// per token: (comparable numeric field id, value / scale)
    pub pair_num: Vec<Vec<(u16, f32)>>,
    /// per token: (comparable string field id, hash of the value)
    pub pair_cat: Vec<Vec<(u16, u64)>>,
}

/// Slots that never occur more than once in a document.
fn find_anchors<'a>(docs: impl Iterator<Item = &'a Value>) -> Vec<String> {
    let mut max_count: HashMap<String, usize> = HashMap::new();
    for d in docs {
        let mut c: HashMap<String, usize> = HashMap::new();
        for t in raw_tokens(d) {
            *c.entry(t.slot).or_default() += 1;
        }
        for (k, v) in c {
            let e = max_count.entry(k).or_default();
            *e = (*e).max(v);
        }
    }
    let mut a: Vec<String> = max_count.into_iter().filter(|(_, v)| *v <= 1).map(|(k, _)| k).collect();
    a.sort();
    a
}

/// Field names found in two tokens or more of one document, with the scale of the numbers.
fn find_pairs<'a>(docs: impl Iterator<Item = &'a Value>) -> (Vec<String>, Vec<f32>, Vec<String>) {
    let mut num_ok: HashMap<String, bool> = HashMap::new();
    let mut cat_ok: HashMap<String, bool> = HashMap::new();
    let mut stats: HashMap<String, Welford> = HashMap::new();
    for d in docs {
        let mut cn: HashMap<String, usize> = HashMap::new();
        let mut cc: HashMap<String, usize> = HashMap::new();
        for t in raw_tokens(d) {
            for (p, leaf) in &t.leaves {
                let k = short_name(p, &t.slot).to_string();
                match leaf {
                    Leaf::Num(x) => {
                        stats.entry(k.clone()).or_default().push(*x);
                        *cn.entry(k).or_default() += 1;
                    }
                    Leaf::Str(_) => *cc.entry(k).or_default() += 1,
                }
            }
        }
        for (k, c) in cn {
            *num_ok.entry(k).or_default() |= c >= 2;
        }
        for (k, c) in cc {
            *cat_ok.entry(k).or_default() |= c >= 2;
        }
    }
    let mut num: Vec<String> = num_ok.into_iter().filter(|(_, ok)| *ok).map(|(k, _)| k).collect();
    num.sort();
    let scale = num.iter().map(|k| stats[k].std()).collect();
    let mut cat: Vec<String> = cat_ok.into_iter().filter(|(_, ok)| *ok).map(|(k, _)| k).collect();
    cat.sort();
    (num, scale, cat)
}

impl Schema {
    /// Infers the schema from training inputs.
    pub fn fit<'a>(docs: impl Iterator<Item = &'a Value> + Clone, opts: SchemaOptions) -> Schema {
        let anchors = if opts.anchors {
            find_anchors(docs.clone())
        } else {
            Vec::new()
        };
        let (pair_num, pair_num_scale, pair_cat) = if opts.pairs {
            find_pairs(docs.clone())
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        let mut slots: Vec<String> = Vec::new();
        let mut slot_ix: HashMap<String, usize> = HashMap::new();
        let mut num_ix: HashMap<String, usize> = HashMap::new();
        let mut num_fields = Vec::new();
        let mut num_slot: Vec<u32> = Vec::new();
        let mut stats: Vec<Welford> = Vec::new();
        let mut cat_ix: HashMap<String, usize> = HashMap::new();
        let mut cat_fields = Vec::new();
        let mut vocab: Vec<HashMap<String, u32>> = Vec::new();
        for d in docs {
            for t in tokens(d, &anchors) {
                if !slot_ix.contains_key(&t.slot) {
                    slot_ix.insert(t.slot.clone(), slots.len());
                    slots.push(t.slot.clone());
                }
                for (path, leaf) in t.leaves {
                    match leaf {
                        Leaf::Num(x) => {
                            // a path seen first as a string stays categorical
                            if cat_ix.contains_key(&path) {
                                continue;
                            }
                            let i = *num_ix.entry(path.clone()).or_insert_with(|| {
                                num_fields.push(path.clone());
                                num_slot.push(slot_ix[&t.slot] as u32);
                                stats.push(Welford::default());
                                num_fields.len() - 1
                            });
                            stats[i].push(x);
                        }
                        Leaf::Str(v) => {
                            if num_ix.contains_key(&path) {
                                continue;
                            }
                            let i = *cat_ix.entry(path.clone()).or_insert_with(|| {
                                cat_fields.push(path.clone());
                                vocab.push(HashMap::new());
                                cat_fields.len() - 1
                            });
                            let n = vocab[i].len() as u32;
                            vocab[i].entry(v).or_insert(n);
                        }
                    }
                }
            }
        }
        // shared table: row 0 = absent, then per field: unknown + values
        let mut next = 1u32;
        let mut cat_vocab = Vec::new();
        let mut cat_unk = Vec::new();
        for v in vocab {
            cat_unk.push(next);
            next += 1;
            let m: HashMap<String, u32> = v.iter().map(|(k, &i)| (k.clone(), next + i)).collect();
            next += m.len() as u32;
            cat_vocab.push(m);
        }
        Schema {
            slots,
            num_fields,
            num_mean: stats.iter().map(|s| s.mean as f32).collect(),
            num_std: stats.iter().map(|s| s.std()).collect(),
            num_slot,
            cat_fields,
            cat_vocab,
            cat_unk,
            cat_rows: next as usize,
            anchors,
            pair_num,
            pair_num_scale,
            pair_cat,
            index: OnceLock::new(),
        }
    }

    fn index(&self) -> &Index {
        self.index.get_or_init(|| {
            let ix = |v: &[String]| v.iter().enumerate().map(|(i, s)| (s.clone(), i as u16)).collect();
            Index {
                slot: self
                    .slots
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (s.clone(), i as u32))
                    .collect(),
                num: ix(&self.num_fields),
                cat: ix(&self.cat_fields),
                pair_num: ix(&self.pair_num),
                pair_cat: ix(&self.pair_cat),
            }
        })
    }

    /// Numeric fields of each slot, in field order.
    pub fn slot_fields(&self) -> Vec<Vec<u16>> {
        let mut v = vec![Vec::new(); self.slots.len()];
        for (f, &s) in self.num_slot.iter().enumerate() {
            v[s as usize].push(f as u16);
        }
        v
    }

    /// Number of features of one token pair.
    pub fn pair_features(&self) -> usize {
        2 * self.pair_num.len() + 2 * self.pair_cat.len() + 1
    }

    pub fn has_pairs(&self) -> bool {
        !self.pair_num.is_empty() || !self.pair_cat.is_empty()
    }

    pub fn encode(&self, doc: &Value) -> Encoded {
        let ix = self.index();
        let mut e = Encoded::default();
        for t in tokens(doc, &self.anchors) {
            let Some(&slot) = ix.slot.get(&t.slot) else { continue };
            let (mut nums, mut cats, mut pn, mut pc) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (path, leaf) in &t.leaves {
                let k = short_name(path, &t.slot);
                match leaf {
                    Leaf::Num(x) => {
                        if let Some(&i) = ix.num.get(path) {
                            let i = i as usize;
                            let z = ((*x as f32) - self.num_mean[i]) / self.num_std[i];
                            nums.push((i as u16, z.clamp(-10.0, 10.0)));
                        }
                        if let Some(&i) = ix.pair_num.get(k) {
                            pn.push((i, (*x as f32) / self.pair_num_scale[i as usize]));
                        }
                    }
                    Leaf::Str(v) => {
                        if let Some(&i) = ix.cat.get(path) {
                            let i = i as usize;
                            let row = self.cat_vocab[i].get(v).copied().unwrap_or(self.cat_unk[i]);
                            cats.push((i as u16, row));
                        }
                        if let Some(&i) = ix.pair_cat.get(k) {
                            pc.push((i, hash_str(v)));
                        }
                    }
                }
            }
            e.slots.push(slot);
            e.nums.push(nums);
            e.cats.push(cats);
            e.pair_num.push(pn);
            e.pair_cat.push(pc);
        }
        e
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn game() -> Vec<Value> {
        vec![
            json!({"player": {"x": 0, "y": 0, "hp": 100}, "objects": [
                {"name": "medkit", "x": 3, "y": 4}, {"name": "imp", "x": -1, "y": 2}]}),
            json!({"player": {"x": 1, "y": 1, "hp": 50}, "objects": [{"name": "medkit", "x": 2, "y": 2}], "tick": 7}),
        ]
    }

    #[test]
    fn one_token_per_entity() {
        let docs = game();
        let s = Schema::fit(
            docs.iter(),
            SchemaOptions {
                anchors: false,
                pairs: false,
            },
        );
        let e = s.encode(&docs[0]);
        assert_eq!(e.slots.len(), 3); // player, two objects
        let e = s.encode(&docs[1]);
        assert_eq!(e.slots.len(), 3); // player, one object, root scalars
        assert!(s.slots.contains(&"$".to_string()));
    }

    #[test]
    fn anchors_are_singletons() {
        let docs = game();
        let s = Schema::fit(
            docs.iter(),
            SchemaOptions {
                anchors: true,
                pairs: false,
            },
        );
        assert_eq!(s.anchors, vec!["$".to_string(), "player".to_string()]);
        assert!(s.num_fields.contains(&"objects[]~player.d.x".to_string()));
        // hp is not shared with the objects: no relation for it
        assert!(!s.num_fields.iter().any(|f| f.contains("d.hp")));
    }

    #[test]
    fn comparable_fields() {
        let docs = game();
        let s = Schema::fit(
            docs.iter(),
            SchemaOptions {
                anchors: false,
                pairs: true,
            },
        );
        assert_eq!(s.pair_num, vec!["x".to_string(), "y".to_string()]);
        assert_eq!(s.pair_cat, vec!["name".to_string()]);
        let e = s.encode(&docs[0]);
        assert!(e.pair_num.iter().all(|t| t.len() == 2));
    }

    #[test]
    fn unknown_values_are_tolerated() {
        let docs = game();
        let s = Schema::fit(docs.iter(), SchemaOptions::default());
        let e = s.encode(&json!({"player": {"x": 1, "new": 3}, "objects": [{"name": "cacodemon"}], "other": [1, 2]}));
        assert_eq!(e.slots.len(), 2); // unknown slot `other[]` dropped
        let name = s.cat_fields.iter().position(|f| f == "objects[].name").unwrap();
        assert!(e.cats.iter().any(|c| *c == vec![(name as u16, s.cat_unk[name])]));
    }

    #[test]
    fn edge_cases() {
        let docs = [
            json!({"a": [], "b": {"c": [1, [2, 3]]}, "flag": true}),
            json!([1, 2]),
            json!("text"),
            json!(null),
        ];
        let s = Schema::fit(docs.iter(), SchemaOptions::default());
        assert!(s.num_fields.contains(&"b.c[1][0]".to_string()));
        assert_eq!(s.encode(&docs[1]).slots.len(), 2);
        assert_eq!(s.encode(&docs[3]).slots.len(), 0);
    }

    #[test]
    fn serde_round_trip_keeps_encoding() {
        let docs = game();
        let s = Schema::fit(docs.iter(), SchemaOptions::default());
        let s2: Schema = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        let (a, b) = (s.encode(&docs[0]), s2.encode(&docs[0]));
        assert_eq!(a.slots, b.slots);
        assert_eq!(a.nums, b.nums);
        assert_eq!(a.pair_cat, b.pair_cat);
    }
}
