//! Accuracy, macro-F1, confusion matrix, calibration error.

use serde::Serialize;

/// Quality of a model on labeled examples.
#[derive(Debug, Clone, Serialize)]
pub struct Evaluation {
    pub examples: usize,
    pub accuracy: f64,
    pub macro_f1: f64,
    /// expected calibration error (10 bins on the top probability)
    pub calibration_error: f64,
    pub labels: Vec<String>,
    /// confusion[true][predicted]
    pub confusion: Vec<Vec<usize>>,
    /// examples whose label the model does not know
    pub unknown_labels: usize,
}

pub(crate) fn accuracy(pred: &[u32], gold: &[u32]) -> f64 {
    pred.iter().zip(gold).filter(|(p, g)| p == g).count() as f64 / gold.len().max(1) as f64
}

pub(crate) fn macro_f1(pred: &[u32], gold: &[u32], n: usize) -> f64 {
    let mut f1s = Vec::new();
    for c in 0..n as u32 {
        let tp = pred.iter().zip(gold).filter(|(p, g)| **p == c && **g == c).count() as f64;
        let fp = pred.iter().zip(gold).filter(|(p, g)| **p == c && **g != c).count() as f64;
        let fneg = pred.iter().zip(gold).filter(|(p, g)| **p != c && **g == c).count() as f64;
        if tp + fp + fneg > 0.0 {
            f1s.push(2.0 * tp / (2.0 * tp + fp + fneg));
        }
    }
    f1s.iter().sum::<f64>() / f1s.len().max(1) as f64
}

/// Expected calibration error of the top probability, in 10 equal bins.
pub(crate) fn calibration_error(top_p: &[f32], correct: &[bool]) -> f64 {
    let mut bins = [(0.0f64, 0.0f64, 0usize); 10];
    for (&p, &c) in top_p.iter().zip(correct) {
        let b = ((p * 10.0) as usize).min(9);
        bins[b].0 += p as f64;
        bins[b].1 += if c { 1.0 } else { 0.0 };
        bins[b].2 += 1;
    }
    let n = top_p.len().max(1) as f64;
    bins.iter().filter(|b| b.2 > 0).map(|b| (b.0 - b.1).abs() / n).sum()
}
