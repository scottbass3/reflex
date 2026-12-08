//! Synthetic task: an agent and a few items (food or rocks) at random positions; the
//! decision is where the nearest food is: "left", "right" or "ahead" of the agent's
//! heading. Inputs vary in size and order, as in a game state.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::{json, Value};

pub fn example(rng: &mut StdRng) -> (Value, &'static str) {
    let (ax, ay) = (rng.gen_range(-50.0..50.0f64), rng.gen_range(-50.0..50.0f64));
    let heading = rng.gen_range(0.0..360.0f64);
    let n = rng.gen_range(2..=6);
    let mut items = Vec::new();
    let mut best: Option<(f64, f64)> = None; // (distance, relative angle)
    for i in 0..n {
        let kind = if i == 0 || rng.gen_bool(0.5) { "food" } else { "rock" };
        let (x, y) = (rng.gen_range(-50.0..50.0f64), rng.gen_range(-50.0..50.0f64));
        items.push(json!({"kind": kind, "x": (x * 10.0).round() / 10.0, "y": (y * 10.0).round() / 10.0}));
        if kind == "food" {
            let d = (x - ax).hypot(y - ay);
            let mut rel = (y - ay).atan2(x - ax).to_degrees() - heading;
            rel = (rel + 540.0).rem_euclid(360.0) - 180.0;
            if best.is_none_or(|b| d < b.0) {
                best = Some((d, rel));
            }
        }
    }
    let rel = best.unwrap().1;
    let label = if rel.abs() <= 20.0 {
        "ahead"
    } else if rel > 0.0 {
        "left"
    } else {
        "right"
    };
    items.swap(0, rng.gen_range(0..n));
    let input = json!({
        "agent": {"x": (ax * 10.0).round() / 10.0, "y": (ay * 10.0).round() / 10.0, "heading": heading.round()},
        "items": items,
    });
    (input, label)
}

#[allow(dead_code)]
pub fn dataset(n: usize, seed: u64) -> Vec<(Value, &'static str)> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n).map(|_| example(&mut rng)).collect()
}
