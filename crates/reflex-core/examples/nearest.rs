//! Writes the synthetic "nearest food" dataset used in the README:
//!   cargo run --example nearest -- 20000 train.jsonl
use std::io::Write;

#[path = "../tests/common/nearest.rs"]
mod nearest;

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(20_000);
    let out = args.get(2).map(String::as_str).unwrap_or("nearest.jsonl");
    let seed: u64 = args.get(3).and_then(|a| a.parse().ok()).unwrap_or(1);
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    for (input, label) in nearest::dataset(n, seed) {
        writeln!(f, "{}", serde_json::json!({"input": input, "label": label}))?;
    }
    eprintln!("{n} examples written to {out}");
    Ok(())
}
