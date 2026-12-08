# Getting started

This walkthrough trains a model on a synthetic task, then evaluates, inspects and uses it. It
takes about two minutes on a laptop.

## 1. Install

From a clone of the repository:

```bash
cargo build --release
# the binary is target/release/reflex
```

## 2. Get data

The task: an agent and two to six items, food or rocks, at random positions. The decision is
where the nearest food is: `left`, `right`, or `ahead` of the agent's heading.

```bash
cargo run --release --example nearest -p reflex-core -- 20000 train.jsonl 1
cargo run --release --example nearest -p reflex-core -- 2000 test.jsonl 2
head -1 train.jsonl
```

```json
{"input":{"agent":{"heading":154.0,"x":47.4,"y":19.1},"items":[{"kind":"rock","x":2.0,"y":-11.5},{"kind":"food","x":46.3,"y":-11.1},{"kind":"food","x":-43.8,"y":43.6}]},"label":"left"}
```

Nothing tells reflex what `agent`, `heading` or `kind` mean, or that distances and angles
matter.

## 3. Train

```bash
reflex train --data train.jsonl --out nearest.reflex --preset fast
```

```text
20000 examples, 3 labels: ahead, left, right
step    100/5000  loss 1.0218  val accuracy 0.4450  best 0.4450  2 s
...
nearest.reflex: validation accuracy 0.9390 (step 2500 of 3500), 31379 parameters, 130 kB, 75 s
```

reflex keeps 10 % of the examples for validation, stops when the validation accuracy no
longer improves, keeps the best weights, and calibrates the probabilities. Training is
reproducible: the same data, seed and number of threads give the same model.

## 4. Evaluate

```bash
reflex eval nearest.reflex --data test.jsonl
```

```text
examples        2000
accuracy        0.9350
macro-F1        0.9084
calibration     0.0123 (expected calibration error)

confusion (rows: true, columns: predicted)
         ahead    left   right
ahead      186      20      25
left        16     797      26
right       16      27     887
```

## 5. Inspect

```bash
reflex inspect nearest.reflex
```

```text
labels          ahead, left, right
entities        agent, items[]
anchors         agent
numeric fields  5 (4 more relative to the anchors)
...
```

`agent` occurs once per input: reflex made it an anchor, and gave each item its position
relative to the agent. See [concepts](concepts.md).

## 6. Decide

One JSON input per line, on stdin or from a file. The first decision of a process is the
slowest; the next ones take about 150 µs here.

```bash
echo '{"agent": {"x": 0, "y": 0, "heading": 0}, "items": [{"kind": "food", "x": 10, "y": 1}]}' \
  | reflex decide nearest.reflex --timing
```

```json
{"label":"ahead","micros":458,"p":{"ahead":0.9881536364555359,"left":0.006817206274718046,"right":0.00502926018089056}}
```

From Rust:

```rust
let model = reflex_core::Model::load("nearest.reflex")?;
let d = model.decide(&serde_json::json!({"agent": {"x": 0, "y": 0, "heading": 0}, "items": []}))?;
```

## With your own data

Write one JSON line per decision, `{"input": ..., "label": ...}`, see
[data-format.md](data-format.md). If consecutive examples are correlated (frames of one game,
requests of one session), give them a `group`, so that validation measures generalization to
new groups instead of memory of the training ones.
