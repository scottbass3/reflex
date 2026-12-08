# reflex: design proposal

Status: accepted on 8 December 2026, being implemented (see "Done in 0.1" below). It turns the `brut` prototype (research
repository `decisional-transformer-test`, not published yet) into a usable, published tool.

## What reflex is

reflex learns a decision from examples of raw JSON, with no feature engineering, and answers in
well under a millisecond on one CPU core.

```bash
reflex train --data examples.jsonl --out bot.reflex
echo '{"player": {"x": 608, "y": 608, "angle": 0}, "objects": [...]}' | reflex decide bot.reflex
```

```json
{"label": "turn_left", "p": {"turn_left": 0.91, "turn_right": 0.06, "forward": 0.03}}
```

Each object, array element and group of root scalars becomes one token; a transformer reads the
set of tokens. The model finds on its own the entities that occur once per input (anchors, such
as the player) and the fields that entities share (`x`, `angle`, `name`), and gives the
attention their differences and equalities. A model is a single file of about 0.5 MB.

What the prototype measured, and what users should be told plainly:

- on raw JSON it learns what gradient boosting on auto-flattened features cannot
  (96 % vs 52 % on ViZDoom `health_gathering` at 100k examples);
- it needs tens of thousands of examples; with a few thousand, hand-made features plus gradient
  boosting, or a pretrained text model, win;
- training takes minutes to hours on CPU.

## Users and use cases

- **Game bots and simulations**: the state is already JSON (entities, positions); behavior
  cloning from logs or a scripted expert.
- **Event and log decisions**: an HTTP request with its recent history, a transaction with its
  context; route, flag, block. The structure varies from one input to the next.
- **Distilling an expensive decision** (an LLM, a slow rule engine) into a sub-millisecond model,
  once enough labeled decisions exist.

Out of scope for now: free text (use a text model), images, generation, GPU training.

## Interfaces

Three ways in, all on the same core: a CLI, a Rust library, an HTTP server.

### Data format

JSON Lines, one example per line:

```json
{"input": {"player": {...}, "objects": [...]}, "label": "turn_left", "group": "episode-17"}
```

| Field | Required | Meaning |
|---|---|---|
| `input` | yes | any JSON object |
| `label` | yes | the decision, a string |
| `group` | no | examples sharing a group stay on the same side of the train/validation split (episodes, users, sessions), to avoid leakage |
| `weight` | no | example weight, default 1 |

Version 0.1 learns one categorical decision per model. The format leaves room for several
named outputs later (`"labels": {"action": "...", "risk": "..."}`), like indecis's questions.

### CLI

| Command | Does |
|---|---|
| `reflex train --data d.jsonl --out m.reflex` | infers the schema, trains with early stopping, calibrates, writes one file |
| `reflex eval m.reflex --data test.jsonl` | accuracy, macro-F1, confusion matrix, calibration error |
| `reflex decide m.reflex [--input f.jsonl]` | one decision per input line on stdout (stdin by default) |
| `reflex serve m.reflex --addr 127.0.0.1:8080` | HTTP server (below) |
| `reflex inspect m.reflex` | schema found: slots, fields, anchors, comparable fields, labels, size, training report |
| `reflex check m.reflex --data new.jsonl` | drift: unknown fields, unseen strings, values out of the training range |

`train` has a small set of options (`--budget` in minutes, `--threads`, `--seed`,
`--validation 0.1`) and presets (`--preset fast|default|small-data`) instead of exposing every
knob of the prototype. Advanced flags stay available under `--advanced`-style long names.

### Rust library

```rust
let model = reflex::Model::load("bot.reflex")?;
let d = model.decide(&serde_json::json!({"player": {...}, "objects": [...]}))?;
println!("{} {:.2}", d.label, d.p(&d.label));

let report = reflex::Trainer::new(reflex::TrainConfig::default())
    .fit(reflex::Dataset::from_jsonl("examples.jsonl")?)?
    .save("bot.reflex")?;
```

`Model` is `Send + Sync`, decides one input or a batch, and does not depend on the training code.

### HTTP server

| Path | Use |
|---|---|
| `POST /v1/decide` | `{"input": {...}}` → `{"label", "p", "micros"}`; also accepts an array of inputs |
| `GET /v1/model` | what `inspect` prints, as JSON |
| `GET /healthz` | liveness |

Optional bearer token, several models by name (`--model bot=bot.reflex`). A route compatible
with the TypeSafe / OpenRouter decision API (the one `indecis-serve` exposes) is worth adding
once the core is stable: the same clients could then call either.

## Model file

One file, `*.reflex`: safetensors weights, with the schema, the configuration, the label names,
the calibration temperature, the training report and the format version in the safetensors
metadata header. One file is easier to ship, version and mount than a directory. `reflex
inspect` reads the header without loading the weights.

## Code layout

```
reflex/
  Cargo.toml              workspace
  crates/
    reflex/               library: schema, tokens, model, inference; training behind the
                          "train" feature
    reflex-cli/           binary `reflex`: clap, the server behind the "serve" feature
  docs/                   English documentation
  examples/               small datasets and Rust examples that run in seconds
  benches/                latency benchmarks
```

Inside the library:

| Module | Content | Origin in the prototype |
|---|---|---|
| `schema` | JSON → tokens, inference of slots, fields, anchors, comparable fields, normalization | `schema.rs` |
| `batch` | sparse per-slot fields, pair features, padding | `model.rs` (`Batch`) |
| `model` | PLR numeric embeddings, token MLP, relation-aware attention, head | `model.rs` |
| `train` | data-parallel micro-batches, AdamW, schedule, early stopping, calibration | `main.rs` |
| `file` | `.reflex` read and write, format version | new |
| `decide` | public inference API | `main.rs` (`serve`) |

## Choices to keep or revisit

- **candle for the tensors.** It works and keeps the binary self-contained, but its elementwise
  CPU ops run on one thread, hence the data-parallel training. Keep it for 0.1; revisit (burn, or
  a hand-written forward pass for inference only) if training speed becomes the bottleneck.
- **Deterministic training.** The prototype cannot seed candle's CPU initializer; reflex should
  initialize weights with its own seeded generator so that `--seed` reproduces a model.
- **Calibration.** Temperature scaling on the validation split, so that `p` can drive thresholds.
- **Defaults from the experiments.** Anchors on, token MLP on, pair relations on if they win the
  small-data tests under way, regularization chosen by the `small-data` preset.

## Quality and release

- CI on GitHub Actions: `cargo fmt --check`, `clippy -D warnings`, tests on Linux, Windows,
  macOS; a small end-to-end test (train on a synthetic dataset in seconds, check accuracy).
- Tests carried over from the prototype's behavior: schema inference on edge cases (empty
  arrays, nested arrays, mixed types), round trip of the model file, same decisions before and
  after save/load.
- Releases with prebuilt binaries for Linux, Windows and macOS (cargo-dist), crates on
  crates.io, a container image for the server.
- Documentation in English: README (pitch, 5-minute start, honest numbers), then
  `docs/getting-started.md`, `data-format.md`, `concepts.md` (tokens, anchors, relations),
  `training.md`, `serving.md`, `benchmarks.md` (ViZDoom results, link to the research
  repository).

## Open questions

1. Crate name: `reflex` is taken on crates.io (a lexer). The repository can stay `reflex`;
   the crates need another name (`reflex-decide`, `reflexml`, ...).
2. License: settled on 8 December 2026, `MIT OR Apache-2.0` (the Rust norm).
3. Scope of 0.1: one categorical decision only, or several named outputs from the start.
4. Python bindings (PyO3): most people who would train such a model work in Python. Now or
   after 0.1.
5. Where the ViZDoom benchmark lives: in this repository as an example, or only in the research
   repository, linked from the docs.

## Done in 0.1 so far

- Workspace with `reflex-core` (library) and `reflex-cli` (binary `reflex`), licensed
  `MIT OR Apache-2.0`, both `publish = false` until the crate name is settled.
- Schema inference, anchors, pair relations, network, data-parallel training with a seeded
  generator (reproducible), group-aware validation split, temperature calibration.
- One-file model format (`reflex/1`), `Model::load/save/decide/decide_batch/evaluate`,
  `read_info`.
- CLI: `train`, `decide`, `eval`, `inspect`. Not yet: `serve`, `check`.
- Tests: schema edge cases, train/save/load round trip, reproducibility, invalid data.
- Defaults chosen meanwhile: one categorical decision per model; Python bindings after 0.1; the
  ViZDoom benchmark stays in the research repository.
