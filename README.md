# reflex

reflex learns a decision from examples of raw JSON, with no feature engineering, and decides
in well under a millisecond on one CPU core.

```bash
reflex train --data examples.jsonl --out bot.reflex
echo '{"agent": {"x": 0, "y": 0, "heading": 0}, "items": [{"kind": "food", "x": 10, "y": 1}]}' \
  | reflex decide bot.reflex
```

```json
{"label":"ahead","p":{"ahead":0.988,"left":0.007,"right":0.005}}
```

You give it inputs as they come (a game state, an event with its context, a request) and the
decision taken for each. reflex finds the structure itself: each object and each array element
becomes a token, the entities that occur once per input become references for the others, and a
small transformer reads the set of tokens. The model is one file of a few hundred kilobytes.

## When to use it

- The input is structured JSON whose shape varies: a variable number of entities, optional
  fields, nested objects.
- You have tens of thousands of labeled decisions or more, from logs, a scripted expert, or a
  slower model you want to replace.
- Decisions must be fast and cheap: CPU only, sub-millisecond, no service to call.

When it is not the right tool:

- With a few thousand examples and someone who knows which features matter, gradient boosting
  on hand-made features is more accurate and simpler.
- For free text, use a text model.

## In numbers

On ViZDoom game states (one decision per frame, 3 actions, 2 to 66 entities per state), with
100,000 examples, measured in the research prototype:

| | `health_gathering` | `defend_the_center` |
|---|---|---|
| reflex, raw JSON | 96.3 % | 94.5 % |
| LightGBM, JSON flattened automatically | 51.7 % | 80.1 % |
| LightGBM, hand-made features | 97.1 % | 99.9 % |

reflex is the only approach tested that learns both scenarios from the raw state; it plays the
`health_gathering` level as well as the expert it imitates. It needs about 20,000 examples to
start learning that level, where hand-made features need 1,000. A decision takes 0.2 to 1 ms on
one core, depending on the number of entities.

## Getting started

```bash
cargo install --git https://github.com/scottbass3/reflex reflex-cli
```

Then follow [docs/getting-started.md](docs/getting-started.md): generate a synthetic dataset,
train, evaluate, inspect and decide, in two minutes.

## Documentation

- [Getting started](docs/getting-started.md)
- [Data format](docs/data-format.md)
- [Concepts](docs/concepts.md): tokens, anchors, pair relations, calibration
- [Design](docs/design.md): goals, interfaces, what comes next

## Status

Early: version 0.1 is being built. The file format and the API may still change. Not yet on
crates.io.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion
in reflex by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without
any additional terms or conditions.
