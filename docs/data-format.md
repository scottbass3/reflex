# Data format

## Training and evaluation data

JSON Lines: one example per line, blank lines ignored.

```json
{"input": {"player": {"x": 608, "y": 608, "angle": 0}, "objects": [{"name": "Medikit", "x": 1055.4, "y": 505.2}]}, "label": "turn_left", "group": "episode-17"}
```

| Field | Required | Meaning |
|---|---|---|
| `input` | yes | any JSON value, usually an object |
| `label` | yes | the decision: a string, or a number or boolean read as text |
| `group` | no | examples with the same group stay on the same side of the train/validation split |
| `weight` | no | non-negative weight in the training loss, default 1 |

Use `group` whenever examples are correlated: frames of one episode, requests of one session,
events of one user. Without it, the validation split is drawn example by example, and the
validation accuracy measures partly how well the model remembers neighbors of the training
examples.

## Inputs

`reflex decide` reads one JSON input per line, without the `input` wrapper. The Rust API takes a
`serde_json::Value`.

Inputs do not have to share a fixed shape:

- arrays may have any length, including zero; their order is ignored;
- fields may be missing; `null` is the same as missing;
- a field or an entity never seen in training is ignored;
- a string never seen in training gets its field's "unknown" value.

A field keeps the type it had first in training: if `level` is first seen as a string, later
numbers in `level` are ignored. Keep a field's type stable.

## Outputs

```json
{"label": "turn_left", "p": {"forward": 0.03, "turn_left": 0.91, "turn_right": 0.06}}
```

`p` holds a calibrated probability per label, so a threshold on it can decide when to fall back
to another system.
