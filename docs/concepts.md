# Concepts

## Tokens

reflex reads an input as a set of tokens, one per entity:

| In the input | Token | Slot |
|---|---|---|
| a key whose value is an object (`"player": {...}`) | one token | `player` |
| a key whose value is an array (`"objects": [...]`) | one token per element | `objects[]` |
| the scalars at the root (`"tick": 7`) | one token for all of them | `$` |

Inside a token, nested values become fields named by their path (`objects[].pos.x`). Numbers
and booleans are numeric fields; strings are categorical fields.

A token's vector is the sum of an embedding of its slot, of each numeric field (a periodic
embedding: sines and cosines at learned frequencies, then a small layer), and of each
categorical field. A residual MLP then lets the fields of a token combine.

Array order is not used: `[a, b]` and `[b, a]` give the same decision. Neither is the number of
entities fixed: the transformer reads sets of any size, with a CLS token whose final state gives
the decision.

## Anchors

A slot that occurs at most once in every training input (`player`, the root `$`) is an anchor:
the reference the other entities are seen from. For each field another token shares by name
with an anchor, reflex adds the difference and the anchor's value (numbers), or whether they are
equal (strings). An item's `x` gets `x - player.x`.

This is how a model learns "where is the item relative to me" without being told what a player
or a position is. Turn it off with `--no-anchors` (`TrainConfig::anchors`).

## Pair relations

Anchors relate every entity to the reference. Pair relations relate every entity to every
other: for each pair of tokens, the scaled differences of the numeric fields they share by name,
and whether their shared strings are equal. A small network encodes them; each attention layer
uses the result as a bias on how much token i looks at token j, and as part of what i reads from
j (relation-aware attention).

Comparable fields are found in the data: a field name that occurs in two tokens or more of one
input. They help decisions that compare entities with each other, at the cost of training about
2.5 times slower. Off by default: `--pair-relations` (`TrainConfig::pair_relations`).

## Training

- **Validation split**: 10 % of the examples, or of the groups when examples have a `group`.
- **Early stopping**: evaluation every epoch (100 to 1,000 steps); training stops after 10
  evaluations without improvement and keeps the best weights.
- **Data parallelism**: each step splits the batch over the threads and sums the gradients in a
  fixed order. The same data, seed and thread count give the same model.
- **Presets**: `default`; `fast` (a smaller network, for quick tries); `small-data` (lower
  frequencies, dropout, input noise and stronger weight decay, which helped with 5,000 examples
  on one task of the research benchmark and hurt on another).

## Calibration

After training, reflex fits a softmax temperature on the validation split so that a probability
of 0.8 is right about 80 % of the time. `reflex eval` reports the expected calibration error.

## The model file

One safetensors file: the weights as tensors, and the schema (slots, fields, normalization,
vocabularies, anchors, comparable fields) and model information (labels, network, temperature,
training report) as JSON in its metadata header. `reflex inspect` reads the header only.
