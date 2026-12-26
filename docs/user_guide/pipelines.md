# Pipelines

A pipeline is an ordered sequence of one or more transformers followed by zero
or one terminal anomaly model. `|` composes aberrant transformers left to right.

## Execution backend

`Pipeline(first, second, backend="auto")` uses the matching Rust extension
when installed. Set `backend="python"` for Python execution or `"rust"` to
require the extension. An existing transformer pipeline keeps this choice
when extended with `|`. Set each component’s backend separately. A pipeline
leaves the supplied stages and their learned state intact.

The Rust implementation calls each stage in order. Python owns the
transaction stack so a rejected downstream update can still unwind earlier
stages. Use `python benchmarks/tooling.py --suites pipelines` to time
execution with the same Python stages (`wrapper`) and with the backend
selected for every stage (`all`).

## Valid shapes

| Shape | Available operation |
| --- | --- |
| `transformer` | `learn_one`, `transform_one` |
| `transformer | transformer | ...` | `learn_one`, `transform_one` |
| `transformer | ... | model` | `learn_one`, `score_one` |

A model is terminal. Appending a transformer or another model after it raises
`IncompatibleComponentError`. Transformer pipelines expose no `score_one`; model pipelines expose no
`transform_one`. Runtime protocol checks therefore match actual capabilities.
`Pipeline(...)` returns a `TransformerPipeline` or `ModelPipeline`, both of which
remain instances of `Pipeline`. Use these concrete types for annotations.

## Learning uses post-update transforms

`Pipeline.learn_one(event)` processes each transformer stage as follows:

1. Call the transformer's `learn_one` with its current input.
2. Call `transform_one` on the same input using the updated transformer state.
3. Pass that output to the next stage.
4. After the final transform, call the terminal model's `learn_one`, if present.

This is a deliberate post-update contract. In contrast,
`Pipeline.score_one(event)` only transforms and scores; it does not call any
component's `learn_one`. It therefore evaluates against transformer and model
state learned from earlier events.

All built-in transformers restore their learned state if a later stage rejects
the event or transformation fails. For example, a model rejecting an unexpected
feature count does not leave its upstream scaler trained on that rejected event.
Terminal models can participate in the same transaction contract.

Custom learners can provide a `learning_transaction(event)` context manager to
participate in this rollback contract, as described by
`TransactionalLearnerProtocol`. `TransactionalTransformerProtocol` remains its
transformer specialization. Both linear and graph pipelines open the context
before learning and keep it open through the terminal model's update.
The context keeps state on success and
restores its snapshot when an exception leaves it. Snapshot only the state that
learning this event can change to keep sparse updates efficient. Custom components without
this optional method retain the normal sequential learning contract; external
side effects are the component's responsibility.

Cancellation such as `KeyboardInterrupt` also unwinds the contexts and propagates
to the caller. A graph disables further execution after a failure that touches a
nontransactional learner or whose rollback fails, because its state is uncertain.
A graph whose transactional learners all roll back remains usable. Linear
pipelines retain their eager learning and exception propagation behavior.

!!! important "Prequential order"

    When an evaluated event must not influence its own representation or
    reference model, call `pipeline.score_one(event)` before
    `pipeline.learn_one(event)`.

## A model-ending pipeline

The first event is used only to establish scaler and model state. Every later
event is scored before it is learned.

```python
from aberrant.model.forest import OnlineIsolationForest
from aberrant.transform import StandardScaler
from aberrant.transform import RandomProjection

pipeline = (
    StandardScaler()
    | RandomProjection(n_components=2, seed=17)
    | OnlineIsolationForest(
        n_trees=10,
        window_size=64,
        seed=17,
    )
)

events = [
    {"a": 0.0, "b": 0.1, "c": -0.1},
    {"a": 0.2, "b": 0.0, "c": 0.1},
    {"a": -0.1, "b": 0.2, "c": 0.0},
    {"a": 5.0, "b": 5.0, "c": 5.0},
]

for index, event in enumerate(events):
    if index > 0:
        print(f"event={index}, score={pipeline.score_one(event):.3f}")
    pipeline.learn_one(event)
```

## A transformer-ending pipeline

The same composition mechanism can expose transformed features without a
model:

```python
from aberrant.transform import StandardScaler
from aberrant.transform import RandomProjection

transformer = StandardScaler() | RandomProjection(
    n_components=2,
    features=["x", "y", "z"],
    seed=23,
)

for event in [
    {"x": 1.0, "y": 0.0, "z": 0.0},
    {"x": 0.0, "y": 1.0, "z": 0.0},
    {"x": 0.0, "y": 0.0, "z": 1.0},
]:
    transformer.learn_one(event)

print(transformer.transform_one({"x": 1.0, "y": 1.0, "z": 1.0}))
```

## Custom structural components

Pipeline compatibility is structural. A custom component does not have to
inherit `BaseTransformer` or `BaseModel`; it must satisfy exactly one of these
runtime-checkable protocols:

- `TransformerProtocol`: a `readiness` property and callable `learn_one` and
  `transform_one` methods;
- `ModelProtocol`: a `readiness` property and callable `learn_one` and
  `score_one` methods.

An object implementing both shapes is ambiguous and rejected. Plain structural
objects do not inherit the `|` operator, so construct `Pipeline` explicitly:

```python
from aberrant.base import Pipeline, Readiness


class SelectCoordinates:
    readiness = Readiness(True)

    def learn_one(self, x: dict[str, float]) -> None:
        return None

    def transform_one(self, x: dict[str, float]) -> dict[str, float]:
        return {"x": float(x["x"]), "y": float(x["y"])}


class L1Magnitude:
    readiness = Readiness(True)

    def learn_one(self, x: dict[str, float]) -> None:
        return None

    def score_one(self, x: dict[str, float]) -> float:
        return abs(x["x"]) + abs(x["y"])


detector = Pipeline(SelectCoordinates(), L1Magnitude())
event = {"x": -2.0, "y": 3.0, "ignored": 99.0}

assert detector.score_one(event) == 5.0
detector.learn_one(event)
print(detector)
```

Subclass `BaseTransformer` when a custom transformer should inherit `|`.
Subclassing remains optional for explicitly constructed pipelines.

## Keep score policy outside the pipeline

For branching, explicit merging and staged transformer initialization, use the
standalone [numeric graph API](graph_pipelines.md). Its readiness-aware learning
is additive; linear pipelines retain the behaviour described above.

A pipeline ends in a model and returns its score. The alarm threshold stays
outside: pass each score to a [`ScoreCalibrator`](calibration.md) and update it
in the order you intend. This keeps model learning separate from alarm-policy
changes and makes it explicit which scores the threshold learns from.

See [Base API](../api/base.md) for the protocols, overloads, and pipeline
exceptions.
