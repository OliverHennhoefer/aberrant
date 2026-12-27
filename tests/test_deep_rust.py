"""Stateful reconstruction replay, including every initialization stream."""

import pickle

import numpy as np
import pytest

from aberrant._utils import backend
from aberrant.model import deep
from aberrant.model.deep import OnlineAutoencoderEnsemble


def _check_parameters(a, b):
    assert a.rng.key == b.rng.key and a.rng.state == b.rng.state
    for name in ("w1", "b1", "w2", "b2"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


def _kitnet_state(reference, model):
    assert reference.phase == model.phase
    assert reference.readiness == model.readiness
    assert reference.rng.key == model.rng.key
    assert reference.rng.state == model.rng.state
    assert model.rng.active_backend == model.active_backend
    for group, other in zip(
        reference._feature_groups, model._feature_groups, strict=True
    ):
        np.testing.assert_array_equal(group, other)
    for name in ("_sum", "_sum_sq", "_sum_cross"):
        np.testing.assert_array_equal(getattr(reference, name), getattr(model, name))
    for a, b in zip(reference._ensemble, model._ensemble, strict=True):
        _check_parameters(a, b)
        assert b.rng.active_backend == model.active_backend
    if reference._output_ae is not None:
        _check_parameters(reference._output_ae, model._output_ae)
        assert model._output_ae.rng.active_backend == model.active_backend


@pytest.mark.parametrize(("width", "limit"), [(1, 1), (5, 2), (19, 9), (56, 12)])
@pytest.mark.parametrize(("warm_up", "adaptive"), [(0, True), (17, False), (8, True)])
def test_kitnet_matches_all_phases_and_seeded_child_generators(
    width, limit, warm_up, adaptive, monkeypatch
):
    pytest.importorskip("aberrant_rs")
    params = {
        "feature_map_warm_up": 14,
        "detector_warm_up": warm_up,
        "max_ae_size": limit,
        "seed": 2**64 - 1,
        "learning_rate": 0.008,
        "adaptive_after_warm_up": adaptive,
    }
    reference = OnlineAutoencoderEnsemble(**params, backend="python")
    native = OnlineAutoencoderEnsemble(**params)
    assert native.active_backend == "rust"
    rows = np.random.default_rng(42).normal(size=(80, width))
    rows[:, 0] = 0.5
    if width > 3:
        rows[:, 2] = rows[:, 1]
        rows[:, 3] = -rows[:, 1]
    for i, row in enumerate(rows):
        if i in (5, 22, 47):
            # Repeat the transition from a NumPy-only environment in each phase.
            with monkeypatch.context() as patch:
                patch.setattr(backend, "rust_module", lambda: None)
                pure = pickle.loads(pickle.dumps(native))
                assert pure.active_backend == "python"
                _kitnet_state(reference, pure)
                checkpoint = pickle.dumps(pure)
            native = pickle.loads(checkpoint)
            assert native.active_backend == "rust"
        event = {str(j): v for j, v in enumerate(row.tolist())}
        if i % 2:
            event = dict(reversed(event.items()))
        assert native.score_one(event) == reference.score_one(event)
        reference.learn_one(event)
        native.learn_one(event)
        _kitnet_state(reference, native)
    native.reset()
    assert native.rng.state == reference.clone().rng.state


def test_kitnet_without_extension(monkeypatch):
    monkeypatch.setattr(backend, "rust_module", lambda: None)
    detector = OnlineAutoencoderEnsemble(
        feature_map_warm_up=1, detector_warm_up=0, seed=5
    )
    detector.learn_one({"x": 0.1})
    assert detector.active_backend == detector._output_ae.rng.active_backend == "python"
    with pytest.raises(ImportError):
        OnlineAutoencoderEnsemble(backend="rust")


def test_kitnet_failed_step_keeps_existing_parameters():
    pytest.importorskip("aberrant_rs")
    native = OnlineAutoencoderEnsemble(
        feature_map_warm_up=1,
        detector_warm_up=0,
        seed=0,
        adaptive_after_warm_up=True,
        max_ae_size=1,
        backend="rust",
    )
    native.learn_one({"x": 0.0, "y": 0.0})
    before = pickle.dumps(native)
    with np.errstate(over="ignore", invalid="ignore"), pytest.raises(OverflowError):
        native.learn_one({"x": 0.2, "y": 1.7e308})
    assert pickle.dumps(native) == before


@pytest.mark.parametrize("loss", ["MSELoss", "L1Loss", "SmoothL1Loss", "HuberLoss"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_torch_loss_gradients_weights_and_generator_state(loss, dtype):
    pytest.importorskip("aberrant_rs")
    torch = pytest.importorskip("torch")

    def make(impl):
        net = deep.VanillaAutoencoder(input_size=5, seed=32).to(
            dtype=getattr(torch, dtype)
        )
        return deep.Autoencoder(
            model=net,
            optimizer=torch.optim.Adam(net.parameters(), lr=0.01),
            criterion=getattr(torch.nn, loss)(),
            backend=impl,
        )

    state = torch.random.get_rng_state().clone()
    reference, native = make("python"), make("rust")
    assert native.active_backend == "rust"
    storage = native.x_tensor
    for row in np.random.default_rng(42).normal(size=(24, 5)):
        event = {str(i): v for i, v in enumerate(row.tolist())}
        assert native.score_one(event) == reference.score_one(event)
        reference.learn_one(event)
        native.learn_one(event)
        assert torch.equal(reference.x_tensor, native.x_tensor)
        assert native.x_tensor is storage
        for a, b in zip(
            reference.model.parameters(), native.model.parameters(), strict=True
        ):
            assert torch.equal(a, b)
            assert torch.equal(a.grad, b.grad)
    assert torch.equal(state, torch.random.get_rng_state())
    resumed = pickle.loads(pickle.dumps(native))
    assert reference.score_one(event) == resumed.score_one(event)


def test_torch_detects_nonfinite_gradients_before_the_optimizer():
    pytest.importorskip("aberrant_rs")
    torch = pytest.importorskip("torch")

    net = deep.VanillaAutoencoder(input_size=3, seed=1)
    model = deep.Autoencoder(
        model=net,
        optimizer=torch.optim.SGD(net.parameters(), lr=0.1),
        criterion=torch.nn.MSELoss(),
        backend="rust",
    )
    originals = [p.detach().clone() for p in net.parameters()]
    handle = next(net.parameters()).register_hook(
        lambda g: torch.full_like(g, float("nan"))
    )
    try:
        with pytest.raises(OverflowError, match="gradient"):
            model.learn_one({"x": 0.1, "y": 0.2, "z": 0.3})
    finally:
        handle.remove()
    assert model._schema.names is None
    for a, b in zip(net.parameters(), originals, strict=True):
        assert torch.equal(a, b) and a.grad is None


def test_noncontiguous_gradients_and_float32_range():
    rs = pytest.importorskip("aberrant_rs")
    values = np.arange(20, dtype=np.float32).reshape(4, 5).T
    values[0, 2] = np.inf
    assert not rs.tensor_finite_f32(values)
    assert rs.tensor_finite_f32(values[1:])
    assert not rs.tensor_finite_f64(values.astype(np.float64))
    out = np.full(2, -1, dtype=np.float32)
    with pytest.raises(OverflowError):
        rs.tensor_input_f32(np.asarray([1.0, 1e280]), out)
    np.testing.assert_array_equal(out, [-1.0, -1.0])


def test_kitnet_legacy_checkpoint_aligns_subnetwork_backends():
    pytest.importorskip("aberrant_rs")
    model = OnlineAutoencoderEnsemble(
        max_ae_size=2,
        feature_map_warm_up=4,
        detector_warm_up=2,
        seed=5,
        backend="python",
    )
    for i in range(6):
        model.learn_one({"a": float(i), "b": float(i * 2), "c": float(i * 3)})
    state = model.__getstate__()
    state.pop("backend", None)
    restored = OnlineAutoencoderEnsemble.__new__(OnlineAutoencoderEnsemble)
    restored.__setstate__(state)
    assert restored.active_backend == "rust"
    assert restored.rng.active_backend == "rust"
    assert all(ae.rng.active_backend == "rust" for ae in restored._ensemble)
    assert restored._output_ae is not None
    assert restored._output_ae.rng.active_backend == "rust"


def test_autoencoder_large_tensor_finite_check_uses_torch_path():
    pytest.importorskip("aberrant_rs")
    torch = pytest.importorskip("torch")
    net = deep.VanillaAutoencoder(input_size=2, seed=1)
    model = deep.Autoencoder(
        model=net,
        optimizer=torch.optim.SGD(net.parameters(), lr=0.01),
        criterion=torch.nn.MSELoss(),
        backend="rust",
    )
    large = torch.ones(2048, dtype=torch.float32)
    assert model._finite(large)
    large[-1] = float("nan")
    assert not model._finite(large)


def test_kitnet_residual_readonly_gradient_and_error_messages():
    rs = pytest.importorskip("aberrant_rs")
    error = np.array([2.0, -4.0], dtype=np.float64)
    gradient = np.zeros(2, dtype=np.float64)
    gradient.setflags(write=False)
    with pytest.raises(ValueError, match="incompatible array shapes"):
        rs.kitnet_residual(error, gradient)
    np.testing.assert_array_equal(error, [2.0, -4.0])
    with pytest.raises(ValueError, match="incompatible autoencoder dimensions"):
        rs.kitnet_residual(np.zeros(0, dtype=np.float64), None)
    out = np.full(2, -1.0, dtype=np.float32)
    with pytest.raises(
        OverflowError, match="Input exceeds the autoencoder tensor's numeric range"
    ):
        rs.tensor_input_f32(np.asarray([1.0, 1e280]), out)
