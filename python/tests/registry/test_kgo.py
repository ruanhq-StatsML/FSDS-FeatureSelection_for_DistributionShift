"""KGO scalar adapter checks."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from timeseries_config import _KGO, TS_MODEL_REGISTRY, train


def test_kgo_transport():
    torch.manual_seed(5)
    flow = _KGO((7, 3), 4, 1, .1).flow.double()
    with torch.no_grad():
        flow.b.fill_(.25)
        z = torch.randn(2, 3, 4, dtype=torch.float64)
        dt = torch.tensor([[0., .22, 1.], [.51, .79, .8]], dtype=z.dtype)
        scaled = (dt * 31).round() / 31
        expected = torch.stack([
            v @ torch.matrix_exp(t * flow.A) + t * flow.b
            for v, t in zip(z.flatten(0, 1), scaled.flatten())
        ]).reshape_as(z)
        torch.testing.assert_close(flow._transport(z, dt), expected)
        torch.testing.assert_close(flow._transport(z, None), z @ torch.matrix_exp(flow.A) + flow.b)


def test_kgo_training_does_not_feed_labels_to_point_forecasts():
    torch.manual_seed(5)
    model = _KGO((7, 3), 8, 2, .1, patch_len=3)
    x, y = torch.randn(4, 7, 3), torch.randn(4)
    torch.manual_seed(6)
    pred, aux = model.training_terms(x, y)
    torch.manual_seed(6)
    changed, _ = model.training_terms(x, y + 12)
    torch.testing.assert_close(pred, changed)
    ((pred - y).square().mean() + .1 * aux).backward()
    for p in (model.kope.K, model.flow.A, model.gate.temperature):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    model.eval()
    with torch.inference_mode():
        torch.testing.assert_close(model(x), model(x))
        torch.testing.assert_close(model(x[:1]), model(x)[:1], rtol=1e-5, atol=1e-5)


def test_kgo_zero_target():
    model = _KGO((1, 1), 4, 1, .0)
    pred, aux = model.training_terms(torch.ones(2, 1, 1), torch.zeros(2))
    assert pred.shape == (2,) and torch.isfinite(pred).all() and torch.isfinite(aux)


def test_kgo_train():
    x = np.random.default_rng(6).normal(size=(16, 11, 3)).astype("float32")
    y = np.exp(.1 * x[:12, -1, 1])
    state, pred = train("kgo", x[:12], y, x[12:], epochs=1, width=8, heads=2,
                        loss="rmspe", batch_size=6, patch_len=3, n_layers=2,
                        adapter_size=6, activation="silu")
    assert pred.shape == (4,) and np.isfinite(pred).all() and (pred > 0).all()
    model = state["model"]
    assert model.patch_len == 3 and model.encoder.num_layers == 2
    assert isinstance(model.det[1], torch.nn.SiLU)
    np.testing.assert_allclose(pred, TS_MODEL_REGISTRY["kgo"]["predict"](state, x[12:]))


@pytest.mark.parametrize("p", [0, -1, 9, True, 2.5])
def test_kgo_invalid_patch(p):
    with pytest.raises(ValueError, match="patch_len"):
        _KGO((8, 3), 8, 1, 0., p)
