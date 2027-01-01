"""Checks for the CPformer scalar forecasting adapter."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from timeseries_config import TS_MODEL_REGISTRY, _CPformer, train


def test_cpformer_mask():
    model = _CPformer((19, 2), 8, 2, 1, 0, patch_sizes=[2, 5])
    assert model.counts == (10, 4)
    mask = model.attention_mask
    assert torch.equal(mask, mask.T)
    assert not mask.diag().any()
    assert not mask[0, 1] and not mask[0, 8]
    assert mask[0, 2] and mask[0, 7] and mask[0, 9]
    # [4,6) straddles the boundary at t=5. [10,12) only touches [5,10).
    assert not mask[2, 10] and not mask[2, 11]
    assert mask[5, 11] and not mask[5, 12]
    assert not mask[9, 13]  # Final incomplete patches still overlap.


@pytest.mark.parametrize("length", [1, 2, 10])
def test_cpformer_short_history(length):
    model = _CPformer((length, 3), 8, 2, 1, 0).eval()
    with torch.no_grad():
        x = torch.ones(1, length, 3)
        pred = model(x)
        assert pred.shape == (1,) and torch.isfinite(pred).all()
        batch = torch.cat([x, x * 1000], dim=0)
        torch.testing.assert_close(pred, model(batch)[:1], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("sizes", [[], [2, 2], [0], [11], [2.5], [True], 4])
def test_cpformer_bad_scales(sizes):
    with pytest.raises(ValueError, match="patch_sizes"):
        _CPformer((10, 3), 8, 2, 1, 0, patch_sizes=sizes)


def test_cpformer_train():
    x = np.random.default_rng(4).normal(size=(16, 11, 3)).astype("float32")
    y = x[:12, -1, 0] + x[:12, -2, 2]
    state, pred = train("cpformer", x[:12], y, x[12:], epochs=1, batch_size=4,
                        patch_sizes=[2, 5], width=8, heads=2, n_layers=2,
                        adapter_size=6, activation="silu")
    assert pred.shape == (4,) and np.isfinite(pred).all()
    model = state["model"]
    assert model.patch_sizes == (2, 5)
    assert len(model.blocks) == 2 and isinstance(model.readout[1], torch.nn.SiLU)
    np.testing.assert_allclose(pred, TS_MODEL_REGISTRY["cpformer"]["predict"](state, x[12:]))
