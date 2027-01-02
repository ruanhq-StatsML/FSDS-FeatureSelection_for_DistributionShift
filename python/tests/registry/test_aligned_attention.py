"""Tests of key alignment, same-bar information flow and masked training."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from aligned_attention import AlignedAttention, pack_panel, train


def test_pack_unordered_sparse_keys():
    keys = pd.DataFrame({"stock_id": [107, 96, 110, 96], "time_id": [9, 4, 4, 9]},
                        index=[10, 22, 31, 89])
    stocks = [96, 107, 110]  # Deliberately nonconsecutive.
    x = np.arange(4 * 5 * 2, dtype="float32").reshape(4, 5, 2)
    active = np.ones((4, 5), bool)
    active[0, 2] = False
    p = pack_panel(x, keys, stocks=stocks, active=active)
    assert p.x.shape == (2, 5, 3, 2)
    assert p.present.sum() == 4 and p.active.sum() == 19
    assert not (p.active & ~p.present[:, None, :]).any()
    for i, row in enumerate(keys.itertuples()):
        g = list(p.times).index(row.time_id)
        s = list(p.stocks).index(row.stock_id)
        assert p.present[g, s]
        np.testing.assert_array_equal(p.x[g, :, s], x[i])
        np.testing.assert_array_equal(p.active[g, :, s], active[i])
    values = p.times[:, None] * 1000 + p.stocks[None, :]
    np.testing.assert_array_equal(p.restore(values), (keys.time_id * 1000 + keys.stock_id).to_numpy())
    with pytest.raises(ValueError):
        pack_panel(x, keys.iloc[[0, 0, 1, 2]])
    with pytest.raises(ValueError):
        pack_panel(x, keys, stocks=[96, 110])
    with pytest.raises(ValueError):
        pack_panel(x, keys, active=active[:, :-1])


@pytest.mark.parametrize("peers", [False, True])
def test_cross_section_only_sees_active_same_bar(peers):
    torch.manual_seed(8)
    model = AlignedAttention(4, 6, width=8, heads=2, cross_stock=peers).eval()
    x = torch.randn(2, 4, 3, 6, requires_grad=True)
    active = torch.ones(2, 4, 3, dtype=torch.bool)
    active[0, 1, 2] = False  # Third stock unavailable as key/value.
    z = model.cross_section(x, active)
    assert z.shape == x.shape
    grad, = torch.autograd.grad(z[0, 1, 0].square().sum(), x)
    support = grad.abs().sum(-1) > 0
    expected = torch.zeros_like(active)
    expected[0, 1, 0] = True
    expected[0, 1, 1] = peers
    assert torch.equal(support, expected)


def test_masked_bar_and_permutation():
    torch.manual_seed(42)
    model = AlignedAttention(5, 4, width=8, heads=2).eval()
    x = torch.randn(2, 5, 3, 4, requires_grad=True)
    active = torch.ones(2, 5, 3, dtype=torch.bool)
    active[0, 2] = False  # Entire market silent in one bar.
    active[1, :, 2] = False  # Absent stock.
    z = model.cross_section(x, active)
    assert torch.isfinite(z).all()
    torch.testing.assert_close(z[~active], x[~active])
    pred = model(x, active)
    assert pred.shape == (2, 3) and torch.isfinite(pred).all()
    grad, = torch.autograd.grad(pred[1, 0], x)
    assert torch.isfinite(grad).all() and not grad[0].any()
    assert not grad[1, :, 2].any()
    order = [2, 0, 1]
    torch.testing.assert_close(model(x[:, :, order], active[:, :, order]), pred[:, order],
                               atol=1e-5, rtol=1e-5)


def test_fit_missing_target_and_row_order():
    rng = np.random.default_rng(13)

    def panel(times):
        keys = pd.MultiIndex.from_product([times, [96, 107, 110]],
                                          names=["time_id", "stock_id"]).to_frame(index=False)
        x = rng.normal(size=(len(keys), 5, 4)).astype("float32")
        return x, keys

    x, keys = panel(range(6))
    y = np.exp(x[:, -1, 0] / 10)
    y[2] = np.nan  # The history is usable even if the label is unavailable.
    xv, kv = panel([6, 7])
    xt, kt = panel([8, 9])
    options = dict(val=(pack_panel(xv, kv), np.exp(xv[:, -1, 0] / 10)), width=8,
                   heads=2, batch_size=2, epochs=1, seed=33)
    _, p = train(pack_panel(x, keys), y, pack_panel(xt, kt), **options)
    order = np.array([3, 0, 4, 1, 5, 2])
    _, q = train(pack_panel(x, keys), y, pack_panel(xt[order], kt.iloc[order]), **options)
    assert p.shape == (6,) and np.isfinite(p).all()
    np.testing.assert_allclose(q, p[order], atol=1e-6, rtol=1e-5)

def test_registry_and_split_integrity():
    from timeseries_config import ModelRegistry
    from aligned_attention import register
    reg = register(ModelRegistry({}))
    keys = pd.DataFrame({"time_id": [1,1,2,2,3,3], "stock_id": [0,1]*3})
    x = np.random.default_rng(50).normal(size=(6, 4, 3))
    a, b = pack_panel(x[:4], keys[:4]), pack_panel(x[4:], keys[4:])
    y = np.exp(.1*x[:4,-1,0])
    state, pred = reg.train("ts_forecast", "aligned_attention", a, y, b, epochs=1, width=8)
    assert pred.shape == (2,) and (pred > 0).all()
    with pytest.raises(ValueError, match="time_id"):
        train(a, y, b, val=(a, y), epochs=1)
    with pytest.raises(ValueError, match="time_id"):
        train(a, y, a, epochs=1)
    assert state["cross_stock"] is True
