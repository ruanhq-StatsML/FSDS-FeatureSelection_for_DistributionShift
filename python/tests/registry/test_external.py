"""Optional tests use TVTS_SOURCE_DIR and ORANGETREE_SOURCE_DIR checkouts."""
import os
import sys
from types import ModuleType

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from timeseries_config import TS_MODEL_REGISTRY, _load_forecaster, train


@pytest.mark.parametrize("model", ["tvts", "orangetree"])
def test_external_checkout_required(model, tmp_path):
    x = np.ones((6, 8, 2))
    with pytest.raises((ValueError, FileNotFoundError), match="source_dir"):
        train(model, x, np.arange(6), epochs=1)
    with pytest.raises(FileNotFoundError, match="source_dir"):
        train(model, x, np.arange(6), epochs=1, source_dir=tmp_path)


@pytest.mark.parametrize("name,package,options", [
    ("tvts", "layers", {"num_blocks": 1, "k_neighbors": 2}),
    ("orangetree", "core", {"BranchNum": 3, "KRate": 0.2}),
])
def test_external_checkout(name, package, options, monkeypatch):
    env = name.upper() + "_SOURCE_DIR"
    root = os.environ.get(env)
    if not root:
        pytest.skip(f"Set {env} to a trusted local checkout for this integration test")
    sentinel = ModuleType(package)
    monkeypatch.setitem(sys.modules, package, sentinel)
    path_before = list(sys.path)
    modules_before = {k: v for k, v in sys.modules.items() if k.startswith(package + ".")}
    _load_forecaster(name, root)
    assert sys.path == path_before
    x = np.random.default_rng(1).normal(size=(14, 9, 3)).astype("float32")
    y = x[:, -1, 0] + x[:, -2, 1]
    state, pred = train(name, x[:8], y[:8], x[10:], val=(x[8:10], y[8:10]),
                        source_dir=root, source_config=options, epochs=2, batch_size=4,
                        width=8, heads=2, adapter_size=4, activation="silu")
    assert pred.shape == (4,) and np.isfinite(pred).all()
    assert np.isfinite(state["val_score"])
    predict = TS_MODEL_REGISTRY[name]["predict"]
    np.testing.assert_allclose(pred, predict(state, x[10:]), rtol=1e-5, atol=1e-6)
    # PyTorch may append a temporary directory when constructing AdamW.
    assert sys.path.count(root) == path_before.count(root)
    assert sys.modules[package] is sentinel
    assert modules_before == {k: v for k, v in sys.modules.items() if k.startswith(package + ".")}
