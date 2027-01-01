"""Registry integration tests using an independent sklearn adapter fixture."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor

torch = pytest.importorskip("torch")
from timeseries_config import ModelRegistry, TS_MODEL_REGISTRY, train


class Original:
    def __init__(self, ntree=4):
        def fit(X, Y, seed=None):
            assert X.ndim == 2
            return RandomForestRegressor(n_estimators=ntree, random_state=seed).fit(X, Y)

        self.models = {
            "rf_regressor": dict(name="rf_regressor", fit=fit, predict=lambda m, x: m.predict(x)),
            "legacy_detector": dict(name="legacy_detector", fit=lambda x,y,seed=None: y,
                                    predict=lambda fitted,x: fitted),
        }

    def as_r_style_dict(self):
        return self.models


def test_original_model_and_custom_parameters(monkeypatch):
    monkeypatch.setitem(sys.modules, "model_registry_class", SimpleNamespace(ModelRegistry=Original))
    models = ModelRegistry(ntree=7).as_r_style_dict()
    x = np.arange(120).reshape(40, 3)
    y = np.arange(40.)
    model = models["rf_regressor"]
    fit, p = train(model, x[:35], y[:35], x[35:], seed=13)
    assert fit.n_estimators == 7 and fit.random_state == 13
    other = train("rf_regressor", x[:35], y[:35], registry=models, seed=13)
    np.testing.assert_array_equal(p, model["predict"](other, x[35:]))


def test_no_mutation():
    src = Original()
    factory = ModelRegistry(src)
    merged = factory.as_r_style_dict()
    assert len(merged) == len(src.models)+len(TS_MODEL_REGISTRY)
    assert merged["rf_regressor"] is src.models["rf_regressor"]
    assert merged["legacy_detector"] is src.models["legacy_detector"]
    assert merged["ts_rf_regressor"]["name"] == "ts_rf_regressor"
    assert "ts_rf_regressor" not in src.models
    assert "ts_rf_regressor" not in TS_MODEL_REGISTRY
    assert factory.as_r_style_dict() == ModelRegistry(src.models).as_r_style_dict()
    with pytest.raises(KeyError):
        ModelRegistry({"gru": object()}).as_r_style_dict()


@pytest.mark.parametrize("key", ["naive", "seasonal_naive", "ts_ridge", "ts_rf_regressor",
                                 "dlinear", "tcn", "gru", "lstm", "transformer", "patchtst",
                                 "itransformer", "transformer_itransformer",
                                 "tstruct", "cpformer", "ctlite", "kgo"])
def test_time_models(key):
    torch.set_num_threads(1)
    x = np.random.default_rng(8).normal(size=(40,10,3)).astype("float32")
    y = np.exp(x[:,0,0]*.2)
    models = ModelRegistry(Original()).as_r_style_dict()
    kwargs = dict(seed=12, epochs=1, ntree=4, width=8, heads=2, loss="rmspe")
    if key in ("naive", "seasonal_naive"):
        kwargs.update(target_channel=2, period=3)
    obj, pred = train(models[key], x[:32], y[:32], x[32:], **kwargs)
    assert pred.shape == (8,) and np.isfinite(pred).all()
    np.testing.assert_allclose(pred, models[key]["predict"](obj, x[32:]))
    _, from_string = train(key, x[:32], y[:32], x[32:], registry=models, **kwargs)
    prior_key = "rf_regressor" if key == "ts_rf_regressor" else key
    _, from_prior = train(prior_key, x[:32], y[:32], x[32:], **kwargs)
    np.testing.assert_allclose(pred, from_string)
    np.testing.assert_allclose(pred, from_prior)


def test_patch_tail_and_singleton_prediction():
    x = np.arange(16*11*2, dtype=np.float32).reshape(16,11,2)
    state, p = train("patchtst", x, np.arange(16.), x[:1], width=8,
                     heads=2, epochs=1, patch_len=4, stride=2)
    patches = state["model"].patches(torch.from_numpy(x[:1]))
    assert patches.shape == (1,2,5,4)
    np.testing.assert_array_equal(patches[0,1,-1], x[0,[8,9,10,10],1])
    assert p.shape == (1,) and np.isfinite(p).all()
    with pytest.raises(ValueError, match="stride"):
        train("patchtst",x,np.arange(16.),patch_len=4,stride=5)
    with pytest.raises(ValueError, match="history"):
        train("patchtst",x,np.arange(16.),patch_len=12,stride=1)


def test_patch_channel_independence_and_short_history():
    x = np.arange(16*2*3, dtype=np.float32).reshape(16,2,3)
    fit = train("patchtst", x, np.arange(16.), epochs=1, width=8, heads=2)
    assert fit["patch_len"] == 2 and fit["stride"] == 1
    enc = fit["model"]
    assert enc.patches(torch.from_numpy(x)).shape == (16,3,1,2)
    identity = {}
    handle = enc.channel_head.register_forward_hook(
        lambda m, inputs, out: identity.update(last=out.detach().clone().view(16,3)))
    u = torch.from_numpy(x.copy())
    enc(u)
    before = identity["last"]
    u[:, :, 2] *= -1
    enc(u)
    handle.remove()
    torch.testing.assert_close(before[:, :2], identity["last"][:, :2])


def test_persistence_needs_target_history():
    x = np.arange(10*7*3).reshape(10,7,3)
    y = np.arange(10.)
    with pytest.raises(ValueError, match="target_channel"):
        train("naive",x,y)
    with pytest.raises(ValueError, match="period"):
        train("seasonal_naive",x,y,target_channel=1,period=8)
    _, naive = train("naive",x,y,x,target_channel=2)
    _, seasonal = train("seasonal_naive",x,y,x,target_channel=1,period=3)
    np.testing.assert_array_equal(naive,x[:,-1,2])
    np.testing.assert_array_equal(seasonal,x[:,-3,1])


def test_file_bridge_preserves_all_native_keys(tmp_path):
    f = tmp_path / "local registry (2).py"
    f.write_text("""
class ModelRegistry:
    def as_r_style_dict(self):
        names = ['patchtst', 'dlinear_forecaster', 'patchtst_forecaster', 'legacy_detector']
        return {k: dict(name=k, fit=lambda x,y,seed=None: seed, predict=lambda m,x: m)
                for k in names}
""")
    models = ModelRegistry.from_file(f).as_r_style_dict()
    assert len(models)==4+len(TS_MODEL_REGISTRY) and "scalar_patchtst" in models
    for key in ["patchtst", "patchtst_forecaster", "dlinear_forecaster", "legacy_detector"]:
        assert train(models[key], [], [], [], seed=7) == (7, 7)


def test_dlinear_and_causal_tcn():
    a = np.random.default_rng(9).normal(size=(16,10,2))
    with pytest.raises(ValueError,match="odd"):
        train("dlinear",a,np.arange(16.),kernel=4)
    state = train("tcn",a,np.arange(16.),epochs=1,width=8)
    net = state["model"]
    z = torch.from_numpy(a).float()
    before = net.encode(z)
    z[:, 6:] += 1000
    after = net.encode(z)
    torch.testing.assert_close(before[:, :6], after[:, :6])


def test_frame_lags_are_resolved_once_by_name():
    import pandas as pd
    frame = pd.DataFrame({"t1":[60.,70.,80.], "id":["A","B","C"],
                          "t3":[10.,20.,30.], "t2":[40.,50.,60.], "future":[np.inf]*3})
    idx = [2, 3, 0]
    other = frame[["id", "t2", "t1", "t3"]].copy()
    state, p = train("naive", frame, X_test=other, indices=idx)
    assert state["history_columns"] == frame.columns[idx].tolist()
    np.testing.assert_array_equal(p, frame.t1)
    state2, p2 = train("seasonal_naive", frame, X_test=other, period=2, indices=idx)
    np.testing.assert_array_equal(p2, frame.t2)
    with pytest.raises(KeyError):
        TS_MODEL_REGISTRY["naive"]["predict"](state, other.drop(columns="t1"))
    with pytest.raises(ValueError, match="distinct"):
        train("naive", frame, indices=[0,0])
    with pytest.raises(IndexError):
        train("naive", frame, indices=99)
    # A single column works without any other data or labels.
    np.testing.assert_array_equal(train("naive",frame,X_test=other,indices=0)[1],frame.t1)


def test_integer_indices_on_panel_and_frame_validation():
    import pandas as pd
    x=np.random.default_rng(6).normal(size=(18,10,3)).astype(np.float32)
    _, p = train("naive",x,X_test=x,indices=2)
    _, q = train("seasonal_naive",x,X_test=x,indices=[-1],period=4)
    np.testing.assert_array_equal(p,x[:,-1,2])
    np.testing.assert_array_equal(q,x[:,-4,2])
    with pytest.raises(ValueError,match="either"):
        train("naive",x,indices=2,target_channel=1)
    with pytest.raises(ValueError,match="one observed"):
        train("naive",x,indices=[0,1])
    df=pd.DataFrame(x[:,:,0])
    df["id"]="never feed me"
    test = df.iloc[15:,::-1]
    y=np.arange(18.)+1
    fit, pred = train("patchtst", df.iloc[:12], y[:12], test, indices=slice(0,10),
                      val=(df.iloc[12:15,::-1],y[12:15]), epochs=1, width=8, heads=2)
    assert fit["shape"]==(10,1) and pred.shape==(3,)
    np.testing.assert_allclose(pred,TS_MODEL_REGISTRY["patchtst"]["predict"](fit,df.iloc[15:]))
    np.testing.assert_allclose(fit["mean"],x[:12,:,0].astype(float).mean())
    with pytest.raises(ValueError,match="y_train"):
        train("patchtst",x)


def test_dilated_conv_reads_only_its_three_taps():
    from timeseries_config import CausalBlock
    block = CausalBlock(n_dim=1, kernel=3, dilation=2, dropout=0.).eval()
    with torch.no_grad():
        block.conv.weight.fill_(1.)
        block.conv.bias.zero_()
    x = torch.arange(1., 11.).view(1, 10, 1)
    taps = x.clone()
    taps[:, 2:] += x[:, :-2]
    taps[:, 4:] += x[:, :-4]
    torch.testing.assert_close(block(x), x + torch.nn.functional.gelu(taps))


@pytest.mark.parametrize("masked", [False, True])
def test_tcn_every_prefix_and_gradient(masked):
    a = np.random.default_rng(21).normal(size=(18, 10, 3)).astype("float32")
    fit, p = train("tcn", a[:16], np.arange(16.), a[16:], epochs=1, width=8,
                   heads=2, causal_attention=masked)
    assert p.shape == (2,) and np.isfinite(p).all()
    net = fit["model"].eval()
    x = torch.from_numpy(a[16:]).requires_grad_()
    with torch.no_grad():
        full = net.encode(x)
        for n in range(1, x.size(1)):
            changed = x.clone()
            changed[:, n:, 0] += 100.
            torch.testing.assert_close(net.encode(changed)[:, :n], full[:, :n])
            torch.testing.assert_close(net.encode(x[:, :n]), full[:, :n], atol=2e-6, rtol=1e-5)
    net.encode(x)[:, 4, 0].sum().backward()
    assert torch.count_nonzero(x.grad[:, 5:]) == 0
    assert torch.count_nonzero(x.grad[:, 4]) > 0


def test_attention_last_query_and_unmasked_control():
    from timeseries_config import CausalAttentionBlock
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(22)
        layer = CausalAttentionBlock(8, 2, 0.).eval()
        x = torch.randn(2, 10, 8)
        changed = x.clone()
        changed[:, 5:, 0] += 100.

    def unmasked(z):
        h = layer.norm(z)
        return z + layer.attn(h, h, h, need_weights=False)[0]

    with torch.no_grad():
        torch.testing.assert_close(layer(x)[:, :5], layer(changed)[:, :5])
        assert not torch.allclose(unmasked(x)[:, :5], unmasked(changed)[:, :5])
        torch.testing.assert_close(layer(x)[:, -1], unmasked(x)[:, -1])


def test_patch_mask_obeys_patch_end_even_with_overlap():
    a = np.random.default_rng(23).normal(size=(18, 11, 3)).astype("float32")
    cfg = dict(epochs=1, width=8, heads=2, patch_len=4, stride=2, layers=2)
    fit, p = train("patchtst", a[:16], np.arange(16.), a[16:], causal_attention=True, **cfg)
    assert p.shape == (2,) and np.isfinite(p).all()
    net = fit["model"].eval()
    x = torch.from_numpy(a[16:])
    with torch.no_grad():
        base = net.encode(x)
        assert base.shape == (2, 3, 5, 8)
        for j, end in enumerate([3, 5, 7, 9]):
            changed = x.clone()
            changed[:, end+1:] += 100.
            torch.testing.assert_close(net.encode(changed)[:, :, :j+1], base[:, :, :j+1])
        # Index 3 is part of the first patch, observable when that patch closes.
        changed = x.clone()
        changed[:, 3] += 100.
        assert not torch.allclose(net.encode(changed)[:, :, 0], base[:, :, 0])


def test_itransformer_history_boundary_and_invalid_axis():
    import pandas as pd
    a = pd.DataFrame(np.random.default_rng(24).normal(size=(20, 6)),
                     columns=["t4", "t3", "future", "t2", "t1", "target"])
    idx = [0, 1, 3, 4]
    fit, p = train("itransformer", a[:16], a.target[:16], a[16:], indices=idx,
                   epochs=1, width=8, heads=2)
    changed = a[16:].copy()
    changed[["future", "target"]] += 1e6
    seen = []
    hook = fit["model"].register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    predict = TS_MODEL_REGISTRY["itransformer"]["predict"]
    try:
        p0 = predict(fit, a[16:])
        p1 = predict(fit, changed)
    finally:
        hook.remove()
    assert len(seen) == 2 and all(v.is_contiguous() for v in seen)
    assert torch.equal(seen[0], seen[1])
    np.testing.assert_array_equal(p, p0)
    np.testing.assert_array_equal(p0, p1)
    with pytest.raises(ValueError, match="variables"):
        train("itransformer", a, a.target, indices=idx, causal_attention=True)
    with pytest.raises(ValueError, match="divisible"):
        train("tcn", a, a.target, indices=idx, width=7, heads=2, causal_attention=True)


def test_public_blocks_btd_and_variable_window():
    from timeseries_config import CausalBlock, CausalAttentionBlock
    block = torch.nn.Sequential(CausalBlock(21, dilation=2), CausalAttentionBlock(21, heads=3))
    block.eval()
    for n in (1, 10, 17):
        x = torch.randn(4, n, 21)
        assert block(x).shape == x.shape


@pytest.mark.parametrize("key", ["itransformer", "patchtst", "tcn"])
def test_btd_single_call(key):
    x = torch.randn(16, 10, 21)
    y = torch.arange(16.)
    opts = {} if key == "itransformer" else {"causal_attention": True}
    _, p = train(key, x[:12], y[:12], x[12:], epochs=1, **opts)
    assert p.shape == (4,) and np.isfinite(p).all()


@pytest.mark.parametrize("name", ["transformer", "itransformer", "transformer_itransformer", "patchtst"])
@pytest.mark.parametrize("act,cls", [
    ("gelu", torch.nn.GELU), ("ReLU", torch.nn.ReLU),
    ("silu", torch.nn.SiLU), ("tanh", torch.nn.Tanh),
])
def test_single_activation_and_compact_head(name, act, cls):
    torch.set_num_threads(1)
    a = np.random.default_rng(11).normal(size=(15, 10, 3)).astype("float32")
    y = np.arange(12.)
    fit, pred = train(TS_MODEL_REGISTRY[name], a[:12], y, a[12:13],
                      epochs=1, n_layers=2, width=8, heads=2, activation=act, adapter_size=5)
    assert pred.shape == (1,) and np.isfinite(pred).all()
    model = fit["model"]
    assert fit["n_layers"] == 2 and fit["activation"] == act.lower() and fit["adapter_size"] == 5
    encoders = [model.encoder] if name == "patchtst" else [axis.encoder for axis in model.axes]
    for enc in encoders:
        assert len(enc.layers) == 2
        assert all(isinstance(layer.activation, cls) for layer in enc.layers)
    head = model.channel_head if name == "patchtst" else model.head
    assert isinstance(head[0], torch.nn.Linear) and head[0].out_features == 5
    assert isinstance(head[1], cls)
    assert isinstance(head[-1], torch.nn.Linear) and head[-1].out_features == 1
    assert fit["n_parameters"] == sum(p.numel() for p in model.parameters())
    if name == "patchtst":
        captured = []
        h = head.register_forward_hook(lambda m, args, out: captured.append(out.detach().view(3, 3)))
        u = torch.tensor(a[12:])
        model(u)
        u[:, :, 2] += 5
        model(u)
        h.remove()
        torch.testing.assert_close(captured[0][:, :2], captured[1][:, :2])


@pytest.mark.parametrize("name", ["transformer", "patchtst"])
def test_depth_search_and_validation_only(name):
    rng = np.random.default_rng(19)
    a = rng.normal(size=(24, 8, 3)).astype("float32")
    y = np.exp(.1*a[:, 0, 1])
    cfg = dict(val=(a[16:20], y[16:20]), epochs=2, adapter_size=4, width=8, heads=2,
               activation="silu", loss="rmspe", seed=17)
    fit, p = train(name, a[:16], y[:16], a[20:], n_layers="logspace", **cfg)
    trials = fit["search_results"]
    assert [r["n_layers"] for r in trials] == [1, 2, 4, 8]
    winner = min(trials, key=lambda r: (r["val_score"], r["n_parameters"], r["n_layers"]))
    assert fit["n_layers"] == winner["n_layers"]
    assert fit["best_epoch"] == winner["best_epoch"]
    pv = TS_MODEL_REGISTRY[name]["predict"](fit, a[16:20])
    assert np.sqrt(np.mean((pv/y[16:20]-1)**2)) == pytest.approx(fit["val_score"])
    fixed, q = train(name, a[:16], y[:16], a[20:], n_layers=fit["n_layers"], **cfg)
    np.testing.assert_allclose(p,q,rtol=1e-6)
    other, _ = train(name, a[:16], y[:16], a[20:]+10, n_layers="logspace", **cfg)
    assert other["n_layers"] == fit["n_layers"]
    np.testing.assert_allclose([r["val_score"] for r in other["search_results"]],
                               [r["val_score"] for r in trials], rtol=1e-6)


def test_grid_compat_and_validation():
    a = np.random.default_rng(13).normal(size=(20, 8, 3))
    y = np.arange(20.)
    def fit(**config):
        return train("transformer", a[:16], y[:16], epochs=1, width=8, heads=2, **config)
    old, current = fit(layers=2), fit(n_layers=2)
    np.testing.assert_allclose(TS_MODEL_REGISTRY["transformer"]["predict"](old,a[16:]),
                               TS_MODEL_REGISTRY["transformer"]["predict"](current,a[16:]))
    original = fit()
    assert original["n_layers"] == 1 and original["adapter_size"] is None
    assert len(original["model"].head)==2 and original["activation"]=="gelu"
    grid = fit(n_layers=np.logspace(0, 1, 3, base=2), adapter_size="logspace",
               val=(a[16:], y[16:]))["search_results"]
    assert [(r["n_layers"],r["adapter_size"]) for r in grid] == [
        (d,h) for d in (1,2) for h in (2,4,8)]
    for opts in [dict(n_layers="logspace"), dict(adapter_size=[2,4])]:
        with pytest.raises(ValueError, match="val"):
            fit(**opts)
    for opts in [dict(n_layers=2,layers=1), dict(n_layers=[]), dict(n_layers=0),
                 dict(n_layers=True), dict(n_layers=1.5), dict(adapter_size=-1),
                 dict(adapter_size=np.nan), dict(activation="invalid")]:
        with pytest.raises(ValueError):
            fit(**opts)
