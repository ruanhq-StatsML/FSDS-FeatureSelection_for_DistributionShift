import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor
from benchmark_config import MODEL_REGISTRY, RF_CONFIG, train


def test_original_rf():
    model0 = MODEL_REGISTRY["rf_regressor"]
    X = np.arange(300.).reshape(50, 6)
    Y = np.arange(50.)
    fit_obj = model0["fit"](X, Y, seed = 42)
    assert (fit_obj.n_estimators, fit_obj.min_samples_leaf, fit_obj.max_features) == (150, 4, 2)
    np.testing.assert_array_equal(model0["predict"](fit_obj, X), fit_obj.predict(X))


@pytest.mark.parametrize("weighted", [True, False])
def test_rf_panel(weighted):
    model0 = MODEL_REGISTRY["rf_regressor"]
    rng = np.random.default_rng(42)
    X = rng.normal(size = (200, 10, 21)).astype("float32")
    X[rng.random(X.shape) < .2] = np.nan
    X[160:, 0, 0] = np.nan
    Y = rng.uniform(.1, 2, 160)
    config = dict(RF_CONFIG, n_estimators = 5, n_jobs = 1)
    model, pred = train(model0, X[:160], Y, X[160:], weighted = weighted, seed = 73, **config)
    median = np.nanmedian(X[:160], axis = 0)
    a = np.where(np.isnan(X), median, X).reshape(200, -1)
    w = (np.median(Y)/Y)**2 if weighted else None
    ref = RandomForestRegressor(random_state = 73, **config).fit(a[:160], Y, sample_weight = w)
    np.testing.assert_array_equal(pred, ref.predict(a[160:]))
    np.testing.assert_array_equal(pred, model0["predict"](model, X[160:]))
    with pytest.raises(ValueError):
        model0["predict"](model, X[160:, ::2])
    with pytest.raises(ValueError):
        train(model0, X[:160], -Y, X[160:], weighted = True)
