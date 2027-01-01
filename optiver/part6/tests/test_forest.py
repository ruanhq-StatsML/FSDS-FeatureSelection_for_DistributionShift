"""Check the decomposition itself, including interactions and repeated splits."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from optiver_attribution.forest import explain_forest, summarize
from optiver_attribution.time_groups import enumerate_one, group_shap


def test_cancellation_precedes_aggregation():
    p = np.array([[[2.,-2.],[1.,-1.]], [[-3.,3.],[1.,-1.]]])
    summary = summarize(p)
    np.testing.assert_allclose(summary["time"],[0.,0.])
    np.testing.assert_allclose(summary["factor"],[2.5,2.5])


def test_group_oracle_and_local_shap():
    rng = np.random.default_rng(343)
    x = rng.normal(size=(320,12)).astype("float32")
    y = x[:,0]**2 + x[:,1]*x[:,4] - 3*x[:,9] + (x[:,10]>0)
    model = RandomForestRegressor(n_estimators=11, max_depth=8, random_state=91)
    model.fit(x[:290], y[:290])
    test,bg=x[290:301],x[:7]
    base, pred, phi = explain_forest(model,test,steps=4)
    assert phi.shape == (11,4,3)
    np.testing.assert_allclose(base+phi.sum(axis=(1,2)),pred,atol=1e-7)
    ref,values=group_shap(model,test,bg,steps=4)
    assert values.shape==(11,4)
    for row,v in zip(test,values):
        np.testing.assert_allclose(v,enumerate_one(model,row,bg,steps=4),atol=1e-8)
    np.testing.assert_allclose(ref+values.sum(1),pred,atol=1e-8)
    _, same=group_shap(model,test[:1],test[:1],steps=4)
    np.testing.assert_allclose(same,0.,atol=1e-8)
