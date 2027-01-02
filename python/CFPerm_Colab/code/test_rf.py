import unittest
import numpy as np
from scipy.stats import rankdata
from CFPerm_vimp_combined import decisions, MODEL_REGISTRY
from CFPerm_AB import DGP, DGPs, seeds


class TestCombined(unittest.TestCase):
    def test_abs_max_and_upper_ties(self):
        V = np.zeros((20,101))
        V[0,0] = -9
        x = decisions(V[:,0],V[:,1:])
        self.assertEqual(x['p_max'],1/101)
        self.assertEqual(x['rej_summax'],1)
        self.assertEqual(x['rej_alter'],1)
        self.assertEqual(x['rej_whole'],0)
        self.assertEqual(x['rejected_feature'],[])
        x = decisions(np.zeros(20),np.zeros((20,100)))
        for k in ["p_sum","p_max","p_summax"]:
            self.assertEqual(x[k],1)

    def test_threshold_and_calibration(self):
        rng=np.random.default_rng(888)
        for z in [rng.normal(size=(101,20)),rng.integers(-4,5,(101,20))]:
            r=decisions(z[0],z[1:].T)
            cut=np.quantile(np.quantile(z[1:],.95,axis=0),.99)
            self.assertEqual(r["threshold"],cut)
            self.assertEqual(r["rejected_feature"],list(np.flatnonzero(z[0]>cut)))
            np.testing.assert_array_equal(r["feature_specific_pval"],(z>=z[0]).mean(0))
            rank=lambda x:rankdata(-x,method="max")/101
            q=np.minimum(rank(abs(z).sum(1)),rank(abs(z).max(1)))
            self.assertEqual(r["p_summax"],(q<=q[0]).mean())
            self.assertEqual(r["rej_alter"],q[0]<=.05)
            self.assertEqual(r["rej_whole"],(q[0]<=.05) and (z[0]>cut).any())

    def test_rf_propensity(self):
        s=seeds(0,1)
        df=DGP(seed=s["data"],**DGPs["N0"](None))
        T=df["T"].values
        X=df.iloc[:,:20].values
        rf=MODEL_REGISTRY["rf_classifier"]
        model=rf["fit"](X,T,seed=s["fit"]+2)
        self.assertEqual((model.n_estimators,model.max_features,model.min_samples_leaf),(150,4,16))
        self.assertEqual(rf["predict"](model,X).shape,(1000,))


if __name__=='__main__':
    unittest.main()
