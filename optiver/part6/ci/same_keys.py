# Pass the ZIP from Actions run 53172642111.
import sys
import numpy as np
import pandas as pd
from io import BytesIO
from zipfile import ZipFile
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

key = ['stock_id', 'time_id']
with ZipFile(sys.argv[1]) as z:
    def read(name):
        df = pd.read_parquet(BytesIO(z.read(name + '.parquet')))
        return df.set_index(key, verify_integrity = True)

    a = read('equal_A')
    pd.testing.assert_frame_equal(a, read('main_A').loc[a.index], check_exact = True)
    test = a['split'] == 'test'
    idx = np.tile(test, 2)
    Y = np.repeat([0, 1], len(a))
    features = a.columns.drop(['target', 'split'])

    for name in ['equal_C', 'main_C']:
        c = read(name).loc[a.index]
        pd.testing.assert_frame_equal(a[['split', 'target']], c[['split', 'target']],
                                      check_exact = True)
        X = np.vstack([df[features].to_numpy('float32') for df in [a, c]])
        rf = RandomForestClassifier(n_estimators = 100, min_samples_leaf = 25,
                                    max_depth = 10, n_jobs = 1, random_state = 20270101)
        rf.fit(X[~idx], Y[~idx])
        pred = rf.predict_proba(X[idx])[:, 1]
        print(name, len(a), test.sum(), roc_auc_score(Y[idx], pred),
              a.loc[test, 'flow_imbalance'].mean(), c.loc[test, 'flow_imbalance'].mean())
