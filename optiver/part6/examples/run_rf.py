# Run with PYTHONPATH=python. Unzip the joined bars to joined/ and the
# original paired labels and time_split.csv to data/.
import pandas as pd
from benchmark_config import MODEL_REGISTRY, RF_CONFIG, train
from joined_bars import build_panel

model0 = MODEL_REGISTRY['rf_regressor']
key = ['stock_id', 'time_id']


def run_rf(df, target_df, weighted = True):
    X, keys, _ = build_panel(df)
    df_m = keys.merge(target_df[key + ['target', 'split']], on = key, how = 'left', validate = '1:1')
    Y = df_m['target'].to_numpy() * 1e4

    idx_train = df_m['split'] == 'fit'
    idx_test = df_m['split'] == 'test'
    fit_obj, Y_pred = train(model0, X[idx_train], Y[idx_train], X[idx_test],
                            weighted = weighted, seed = 20270101, **RF_CONFIG)

    results = df_m.loc[idx_test, key].copy()
    results['Y'] = Y[idx_test]
    results['Y_pred'] = Y_pred
    return fit_obj, results


if __name__ == '__main__':
    for view in ['early', 'late']:
        df = pd.read_parquet(f'joined/{view}.parquet')
        target_df = pd.read_parquet(f'data/{view}.parquet')
        fit_obj, results = run_rf(df, target_df, weighted = True)
        rmspe = ((results.Y_pred / results.Y - 1)**2).mean()**0.5
        print(view, len(results), rmspe)
