"""Decision block from the supplied cfperm_feature_pvals_with_alter.
Run on every saved VIMP matrix with the corrected observed absolute MAX.
"""
import numpy as np


def uploaded_rules(imp, perm_imp, top_k=1, level_feature=.95,
                   level_across_feature=.99, nominal_level=.05):
    p, n_perm = perm_imp.shape
    feature_specific_pval = (1 + np.sum(perm_imp >= imp[:, None], axis = 1))/(1 + n_perm)
    q1_upper = np.quantile(perm_imp, q = level_feature, axis = 1)
    threshold = float(np.quantile(q1_upper, q = level_across_feature))
    rejected_feature = [j for j in range(p) if imp[j] > threshold]
    rejected = int(len(rejected_feature) >= top_k)
    perm_sum = np.abs(perm_imp).sum(axis = 0)
    obs_sum = np.abs(imp).sum()
    p_sum = (1 + np.sum(perm_sum >= obs_sum))/(n_perm + 1)
    perm_max = np.abs(perm_imp).max(axis = 0)
    obs_max = np.max(np.abs(imp))
    p_max = (1 + np.sum(perm_max >= obs_max))/(n_perm + 1)
    rej_sum = (p_sum <= nominal_level)
    rej_max = (p_max <= nominal_level)
    rej_alter = min(p_sum, p_max) <=  nominal_level
    rej_whole = (rej_alter and rejected)
    return {
      'p_sum': p_sum, 'p_max': p_max,
      'rejected': rejected,
      'rejected_feature': rejected_feature,
      'feature_specific_pval': feature_specific_pval,
      'threshold': threshold,
      'imp': imp,
      'perm_imp': perm_imp,
      'rej_sum': rej_sum,
      'rej_max': rej_max,
      'rej_alter': rej_alter,
      'rej_whole': rej_whole
    }
