"""PSI по входным признакам: bins определяются строго по reference."""
import numpy as np
import pandas as pd
from .config import *

EPS = 1e-4


def psi_from_counts(expected, observed):
    e = np.asarray(expected, float)
    o = np.asarray(observed, float)
    e = np.maximum(e / e.sum(), EPS)
    o = np.maximum(o / o.sum(), EPS)
    # После сглаживания нормируем обратно к сумме 1.
    e /= e.sum()
    o /= o.sum()
    return float(np.sum((o - e) * np.log(o/e)))


def psi_feature(ref, current, categorical=False):
    if categorical:
        r = ref.fillna("Missing").astype(str)
        c = current.fillna("Missing").astype(str)
        categories = sorted(set(r) | set(c))
        return psi_from_counts(r.value_counts().reindex(categories, fill_value=0),
                               c.value_counts().reindex(categories, fill_value=0))
    # Квантили reference: до 4 интервалов, повторяющиеся границы удаляются;
    # нулевые доли сглаживаются; пропуски выделены в отдельную категорию.
    quantiles = np.unique(ref.dropna().quantile([.25,.5,.75]).to_numpy())
    edges = np.concatenate(([-np.inf], quantiles, [np.inf]))
    a = pd.cut(ref, edges, labels=False, include_lowest=True)
    b = pd.cut(current, edges, labels=False, include_lowest=True)
    labels = [-1, *range(len(edges)-1)]
    return psi_from_counts(a.fillna(-1).value_counts().reindex(labels, fill_value=0),
                           b.fillna(-1).value_counts().reindex(labels, fill_value=0))


def calculate_psi(reference, current):
    return {f: psi_feature(reference[f], current[f], f in CAT) for f in FEATURES}


def retrain_required(value, threshold=DRIFT_THRESHOLD):
    return value > threshold
