"""Метрики и предопределённые правила допуска кандидата."""
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, ttest_ind
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

# Эти значения заданы до просмотра A/B.
MIN_F1_GAIN = 0.02
MAX_RECALL_LOSS = 0.03
ALPHA = 0.05
MAX_ERROR_RATE = 0.01


def quality(y, pred, prob):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    prob = np.asarray(prob, dtype=float)
    return {"n": int(len(y)), "accuracy": float(accuracy_score(y,pred)),
            "precision": float(precision_score(y,pred,zero_division=0)),
            "recall": float(recall_score(y,pred,zero_division=0)),
            "f1": float(f1_score(y,pred,zero_division=0)),
            "roc_auc": float(roc_auc_score(y,prob)) if len(set(y)) == 2 else None,
            "confusion_matrix": confusion_matrix(y,pred,labels=[0,1]).tolist()}


def bootstrap_delta(a,b, iterations=4000, seed=42):
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(iterations):
        aa = a[rng.integers(0,len(a),len(a))]
        bb = b[rng.integers(0,len(b),len(b))]
        scores.append(f1_score(bb[:,0],bb[:,1],zero_division=0)-f1_score(aa[:,0],aa[:,1],zero_division=0))
    return list(map(float,np.percentile(scores,[2.5,97.5])))


def compare_groups(a,b):
    # Каждая строка — независимый пассажир, отправленный ровно в одну модель.
    delta_ci = bootstrap_delta(a[["actual","prediction"]].to_numpy(), b[["actual","prediction"]].to_numpy())
    correct_a = int((a.actual == a.prediction).sum())
    correct_b = int((b.actual == b.prediction).sum())
    fisher_p = float(fisher_exact([[correct_a,len(a)-correct_a],[correct_b,len(b)-correct_b]]).pvalue)
    latency_p = float(ttest_ind(a.latency_ms,b.latency_ms,equal_var=False).pvalue)
    return {"f1_delta_ci95":delta_ci,"accuracy_fisher_p":fisher_p,"latency_welch_p":latency_p}


def decide(a,b,stats):
    conditions = {"f1_gain": b["f1"] - a["f1"] >= MIN_F1_GAIN,
                  "f1_ci_positive": stats["f1_delta_ci95"][0] > 0,
                  "recall_not_worse": b["recall"] >= a["recall"] - MAX_RECALL_LOSS,
                  "api_errors": b["error_rate"] <= MAX_ERROR_RATE,"min_group_size":a.get("n",0)>=50 and b.get("n",0)>=50}
    return ("PROMOTE" if all(conditions.values()) else "KEEP"), conditions
