"""
aggregate_v5.py -- replace v4's CI/Wilcoxon over (partition x seed) runs.

Unit of replication = PARTITION. Seeds are averaged inside a partition first,
so they cannot inflate n. Bootstrap CIs resample partitions.

    metrics = pd.read_csv("metrics_<dataset>.csv")   # needs: partition, seed, method,
                                                     # scenario, target_fpr + metric cols
    tab  = partition_table(metrics, METRICS)          # one row per partition
    ci   = bootstrap_ci(tab, METRICS)                 # mean + 95 % CI over partitions
    cmp_ = paired_compare(tab, "msp", "energy", METRICS)
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

KEYS = ["dataset", "scenario", "method", "target_fpr"]
METRICS = ["known_reject_fpr", "udr", "auroc", "fpr_at_tpr95", "oscr",
           "benign_far_rej", "attack_det_rej", "benign_far_clf_or_rej",
           "attack_det_clf_or_rej", "delta_attack_det", "delta_benign_far"]


def partition_table(df, metrics=METRICS):
    keys = [k for k in KEYS if k in df.columns] + ["partition"]
    cols = [m for m in metrics if m in df.columns]
    return df.groupby(keys, dropna=False)[cols].mean().reset_index()


def bootstrap_ci(tab, metrics=METRICS, n_boot=10000, seed=0):
    rng = np.random.RandomState(seed)
    keys = [k for k in KEYS if k in tab.columns]
    rows = []
    for g, d in tab.groupby(keys, dropna=False):
        n = d["partition"].nunique()
        row = dict(zip(keys, g if isinstance(g, tuple) else (g,)), n_partitions=n)
        for m in [m for m in metrics if m in d.columns]:
            v = d[m].dropna().values
            if len(v) == 0:
                row.update({f"{m}_mean": np.nan, f"{m}_lo": np.nan, f"{m}_hi": np.nan})
                continue
            idx = rng.randint(0, len(v), size=(n_boot, len(v)))
            bm = v[idx].mean(axis=1)
            row.update({f"{m}_mean": v.mean(),
                        f"{m}_lo": np.percentile(bm, 2.5),
                        f"{m}_hi": np.percentile(bm, 97.5),
                        f"{m}_sd_between_partitions": v.std(ddof=1) if len(v) > 1 else np.nan})
        rows.append(row)
    return pd.DataFrame(rows)


def paired_compare(tab, method_a, method_b, metrics=METRICS, n_boot=10000, seed=0):
    """a - b, paired across partitions. Exact Wilcoxon needs n>=6 for p<0.05."""
    rng = np.random.RandomState(seed)
    keys = [k for k in KEYS if k in tab.columns and k != "method"]
    rows = []
    for g, d in tab.groupby(keys, dropna=False):
        a = d[d.method == method_a].set_index("partition")
        b = d[d.method == method_b].set_index("partition")
        common = a.index.intersection(b.index)
        for m in [m for m in metrics if m in d.columns]:
            diff = (a.loc[common, m] - b.loc[common, m]).dropna().values
            n = len(diff)
            if n == 0:
                continue
            boot = diff[rng.randint(0, n, size=(n_boot, n))].mean(axis=1)
            try:
                p = wilcoxon(diff).pvalue if n >= 6 and np.any(diff != 0) else np.nan
            except ValueError:
                p = np.nan
            rows.append(dict(zip(keys, g if isinstance(g, tuple) else (g,)),
                             metric=m, a=method_a, b=method_b, n_partitions=n,
                             mean_diff=diff.mean(),
                             ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5),
                             p_wilcoxon=p,
                             wins_a=int((diff > 0).sum()), wins_b=int((diff < 0).sum()),
                             note="n<6: no test, descriptive only" if n < 6 else ""))
    return pd.DataFrame(rows)
