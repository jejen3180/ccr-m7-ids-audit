"""CCR-M7: Class-Conditional Risk-Calibrated Rank Ensemble.

Reuses the leakage-controlled raw scores produced by run_audit_v5.py
(10 partitions x 3 seeds x 3 datasets, 150 npz per dataset) and evaluates
the proposed class-conditional calibration rule against M7-global.

Decision rule (score larger = more unknown-like; reject if score > threshold):
  1. Rank-normalize MSP, Energy, Mahalanobis against calibration-known scores.
  2. R(x) = (q_MSP(x) + q_Energy(x) + q_Maha(x)) / 3.
  3. Global calibration threshold T_g = Q_{1-alpha}{R(x) | x in D_cal}.
  4. For each predicted known class c with >= min_n calibration samples:
         T_c = Q_{1-alpha}{R(x) | x in D_cal, yhat(x) = c},
     otherwise T_c = T_g.
  5. Reject x as unknown iff R(x) > T_{yhat(x)}.

Threshold-free metrics (AUROC, FPR@TPR95, OSCR) are computed on R for both
methods and are therefore identical by construction; no spurious gain is
claimed from them. The method targets per-class risk allocation, measured by
worst-class known FPR, per-class FPR spread, UDR, and operational alert rates.

Run:
  python src/eval_ccr_m7.py
"""
import os
import json
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics_v5 import evaluate_v5
from aggregate_v5 import partition_table, bootstrap_ci, paired_compare

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', 'audit_v5'))
OUT = os.path.join(BASE, 'ccr_m7')
os.makedirs(OUT, exist_ok=True)

BENIGN = {'unsw': 'Normal', 'cicids_day': 'BENIGN', 'xiiotid': 'Normal'}
DATASETS = ['unsw', 'cicids_day', 'xiiotid']
PARTS3 = ['msp', 'energy', 'maha']
MIN_N = 20


def load(name, part, seed, method):
    path = os.path.join(BASE, f'raw_{name}_p{part}_s{seed}_{method}.npz')
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def rank_norm(ref, s):
    order = np.sort(np.asarray(ref, float))
    return np.searchsorted(order, np.asarray(s, float), side='right') / max(1, len(order))


def class_thresholds(r_cal, pk_cal, alpha, t_global, min_n=MIN_N):
    thrs = {}
    for c in np.unique(pk_cal):
        m = pk_cal == c
        thrs[str(c)] = float(np.quantile(r_cal[m], 1 - alpha)) if m.sum() >= min_n else float(t_global)
    return thrs


def apply_thresholds(r, pk, thrs, t_global):
    """Return boolean rejection mask under class-conditional thresholds."""
    t_global = float(t_global)
    lookup = np.array([thrs.get(str(c), t_global) for c in pk], dtype=float)
    return np.asarray(r, float) > lookup


def per_class_fpr(r, pk, rej):
    rows = []
    for c in np.unique(pk):
        m = pk == c
        if m.sum() == 0:
            continue
        rows.append({'class': str(c), 'n': int(m.sum()), 'fpr': float(rej[m].mean())})
    return rows


def holm_adjust(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    out = np.empty(n, float)
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (n - rank) * p[i]) if np.isfinite(p[i]) else np.nan
        running = max(running, val if np.isfinite(val) else 0.0)
        out[i] = running
    return out


def run_dataset(name):
    man = json.load(open(os.path.join(BASE, f'partition_manifest_{name}.json')))
    benign = BENIGN[name]
    rows, pc_rows = [], []

    for part in range(man['n_partitions']):
        for seed in man['seeds']:
            M = {m: load(name, part, seed, m) for m in PARTS3}
            ref = M['msp']
            cal_idx, eval_idx = ref['cal_idx'], ref['eval_idx']
            yk, yu = ref['yk'], ref['yu']
            pk_all, pu_all = ref['pk'], ref['pu']
            classes = np.unique(yk)

            # rank-normalization against the calibration-known reference set sc
            r_cal = np.mean([rank_norm(M[m]['sc'], M[m]['sc']) for m in PARTS3], axis=0)
            r_k = np.mean([rank_norm(M[m]['sc'], M[m]['sk']) for m in PARTS3], axis=0)
            r_u = np.mean([rank_norm(M[m]['sc'], M[m]['su']) for m in PARTS3], axis=0)

            for alpha in (0.05, 0.10):
                # ---- M7-global S1 (calibration-free reference) ----
                t_s1 = float(np.quantile(r_cal, 1 - alpha))
                met = evaluate_v5(r_cal, r_k, r_u, yk, yu, pk_all, pu_all,
                                  classes, benign, t_s1, has_class_pred=True)
                met.update(dataset=name, partition=part, seed=seed, method='m7_global',
                           target_fpr=alpha, scenario='S1_open_world', threshold=t_s1)
                rows.append(met)

                # ---- M7-global S3 (recalibration on known cal split) ----
                t_re = float(np.quantile(r_k[cal_idx], 1 - alpha))
                rej_gk = r_k[eval_idx] > t_re
                rej_gu = r_u > t_re
                met = evaluate_v5(r_cal, r_k[eval_idx], r_u, yk[eval_idx], yu,
                                  pk_all[eval_idx], pu_all, classes, benign, t_re,
                                  has_class_pred=True)
                met.update(dataset=name, partition=part, seed=seed, method='m7_global',
                           target_fpr=alpha, scenario='S3_recalibration', threshold=t_re)
                rows.append(met)
                for r in per_class_fpr(r_k[eval_idx], pk_all[eval_idx], rej_gk):
                    r.update(dataset=name, partition=part, seed=seed, method='m7_global',
                             target_fpr=alpha, scenario='S3_recalibration')
                    pc_rows.append(r)

                # ---- CCR-M7 S3 (class-conditional calibration on known cal split) ----
                thrs = class_thresholds(r_k[cal_idx], pk_all[cal_idx], alpha, t_re)
                rej_ck = apply_thresholds(r_k[eval_idx], pk_all[eval_idx], thrs, t_re)
                rej_cu = apply_thresholds(r_u, pu_all, thrs, t_re)
                # evaluate_v5 takes a scalar threshold, so build a score array whose
                # comparison to 0 is exactly the class-conditional decision.
                # Threshold-free metrics are then recomputed from the original R.
                margin_k = np.where(rej_ck, 1.0, -1.0)
                margin_u = np.where(rej_cu, 1.0, -1.0)
                met = evaluate_v5(r_cal, margin_k, margin_u, yk[eval_idx], yu,
                                  pk_all[eval_idx], pu_all, classes, benign, 0.0,
                                  has_class_pred=True)
                # restore threshold-free metrics computed on the unchanged R score
                base = evaluate_v5(r_cal, r_k[eval_idx], r_u, yk[eval_idx], yu,
                                   pk_all[eval_idx], pu_all, classes, benign, t_re,
                                   has_class_pred=True)
                for k in ('auroc', 'fpr_at_tpr95', 'oscr'):
                    met[k] = base[k]
                met.update(dataset=name, partition=part, seed=seed, method='ccr_m7',
                           target_fpr=alpha, scenario='S3_recalibration', threshold=0.0,
                           n_class_thresholds=int(sum(v != t_re for v in thrs.values())),
                           n_classes_cal=int(len(thrs)))
                rows.append(met)
                for r in per_class_fpr(r_k[eval_idx], pk_all[eval_idx], rej_ck):
                    r.update(dataset=name, partition=part, seed=seed, method='ccr_m7',
                             target_fpr=alpha, scenario='S3_recalibration')
                    pc_rows.append(r)
        print(name, 'p', part, 'done', flush=True)

    df = pd.DataFrame(rows)
    pc = pd.DataFrame(pc_rows)
    df.to_csv(os.path.join(OUT, f'ccr_metrics_{name}.csv'), index=False)
    pc.to_csv(os.path.join(OUT, f'ccr_perclass_{name}.csv'), index=False)

    # Worst-class FPR and spread per (partition, seed, scenario, target_fpr, method)
    worst = (pc.groupby(['dataset', 'scenario', 'target_fpr', 'method', 'partition', 'seed'])
               .agg(worst_class_fpr=('fpr', 'max'),
                    spread_class_fpr=('fpr', lambda x: float(x.max() - x.min())),
                    mean_class_fpr=('fpr', 'mean')).reset_index())
    worst.to_csv(os.path.join(OUT, f'ccr_worst_{name}.csv'), index=False)

    tab = partition_table(df)
    bootstrap_ci(tab, n_boot=10000).to_csv(os.path.join(OUT, f'ccr_ci_{name}.csv'), index=False)
    wtab = (worst.groupby(['dataset', 'scenario', 'target_fpr', 'method', 'partition'])['worst_class_fpr']
                 .mean().reset_index())
    wci = bootstrap_ci(wtab, metrics=['worst_class_fpr'], n_boot=10000)
    wci.to_csv(os.path.join(OUT, f'ccr_worst_ci_{name}.csv'), index=False)

    cmp = paired_compare(tab, 'ccr_m7', 'm7_global', n_boot=10000)
    cmp['pair'] = 'ccr_m7-vs-m7_global'
    wcmp = paired_compare(wtab, 'ccr_m7', 'm7_global', metrics=['worst_class_fpr'], n_boot=10000)
    wcmp['pair'] = 'ccr_m7-vs-m7_global'
    pd.concat([cmp, wcmp], ignore_index=True).to_csv(os.path.join(OUT, f'ccr_tests_{name}.csv'), index=False)
    print('WROTE', name, flush=True)


if __name__ == '__main__':
    for n in DATASETS:
        run_dataset(n)
