"""X-IIoTID diagnosis matrix (v5 metrics, MSP + Energy, 1 partition x 1 seed).

Compares leakage control and split strategy to explain the contradiction between
Phase-1 (AUROC 0.187/0.206) and audit-v4 (AUROC ~0.998).
Run: python src/diagnose_xiiotid_v5.py
"""
import os, json, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import run_audit_v4 as v4
from metrics_v5 import evaluate_v5

LABEL_LEAK = ["class2", "class3", "__dt"]
TIME_IP = ["Date", "Timestamp", "Scr_IP", "Des_IP"]
FULL_DROP = ["Date", "Timestamp", "Scr_IP", "Des_IP", "Scr_port", "Des_port",
             "__dt", "class2", "class3"]

# Use one chronological partition with known classes supported in both windows
KNOWN = ["Normal", "RDOS", "BruteForce", "Exfiltration", "C&C"]
UNKNOWN = ["insider_malcious", "Modbus_register_reading", "Dictionary",
           "fuzzing", "Reverse_shell", "crypto-ransomware"]
BENIGN = "Normal"
SEED = 42
ALPHA = 0.10


def prep(tr_raw, te_raw, known, unknown, drop_cols, seed, cap_n=None, dedup=False):
    tr = v4.clean_df(tr_raw, drop_cols=drop_cols)
    te = v4.clean_df(te_raw, drop_cols=drop_cols)
    if cap_n:
        tr = v4.cap_df(tr, "label", cap_n, seed)
        te = v4.cap_df(te, "label", cap_n, seed)
    # dedup: remove exact feature-duplicates between train and test
    feat = [c for c in tr.columns if c != "label" and c in te.columns]
    if dedup:
        te = te.merge(tr[feat].drop_duplicates(), on=feat, how="left", indicator=True)
        te = te[te["_merge"] == "left_only"].drop(columns=["_merge"]).reset_index(drop=True)
    tr = tr[tr["label"].isin(known)].reset_index(drop=True)
    te = te[te["label"].isin(set(known) | set(unknown))].reset_index(drop=True)
    return tr, te


def one_config(name, tr_raw, te_raw, drop_cols, cap_n=None, dedup=False):
    tr_k, te = prep(tr_raw, te_raw, KNOWN, UNKNOWN, drop_cols, SEED, cap_n, dedup)
    te_k = te[te["label"].isin(KNOWN)].reset_index(drop=True)
    te_u = te[te["label"].isin(UNKNOWN)].reset_index(drop=True)
    try:
        X_fit, X_cal, y_fit, y_cal = train_test_split(
            tr_k.drop(columns="label"), tr_k["label"], test_size=0.2,
            random_state=SEED, stratify=tr_k["label"])
    except ValueError:
        X_fit, X_cal, y_fit, y_cal = train_test_split(
            tr_k.drop(columns="label"), tr_k["label"], test_size=0.2, random_state=SEED)
    pre = v4.build_pre(X_fit)
    Xf = pre.fit_transform(X_fit).astype(np.float32)
    Xc = pre.transform(X_cal).astype(np.float32)
    Xk = pre.transform(te_k.drop(columns="label")).astype(np.float32)
    Xu = pre.transform(te_u.drop(columns="label")).astype(np.float32)
    yk, yu = te_k["label"].values, te_u["label"].values
    score_sets, _, _ = v4.mlp_scores(Xf, y_fit.values, Xc, Xk, Xu, KNOWN, SEED)
    out = dict(config=name, n_features=Xf.shape[1], n_train=len(Xf),
               n_test_known=len(Xk), n_test_unknown=len(Xu),
               test_known_labels=te_k["label"].value_counts().to_dict(),
               test_unknown_labels=te_u["label"].value_counts().to_dict())
    for mname, (sc, sk, su, pk_m, pu_m) in score_sets.items():
        # score orientation: larger = more unknown; msp/energy are 1-p / -logsumexp
        y = np.r_[np.zeros(len(sk)), np.ones(len(su))]
        s = np.r_[sk, su]
        auroc = float(roc_auc_score(y, s))
        thr = float(np.quantile(sc, 1 - ALPHA))
        m = evaluate_v5(sc, sk, su, yk, yu, pk_m, pu_m, KNOWN, BENIGN, thr, has_class_pred=True)
        out[mname + '_auroc'] = auroc
        out[mname + '_fpr_emp'] = m['known_reject_fpr']
        out[mname + '_udr'] = m['udr']
        out[mname + '_benign_far'] = m['benign_far_rej']
    print(name, 'd=', Xf.shape[1], 'msp_auc=', round(out['msp_auroc'], 4),
          'energy_auc=', round(out['energy_auroc'], 4), 'msp_udr=', round(out['msp_udr'], 4), flush=True)
    return out


def main():
    d, drop_cols, _parts, benign, _ = v4.load_xiiotid()
    cut = int(len(d) * 0.6)
    tr_chron, te_chron = d.iloc[:cut].copy(), d.iloc[cut:].copy()
    rng = np.random.RandomState(SEED)
    idx = rng.permutation(len(d))
    tr_rand, te_rand = d.iloc[idx[:cut]].copy(), d.iloc[idx[cut:]].copy()
    configs = [
        ('A_chron_full_drop', tr_chron, te_chron, FULL_DROP, None, False),
        ('B_chron_no_drop_v4', tr_chron, te_chron, (), None, False),
        ('C_chron_drop_label_cols', tr_chron, te_chron, LABEL_LEAK, None, False),
        ('D_chron_drop_time_ip', tr_chron, te_chron, TIME_IP, None, False),
        ('E_rand_full_drop', tr_rand, te_rand, FULL_DROP, None, False),
        ('F_chron_full_drop_dedup', tr_chron, te_chron, FULL_DROP, None, True),
    ]
    rows = []
    for args in configs:
        rows.append(one_config(*args))
    res = os.path.join(os.path.dirname(__file__), '..', 'results', 'diagnosis_xiiotid_v5')
    os.makedirs(res, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(res, 'diagnosis_matrix_xiiotid.csv'), index=False)
    with open(os.path.join(res, 'diagnosis_matrix_xiiotid.json'), 'w') as f:
        json.dump(rows, f, indent=2, default=str)
    print('WROTE diagnosis_matrix_xiiotid.csv', flush=True)


if __name__ == '__main__':
    main()
