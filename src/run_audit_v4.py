"""Phase-2 audit pipeline: coherent 3-dataset evaluation with corrected metrics.

Run per dataset:
    python run_audit_v4.py --dataset unsw
    python run_audit_v4.py --dataset cicids_day
    python run_audit_v4.py --dataset xiiotid

Outputs go to Experiment/results/audit_v4_*.
"""
import argparse, json, os, warnings
import numpy as np, pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from scipy.stats import t as tdist, wilcoxon
from scipy.stats import ttest_rel, sem as scipy_sem
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
warnings.filterwarnings("ignore")

SEEDS = [42, 43, 44, 45, 46]
RES = r"D:\Materi\S3\proposal revisi\Journal International\JOIV\Draft Q1\Experiment\results\audit_v4"
os.makedirs(RES, exist_ok=True)


# ---------- helpers ----------
class MLP(nn.Module):
    def __init__(self, d, nc):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, nc))
    def forward(self, x): return self.net(x)


class AE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
                                 nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, d))
    def forward(self, x): return self.net(x)


def train_mlp(X, y, classes, seed, epochs=15):
    torch.manual_seed(seed); np.random.seed(seed)
    c2i = {c: i for i, c in enumerate(classes)}
    yi = np.array([c2i[v] for v in y])
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(yi, dtype=torch.long))
    dl = DataLoader(ds, batch_size=1024, shuffle=True)
    model = MLP(X.shape[1], len(classes))
    cnt = np.bincount(yi, minlength=len(classes)).astype(float)
    w = cnt.sum() / (len(classes) * np.maximum(cnt, 1))
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        model.train()
        for xb, yb in dl:
            opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); opt.step()
    model.eval(); return model


def infer(model, X):
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), 4096):
            outs.append(model(torch.tensor(X[i:i+4096], dtype=torch.float32)).cpu().numpy())
    logits = np.concatenate(outs)
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return logits, e / e.sum(axis=1, keepdims=True)


def energy(logits):
    return -(np.log(np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1) + 1e-12)
             + logits.max(axis=1))


def build_pre(X_train, max_onehot_card=50):
    """Build preprocessor. High-cardinality categoricals are frequency-encoded to avoid OOM."""
    cat = [c for c in X_train.columns if not pd.api.types.is_numeric_dtype(X_train[c])]
    num = [c for c in X_train.columns if c not in cat]
    low_cat, high_cat = [], []
    for c in cat:
        if X_train[c].nunique(dropna=False) <= max_onehot_card:
            low_cat.append(c)
        else:
            high_cat.append(c)
    X = X_train.copy()
    for c in high_cat:
        freq = X[c].value_counts(normalize=True)
        X[c] = X[c].map(freq).fillna(0.0).astype(np.float32)
        num.append(c)
    tr = []
    if low_cat:
        tr.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), low_cat))
    if num:
        tr.append(("num", StandardScaler(), num))
    # return transformer and the transformed training frame info via a wrapper
    ct = ColumnTransformer(tr, remainder="drop")

    class Pre:
        def __init__(self, ct, high_cat):
            self.ct = ct
            self.high_cat = high_cat
            self.freq_maps = {}
        def fit(self, X_in):
            Xp = X_in.copy()
            for c in self.high_cat:
                self.freq_maps[c] = Xp[c].value_counts(normalize=True)
                Xp[c] = Xp[c].map(self.freq_maps[c]).fillna(0.0).astype(np.float32)
            self.ct.fit(Xp)
            return self
        def transform(self, X_in):
            Xp = X_in.copy()
            for c in self.high_cat:
                Xp[c] = Xp[c].map(self.freq_maps[c]).fillna(0.0).astype(np.float32)
            return self.ct.transform(Xp)
        def fit_transform(self, X_in):
            self.fit(X_in)
            return self.transform(X_in)
    return Pre(ct, high_cat)


def clean_df(df, label_col="label", drop_cols=()):
    df = df.copy()
    for c in drop_cols:
        if c in df.columns: df = df.drop(columns=[c])
    df.columns = [c.strip() for c in df.columns]
    for c in df.columns:
        if c == label_col: continue
        if df[c].dtype == object or str(df[c].dtype).startswith("string"):
            s = df[c].astype(str).str.strip().replace({"-": np.nan, "": np.nan, "nan": np.nan, "None": np.nan, "<NA>": np.nan})
            conv = pd.to_numeric(s, errors="coerce")
            if s.notna().sum() > 0 and conv.notna().sum() >= max(10, int(0.7 * s.notna().sum())):
                df[c] = conv
            else:
                df[c] = s.fillna("missing").astype(str)
    num = df.select_dtypes(include=[np.number]).columns
    df[num] = df[num].replace([np.inf, -np.inf], np.nan)
    for c in num:
        if df[c].isna().any(): df[c] = df[c].fillna(0 if pd.isna(df[c].median()) else df[c].median())
    for c in df.columns:
        if c != label_col and (df[c].dtype == object or str(df[c].dtype).startswith("string")):
            df[c] = df[c].fillna("missing").astype(str)
    return df.drop_duplicates().reset_index(drop=True)


def cap_df(df, label, n, seed):
    if n is None: return df
    parts = [g.sample(n=min(n, len(g)), random_state=seed) for _, g in df.groupby(label)]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def split_clean(tr_raw, te_raw, known, unknown, cap_n, seed):
    tr = clean_df(tr_raw); te = clean_df(te_raw)
    tr = cap_df(tr, "label", cap_n, seed); te = cap_df(te, "label", cap_n, seed)
    keep = set(known) | set(unknown)
    tr = tr[tr["label"].isin(known)].copy()
    te = te[te["label"].isin(keep)].copy()
    feat = [c for c in tr.columns if c != "label"]
    feat = [c for c in feat if c in te.columns]
    tr, te = tr[feat + ["label"]], te[feat + ["label"]]
    n0 = len(te)
    te = te.merge(tr.drop_duplicates(), on=feat + ["label"], how="left", indicator=True)
    te = te[te["_merge"] == "left_only"].drop(columns=["_merge"])
    te = te.merge(tr[feat].drop_duplicates(), on=feat, how="left", indicator=True)
    te = te[te["_merge"] == "left_only"].drop(columns=["_merge"]).drop_duplicates().reset_index(drop=True)
    tr_k = tr[tr["label"].isin(known)].reset_index(drop=True)
    te_k = te[te["label"].isin(known)].reset_index(drop=True)
    te_u = te[te["label"].isin(unknown)].reset_index(drop=True)
    stats = dict(train_known=len(tr_k), test_known=len(te_k), test_unknown=len(te_u),
                 removed_overlap=n0 - len(te), test_known_labels=te_k["label"].value_counts().to_dict(),
                 test_unknown_labels=te_u["label"].value_counts().to_dict())
    return tr_k, te_k, te_u, stats


# ---------- scores ----------
def mlp_scores(X_fit, y_fit, X_cal, X_k, X_u, classes, seed):
    model = train_mlp(X_fit, y_fit, classes, seed)
    Lc, Pc = infer(model, X_cal); Lk, Pk = infer(model, X_k); Lu, Pu = infer(model, X_u)
    pred_k = np.array(classes)[Pk.argmax(1)]; pred_u = np.array(classes)[Pu.argmax(1)]
    return {
        "msp": (1 - Pc.max(1), 1 - Pk.max(1), 1 - Pu.max(1), pred_k, pred_u),
        "energy": (energy(Lc), energy(Lk), energy(Lu), pred_k, pred_u),
    }, pred_k, pred_u


def maha_scores(X_fit, y_fit, X_cal, X_k, X_u, classes):
    means, invs = {}, {}
    d = X_fit.shape[1]
    for c in classes:
        Z = X_fit[y_fit == c]
        if len(Z) < 2: Z = X_fit
        mu = Z.mean(0); cov = np.cov(Z, rowvar=False)
        cov = np.atleast_2d(cov) + np.eye(d) * 1e-3
        means[c] = mu; invs[c] = np.linalg.inv(cov)
    def sc(X):
        vals = []
        for c in classes:
            z = X - means[c]
            vals.append(np.einsum("ij,jk,ik->i", z, invs[c], z))
        return np.sqrt(np.min(np.stack(vals, 1), axis=1))
    def pred(X):
        vals = []
        for c in classes:
            z = X - means[c]
            vals.append(np.einsum("ij,jk,ik->i", z, invs[c], z))
        return np.array(classes)[np.argmin(np.stack(vals, 1), axis=1)]
    return {"maha": (sc(X_cal), sc(X_k), sc(X_u), pred(X_k), pred(X_u))}


def knn_scores(X_fit, y_fit, X_cal, X_k, X_u, seed):
    idx = np.random.RandomState(seed).choice(len(X_fit), min(5000, len(X_fit)), replace=False)
    nn = NearestNeighbors(n_neighbors=1).fit(X_fit[idx])
    def sc(X): return nn.kneighbors(X, return_distance=True)[0].ravel()
    lbl = y_fit[idx]
    def pred(X): return lbl[nn.kneighbors(X, return_distance=False).ravel()]
    return {"knn": (sc(X_cal), sc(X_k), sc(X_u), pred(X_k), pred(X_u))}


def ae_scores(X_fit, X_cal, X_k, X_u, seed):
    torch.manual_seed(seed)
    d = X_fit.shape[1]
    model = AE(d)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ds = DataLoader(TensorDataset(torch.tensor(X_fit, dtype=torch.float32)), batch_size=1024, shuffle=True)
    for _ in range(10):
        for (xb,) in ds:
            opt.zero_grad(); rec = model(xb); loss = ((rec - xb) ** 2).mean(); loss.backward(); opt.step()
    def sc(X):
        with torch.no_grad():
            outs = [((model(torch.tensor(X[i:i+4096], dtype=torch.float32)) - torch.tensor(X[i:i+4096], dtype=torch.float32)) ** 2).mean(1).numpy()
                    for i in range(0, len(X), 4096)]
        return np.concatenate(outs)
    dummy_k = np.array(["unknown"] * len(X_k)); dummy_u = np.array(["unknown"] * len(X_u))
    return {"ae": (sc(X_cal), sc(X_k), sc(X_u), dummy_k, dummy_u)}


# ---------- metrics ----------
def evaluate(s_c, s_k, s_u, y_k, y_u, pk, pu, classes, benign, thr, has_class_pred=True):
    ak, au = s_k <= thr, s_u <= thr
    macro_labels = np.unique(y_k[ak])
    if len(macro_labels) >= 2 and has_class_pred:
        macro = f1_score(y_k[ak], pk[ak], labels=macro_labels, average="macro", zero_division=0)
        bal = balanced_accuracy_score(y_k[ak], pk[ak])
    elif has_class_pred:
        macro, bal = np.nan, (float((y_k[ak] == pk[ak]).mean()) if ak.sum() else np.nan)
    else:
        macro, bal = np.nan, np.nan
    yau = np.r_[np.zeros(len(s_k)), np.ones(len(s_u))]
    sau = np.r_[s_k, s_u]
    auroc = roc_auc_score(yau, sau) if len(np.unique(yau)) == 2 else np.nan
    oscr = float(np.mean((y_k == pk) & ak)) if has_class_pred else float(ak.mean())
    # FPR at 95% unknown rejection (TPR95 for the unknown-vs-known task)
    tpr95_thr = float(np.quantile(s_u, 0.95))
    fpr_at_tpr95 = float(np.mean(s_k >= tpr95_thr))
    # operational alert: rejected OR assigned to an attack class (when class predictions exist)
    if has_class_pred:
        alert_k = (~ak) | (pk != benign)
        alert_u = (~au) | (pu != benign)
    else:
        # AE has no class head: alert only by rejection
        alert_k, alert_u = ~ak, ~au
    bmask = np.asarray(y_k) == benign
    bfar = float(alert_k[bmask].mean()) if bmask.any() else np.nan
    amask_k = ~bmask
    adv_true = np.r_[amask_k, np.ones(len(s_u), dtype=bool)]
    adv_pred = np.r_[alert_k, alert_u]
    adr = float(adv_pred[adv_true].mean()) if adv_true.any() else np.nan
    return dict(known_reject_fpr=float(1 - ak.mean()), udr=float(1 - au.mean()),
                auroc=float(auroc), oscr=oscr, macro_f1=float(macro), bal_acc=float(bal),
                benign_far=bfar, attack_det_rate=adr, fpr_at_tpr95=fpr_at_tpr95,
                coverage_known=float(ak.mean()), n_known=len(s_k), n_unknown=len(s_u))


def mmd_shallow(A, B, subset=1024, seed=0):
    rs = np.random.RandomState(seed)
    A = A[rs.choice(len(A), min(subset, len(A)), replace=False)].astype(np.float32)
    B = B[rs.choice(len(B), min(subset, len(B)), replace=False)].astype(np.float32)
    Z = np.vstack([A, B]).astype(np.float32)
    sidx = rs.choice(len(Z), min(512, len(Z)), replace=False)
    Zs = Z[sidx]
    d2s = ((Zs[:, None, :] - Zs[None, :, :]) ** 2).sum(2)
    sig = np.median(d2s[d2s > 0]) ** 0.5 or 1.0
    def mean_k(X, Y):
        total = 0.0; nblk = 0
        for i in range(0, len(X), 256):
            xb = X[i:i+256]
            d2 = ((xb[:, None, :] - Y[None, :, :]) ** 2).sum(2)
            total += np.exp(-d2 / (2 * sig ** 2)).sum(); nblk += d2.size
        return total / nblk
    n = len(A); X, Y = Z[:n], Z[n:]
    return float(mean_k(X, X) + mean_k(Y, Y) - 2 * mean_k(X, Y))


# ---------- datasets ----------
def load_unsw():
    base = r"C:\Users\Admin\S3\PROJECT\Model UNSW-Nb15\a part of training and testing set"
    tr = pd.read_csv(os.path.join(base, "UNSW_NB15_training-set.csv"))
    te = pd.read_csv(os.path.join(base, "UNSW_NB15_testing-set.csv"))
    for d in (tr, te):
        if "id" in d: d.drop(columns=["id"], inplace=True)
        if "label" in d: d.drop(columns=["label"], inplace=True)
        d.rename(columns={"attack_cat": "label"}, inplace=True)
    parts = [
        (["Normal", "Generic", "Exploits", "DoS", "Reconnaissance"], ["Fuzzers", "Backdoor", "Analysis", "Shellcode", "Worms"]),
        (["Normal", "Fuzzers", "Backdoor", "Analysis", "Shellcode"], ["Generic", "Exploits", "DoS", "Reconnaissance", "Worms"]),
        (["Normal", "Generic", "Fuzzers", "Worms", "Shellcode"], ["Exploits", "DoS", "Reconnaissance", "Backdoor", "Analysis"]),
    ]
    return tr, te, parts, "Normal", None


def load_cicids_day():
    base = r"C:\Users\Admin\S3\Data\CICIDS2017"
    skip = {"Flow ID", "Source IP", "Destination IP", "Timestamp"}
    dfs = []
    for f in sorted(os.listdir(base)):
        if not f.endswith(".csv"): continue
        path = os.path.join(base, f)
        raw_cols = pd.read_csv(path, nrows=0).columns.tolist()
        stripped = [str(c).strip() for c in raw_cols]
        usecols = [orig for orig, s in zip(raw_cols, stripped) if s not in skip]
        dtype = {orig: "float32" for orig, s in zip(raw_cols, stripped)
                 if s not in skip and s != "Label"}
        try:
            d = pd.read_csv(path, usecols=usecols, dtype=dtype, low_memory=False)
        except (ValueError, TypeError):
            d = pd.read_csv(path, usecols=usecols, low_memory=False)
        d.columns = [str(c).strip() for c in d.columns]
        d["__source_file"] = f
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True).rename(columns={"Label": "label"})
    df["label"] = df["label"].astype(str).str.strip()
    df.loc[df["label"].str.contains("Brute Force", na=False), "label"] = "WebAttack-BruteForce"
    df.loc[df["label"].str.contains("XSS", na=False), "label"] = "WebAttack-XSS"
    df.loc[df["label"].str.contains("Sql Injection", na=False), "label"] = "WebAttack-SqlInjection"
    known_pool = ["BENIGN", "DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest",
                  "FTP-Patator", "SSH-Patator", "Heartbleed", "Infiltration",
                  "WebAttack-BruteForce", "WebAttack-XSS", "WebAttack-SqlInjection"]
    parts = [
        (["BENIGN", "DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest",
          "FTP-Patator", "SSH-Patator", "Heartbleed", "Infiltration",
          "WebAttack-BruteForce", "WebAttack-XSS", "WebAttack-SqlInjection"], ["DDoS", "PortScan", "Bot"]),
        (["BENIGN", "DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest",
          "FTP-Patator", "SSH-Patator", "Infiltration", "WebAttack-XSS", "WebAttack-SqlInjection"],
         ["DDoS", "PortScan", "Bot", "WebAttack-BruteForce", "Heartbleed"]),
        (["BENIGN", "DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest",
          "FTP-Patator", "SSH-Patator", "Heartbleed", "WebAttack-BruteForce", "WebAttack-XSS"],
         ["DDoS", "PortScan", "Bot", "Infiltration", "WebAttack-SqlInjection"]),
    ]
    return df, None, parts, "BENIGN", known_pool


def load_xiiotid():
    f = r"C:\Users\Admin\S3\Data\X-IIoTID\X-IIoTID dataset.csv"
    d = pd.read_csv(f, low_memory=False).rename(columns={"class1": "label"})
    d["label"] = d["label"].astype(str).str.strip()
    d["__dt"] = pd.to_datetime(d["Date"], errors="coerce")
    d = d.sort_values("__dt").reset_index(drop=True)
    parts = [
        (["Normal", "RDOS", "Scanning_vulnerability", "Generic_scanning", "BruteForce",
          "MQTT_cloud_broker_subscription", "Discovering_resources"],
         ["Exfiltration", "insider_malcious", "Modbus_register_reading", "False_data_injection", "C&C",
          "Dictionary", "TCP Relay", "fuzzing", "Reverse_shell", "crypto-ransomware", "MitM", "Fake_notification"]),
        (["Normal", "RDOS", "BruteForce", "Scanning_vulnerability", "Generic_scanning"],
         ["Exfiltration", "insider_malcious", "Modbus_register_reading", "False_data_injection", "C&C",
          "Dictionary", "TCP Relay", "fuzzing", "Reverse_shell", "crypto-ransomware", "MitM", "Fake_notification",
          "MQTT_cloud_broker_subscription", "Discovering_resources"]),
        (["Normal", "RDOS", "BruteForce", "Exfiltration", "C&C"],
         ["Scanning_vulnerability", "Generic_scanning", "MQTT_cloud_broker_subscription", "Discovering_resources",
          "insider_malcious", "Modbus_register_reading", "False_data_injection", "Dictionary", "TCP Relay",
          "fuzzing", "Reverse_shell", "crypto-ransomware", "MitM", "Fake_notification"]),
    ]
    drop = ["Date", "Timestamp", "Scr_IP", "Des_IP", "Scr_port", "Des_port", "__dt", "class2", "class3"]
    return d, drop, parts, "Normal", None


def make_cicids_partition(df, known, unknown, seed):
    mon_tue_wed = {"Monday-WorkingHours.pcap_ISCX.csv", "Tuesday-WorkingHours.pcap_ISCX.csv",
                   "Wednesday-workingHours.pcap_ISCX.csv"}
    thu = {"Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
           "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv"}
    fri = {"Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
           "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv", "Friday-WorkingHours-Morning.pcap_ISCX.csv"}
    base = df[df["__source_file"].isin(mon_tue_wed) & df["label"].isin(known)].drop(columns="__source_file")
    thu_df = df[df["__source_file"].isin(thu) & df["label"].isin(set(known) | set(unknown))].copy()
    thuk = thu_df[thu_df["label"].isin(known)]
    tr_thu = thuk.groupby("label", group_keys=False).sample(frac=0.6, random_state=seed)
    te_thu = thuk.drop(tr_thu.index)
    te_unk_thu = thu_df[thu_df["label"].isin(unknown)]
    fri_df = df[df["__source_file"].isin(fri) & df["label"].isin(set(known) | set(unknown))].drop(columns="__source_file")
    tr = pd.concat([base, tr_thu.drop(columns="__source_file")], ignore_index=True)
    te = pd.concat([te_thu.drop(columns="__source_file"), te_unk_thu.drop(columns="__source_file"), fri_df], ignore_index=True)
    return tr, te


# ---------- main ----------
def run_dataset(name):
    if name == "unsw":
        tr0, te0, parts, benign, extra = load_unsw(); drop_cols = ()
    elif name == "cicids_day":
        tr0, te0, parts, benign, _ = load_cicids_day(); drop_cols = ("Flow ID", "Source IP", "Destination IP", "Timestamp")
    elif name == "xiiotid":
        tr0, drop_cols, parts, benign, _ = load_xiiotid(); te0 = None
    else:
        raise ValueError(name)
    rows, stats_all, shifts = [], [], []
    for pi, (known, unknown) in enumerate(parts):
        for seed in SEEDS:
            if name == "cicids_day":
                tr_raw, te_raw = make_cicids_partition(tr0, known, unknown, seed)
            elif name == "xiiotid":
                cut = int(len(tr0) * 0.6); tr_raw, te_raw = tr0.iloc[:cut].copy(), tr0.iloc[cut:].copy()
            else:
                tr_raw, te_raw = tr0.copy(), te0.copy()
            tr_k, te_k, te_u, st = split_clean(tr_raw, te_raw, known, unknown, None if name != "cicids_day" else 30000, seed)
            st.update(dataset=name, partition=pi, seed=seed, known=known, unknown=unknown)
            stats_all.append(st)
            try:
                X_fit, X_cal, y_fit, y_cal = train_test_split(
                    tr_k.drop(columns="label"), tr_k["label"], test_size=0.2,
                    random_state=seed, stratify=tr_k["label"])
            except ValueError:
                X_fit, X_cal, y_fit, y_cal = train_test_split(
                    tr_k.drop(columns="label"), tr_k["label"], test_size=0.2,
                    random_state=seed)
            pre = build_pre(X_fit)
            Xf = pre.fit_transform(X_fit).astype(np.float32); Xc = pre.transform(X_cal).astype(np.float32)
            Xk = pre.transform(te_k.drop(columns="label")).astype(np.float32)
            Xu = pre.transform(te_u.drop(columns="label")).astype(np.float32)
            yk, yu = te_k["label"].values, te_u["label"].values
            classes = list(known)
            score_sets, pk, pu = mlp_scores(Xf, y_fit.values, Xc, Xk, Xu, classes, seed)
            score_sets.update(maha_scores(Xf, y_fit.values, Xc, Xk, Xu, classes))
            # cap autoencoder input for runtime
            if len(Xf) > 60000:
                ix = np.random.RandomState(seed).choice(len(Xf), 60000, replace=False)
                score_sets.update(ae_scores(Xf[ix], Xc, Xk, Xu, seed))
            else:
                score_sets.update(ae_scores(Xf, Xc, Xk, Xu, seed))
            score_sets.update(knn_scores(Xf, y_fit.values, Xc, Xk, Xu, seed))
            # 10% labeled target-known slice for S3, reused across methods within a seed
            all_idx = np.arange(len(yk))
            try:
                cal_idx, eval_idx = train_test_split(all_idx, test_size=0.10,
                                                     random_state=seed + 1000, stratify=yk)
            except ValueError:
                cal_idx, eval_idx = train_test_split(all_idx, test_size=0.10,
                                                     random_state=seed + 1000)
            for mname, (sc, sk, su, pk_m, pu_m) in score_sets.items():
                has_class = mname != "ae"
                for alpha in (0.05, 0.10):
                    thr = float(np.quantile(sc, 1 - alpha))
                    m = evaluate(sc, sk, su, yk, yu, pk_m, pu_m, classes, benign, thr, has_class)
                    m.update(dataset=name, partition=pi, seed=seed, method=mname, target_fpr=alpha,
                             scenario="S1_open_world", threshold=thr)
                    rows.append(m)
                    thr_re = float(np.quantile(sk[cal_idx], 1 - alpha))
                    m_re = evaluate(sc, sk[eval_idx], su, yk[eval_idx], yu,
                                    pk_m[eval_idx], pu_m, classes, benign, thr_re, has_class)
                    m_re.update(dataset=name, partition=pi, seed=seed, method=mname,
                                target_fpr=alpha, scenario="S3_recalibration", threshold=thr_re)
                    rows.append(m_re)
            if seed == SEEDS[0]:
                shifts.append(dict(dataset=name, partition=pi,
                                   mmd_known_train_vs_known_test=mmd_shallow(Xf, Xk, seed=seed),
                                   mmd_known_train_vs_unknown_test=mmd_shallow(Xf, Xu, seed=seed),
                                   test_known_label_count=len(st["test_known_labels"])))
            print(f"{name} p{pi} seed={seed} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, f"metrics_{name}.csv"), index=False)
    with open(os.path.join(RES, f"stats_{name}.json"), "w") as f:
        json.dump({"splits": stats_all, "shift": shifts}, f, indent=2, default=str)
    # aggregate over partition x seed
    num = ["known_reject_fpr", "udr", "auroc", "oscr", "macro_f1", "bal_acc", "benign_far",
           "attack_det_rate", "fpr_at_tpr95"]
    g = df.groupby(["dataset", "method", "target_fpr", "scenario"])
    agg = g[num].agg(["mean", "std"]).reset_index()
    agg.columns = ["_".join([c for c in col if c]).strip("_") for col in agg.columns.values]
    # 95% CI over partition x seed runs
    ci_rows = []
    for keys, sub in df.groupby(["dataset", "method", "target_fpr", "scenario"]):
        for col in num:
            v = sub[col].dropna().values
            if len(v) > 1:
                lo, hi = tdist.interval(0.95, len(v) - 1, loc=v.mean(), scale=scipy_sem(v))
            else: lo = hi = np.nan
            ci_rows.append(dict(dataset=keys[0], method=keys[1], target_fpr=keys[2],
                                scenario=keys[3], metric=col, n=len(v), mean=v.mean(),
                                ci_low=lo, ci_high=hi))
    pd.DataFrame(ci_rows).to_csv(os.path.join(RES, f"ci_{name}.csv"), index=False)
    # paired MSP vs energy across partitions x seeds, per scenario
    test_rows = []
    for scenario in ("S1_open_world", "S3_recalibration"):
        for alpha in (0.05, 0.10):
            a = df[(df.method == "msp") & (df.target_fpr == alpha) &
                   (df.scenario == scenario)].sort_values(["partition", "seed"])
            b = df[(df.method == "energy") & (df.target_fpr == alpha) &
                   (df.scenario == scenario)].sort_values(["partition", "seed"])
            if len(a) == len(b):
                for col in ("auroc", "udr", "oscr", "fpr_at_tpr95"):
                    d = a[col].values - b[col].values
                    d = d[~np.isnan(d)]
                    try: p = wilcoxon(d).pvalue
                    except Exception: p = np.nan
                    test_rows.append(dict(dataset=name, scenario=scenario, target_fpr=alpha,
                                          metric=col, msp_minus_energy_mean=float(d.mean()),
                                          p_wilcoxon=float(p)))
    pd.DataFrame(test_rows).to_csv(os.path.join(RES, f"tests_{name}.csv"), index=False)
    agg.to_csv(os.path.join(RES, f"summary_{name}.csv"), index=False)
    print(f"WROTE {name}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True)
    run_dataset(ap.parse_args().dataset)
