import json, os, time, warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

BASE = r"C:\Users\Admin\jejen3180\Literatur\Scopus\IDS\NOVELTY_EXPERIMENT"
TRAIN_CSV = r"C:\Users\Admin\S3\PROJECT\Model UNSW-Nb15\a part of training and testing set\UNSW_NB15_training-set.csv"
TEST_CSV  = r"C:\Users\Admin\S3\PROJECT\Model UNSW-Nb15\a part of training and testing set\UNSW_NB15_testing-set.csv"
RESULTS = os.path.join(BASE, 'results')

KNOWN = ['Normal','Generic','Exploits','DoS','Reconnaissance']
UNKNOWN = ['Fuzzers','Backdoor','Analysis','Shellcode','Worms']
CAT_COLS = ['proto','service','state']
LABEL = 'attack_cat'
SEEDS = [42,43,44,45,46]


def load_and_clean():
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    for df in (train, test):
        if 'id' in df.columns:
            df.drop(columns=['id'], inplace=True)
    train = train.drop_duplicates().reset_index(drop=True)
    test = test.drop_duplicates().reset_index(drop=True)
    n_test_before = len(test)
    # remove test rows whose full row appears in train
    feat_label_cols = list(train.columns)
    merged = test.merge(train[feat_label_cols].drop_duplicates(), on=feat_label_cols, how='left', indicator=True)
    test = merged[merged['_merge'] == 'left_only'].drop(columns=['_merge']).copy()
    n_after_full = len(test)
    # remove feature-only overlap (strict anti-memorization)
    feat_cols = [c for c in train.columns if c not in ['attack_cat', 'label']]
    feat_overlap = test.merge(train[feat_cols].drop_duplicates(), on=feat_cols, how='left', indicator=True)
    n_feat_overlap = int((feat_overlap['_merge'] == 'both').sum())
    test = feat_overlap[feat_overlap['_merge'] == 'left_only'].drop(columns=['_merge']).copy()
    test = test.drop_duplicates().reset_index(drop=True)
    stats = {
        'train_rows': len(train),
        'test_rows_clean': len(test),
        'test_rows_before_clean': n_test_before,
        'removed_fullrow_overlap': n_test_before - n_after_full,
        'removed_feat_overlap_test_rows': n_feat_overlap,
        'train_attack_dist': train['attack_cat'].value_counts().to_dict(),
        'test_attack_dist': test['attack_cat'].value_counts().to_dict(),
    }
    return train, test, stats


def split_known_unknown(df, known_list):
    known = df[df[LABEL].isin(known_list)].copy()
    unknown = df[~df[LABEL].isin(known_list)].copy()
    return known, unknown


def build_preprocessor(X_train):
    cat = [c for c in CAT_COLS if c in X_train.columns]
    num = [c for c in X_train.columns if c not in cat]
    pre = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat),
        ('num', StandardScaler(), num),
    ])
    return pre


def get_model(name, seed):
    if name == 'RandomForest':
        return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1, class_weight='balanced_subsample')
    if name == 'HistGradientBoosting':
        return HistGradientBoostingClassifier(max_iter=200, random_state=seed, early_stopping=True, validation_fraction=0.1)
    raise ValueError(name)


def fit_model(name, seed, X_train, y_train):
    pre = build_preprocessor(X_train)
    model = get_model(name, seed)
    pipe = Pipeline([('pre', pre), ('clf', model)])
    t0 = time.time()
    pipe.fit(X_train, y_train)
    return pipe, time.time() - t0


def predict_proba_safe(pipe, X, classes):
    proba = pipe.predict_proba(X)
    clf_classes = list(pipe.named_steps['clf'].classes_)
    out = np.zeros((len(X), len(classes)), dtype=float)
    for i, c in enumerate(classes):
        if c in clf_classes:
            j = clf_classes.index(c)
            out[:, i] = proba[:, j]
    s = out.sum(axis=1, keepdims=True)
    s[s == 0] = 1
    return out / s


def max_prob(proba):
    return proba.max(axis=1)


def conformal_scores(proba, y_true, classes):
    cls_to_i = {c: i for i, c in enumerate(classes)}
    idx = np.array([cls_to_i[y] for y in y_true])
    return 1.0 - proba[np.arange(len(y_true)), idx]


def mondrian_quantiles(proba_cal, y_cal, classes, alpha):
    scores = conformal_scores(proba_cal, y_cal, classes)
    q = {}
    for c in classes:
        mask = (y_cal == c).values
        if mask.sum() == 0:
            q[c] = 1.0
        else:
            sc = scores[mask]
            n = len(sc)
            k = int(np.ceil((n + 1) * (1 - alpha)))
            k = min(max(k, 1), n)
            q[c] = float(np.sort(sc)[k - 1])
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    k = min(max(k, 1), n)
    q['__global__'] = float(np.sort(scores)[k - 1])
    return q


def conformal_accept(proba, pred, classes, qdict):
    cls_to_i = {c: i for i, c in enumerate(classes)}
    idx = np.array([cls_to_i[p] for p in pred])
    nonconf = 1.0 - proba[np.arange(len(pred)), idx]
    thr = np.array([qdict.get(p, qdict['__global__']) for p in pred])
    return nonconf <= thr, nonconf


def eval_known(y_true, y_pred, labels):
    macro = f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)
    bal = balanced_accuracy_score(y_true, y_pred)
    return macro, bal


def eval_open_world(pipe, X_known, y_known, X_unk, classes, method, qdict=None, msp_threshold=None):
    Pk = predict_proba_safe(pipe, X_known, classes)
    Pu = predict_proba_safe(pipe, X_unk, classes)
    pred_k = np.array(classes)[Pk.argmax(axis=1)]
    pred_u = np.array(classes)[Pu.argmax(axis=1)]
    msp_k = max_prob(Pk)
    msp_u = max_prob(Pu)
    if method == 'closed':
        accept_k = np.ones(len(X_known), dtype=bool)
        accept_u = np.ones(len(X_unk), dtype=bool)
        unc_k, unc_u = 1 - msp_k, 1 - msp_u
    elif method == 'msp':
        accept_k = msp_k >= msp_threshold
        accept_u = msp_u >= msp_threshold
        unc_k, unc_u = 1 - msp_k, 1 - msp_u
    elif method == 'conformal':
        accept_k, nc_k = conformal_accept(Pk, pred_k, classes, qdict)
        accept_u, nc_u = conformal_accept(Pu, pred_u, classes, qdict)
        unc_k, unc_u = nc_k, nc_u
    else:
        raise ValueError(method)

    fpr_known_reject = 1.0 - float(accept_k.mean())
    udr = 1.0 - float(accept_u.mean())
    if accept_k.sum() > 0:
        macro, bal = eval_known(y_known[accept_k], pred_k[accept_k], labels=classes)
        known_acc_accepted = float((y_known[accept_k].values == pred_k[accept_k]).mean())
    else:
        macro, bal, known_acc_accepted = 0.0, 0.0, 0.0
    y_au = np.concatenate([np.zeros(len(unc_k)), np.ones(len(unc_u))])
    s_au = np.concatenate([unc_k, unc_u])
    try:
        auroc = roc_auc_score(y_au, s_au)
    except Exception:
        auroc = float('nan')
    return {
        'known_macro_f1': float(macro),
        'known_bal_acc': float(bal),
        'known_acc_accepted': float(known_acc_accepted),
        'coverage_known': float(accept_k.mean()),
        'fpr_known_reject': float(fpr_known_reject),
        'udr_unknown_reject': float(udr),
        'auroc_unk_vs_known': float(auroc),
        'n_known': int(len(X_known)),
        'n_unknown': int(len(X_unk)),
        'n_known_accepted': int(accept_k.sum()),
        'n_unknown_rejected': int((~accept_u).sum()),
    }


def tune_msp_threshold(pipe, X_cal, y_cal, classes, target_fpr=0.05):
    P = predict_proba_safe(pipe, X_cal, classes)
    msp = max_prob(P)
    t = float(np.quantile(msp, target_fpr))
    return t


def main():
    os.makedirs(RESULTS, exist_ok=True)
    train, test, stats = load_and_clean()
    with open(os.path.join(RESULTS, 'data_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)
    print('DATA STATS', json.dumps({k:v for k,v in stats.items() if k!='train_attack_dist' and k!='test_attack_dist'}))

    train_known, train_excluded_unk = split_known_unknown(train, KNOWN)
    test_known, test_unk = split_known_unknown(test, KNOWN)
    # unknown classes intentionally excluded from training (open-world simulation)
    stats['train_known_rows'] = len(train_known)
    stats['train_excluded_unknown_rows'] = len(train_excluded_unk)
    stats['train_excluded_unknown_dist'] = train_excluded_unk[LABEL].value_counts().to_dict()
    stats['test_known_rows'] = len(test_known)
    stats['test_unknown_rows'] = len(test_unk)
    stats['test_unknown_dist'] = test_unk[LABEL].value_counts().to_dict()
    with open(os.path.join(RESULTS, 'data_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)
    print('SPLIT', {k:stats[k] for k in ['train_rows','test_rows_clean','train_known_rows','train_excluded_unknown_rows','test_known_rows','test_unknown_rows']})

    feat_cols = [c for c in train.columns if c not in ['attack_cat', 'label']]
    X_train_full = train_known[feat_cols]
    y_train_full = train_known[LABEL]
    X_test_known = test_known[feat_cols]
    y_test_known = test_known[LABEL]
    X_test_unk = test_unk[feat_cols]

    classes = KNOWN[:]
    rows = []
    for model_name in ['RandomForest', 'HistGradientBoosting']:
        for seed in SEEDS:
            X_fit, X_cal, y_fit, y_cal = train_test_split(
                X_train_full, y_train_full, test_size=0.2, random_state=seed, stratify=y_train_full)
            pipe, fit_s = fit_model(model_name, seed, X_fit, y_fit)

            # S0 closed-set known-only
            Pk = predict_proba_safe(pipe, X_test_known, classes)
            pred_k = np.array(classes)[Pk.argmax(axis=1)]
            macro, bal = eval_known(y_test_known, pred_k, labels=classes)
            rows.append({
                'scenario': 'S0_closed_known', 'model': model_name, 'seed': seed, 'method': 'closed',
                'alpha': '', 'target_fpr': '', 'fit_s': fit_s,
                'known_macro_f1': macro, 'known_bal_acc': bal,
                'known_acc_accepted': float((pred_k == y_test_known.values).mean()),
                'coverage_known': 1.0, 'fpr_known_reject': 0.0, 'udr_unknown_reject': 0.0,
                'auroc_unk_vs_known': float('nan'),
                'n_known': len(X_test_known), 'n_unknown': 0, 'n_cal': len(X_cal), 'n_fit': len(X_fit)
            })

            # S1 open-world
            for target_fpr in [0.01, 0.05, 0.10]:
                t = tune_msp_threshold(pipe, X_cal, y_cal, classes, target_fpr=target_fpr)
                m = eval_open_world(pipe, X_test_known, y_test_known, X_test_unk, classes, method='msp', msp_threshold=t)
                m.update({'scenario': 'S1_open_world', 'model': model_name, 'seed': seed, 'method': 'msp',
                          'alpha': '', 'target_fpr': target_fpr, 'fit_s': fit_s, 'n_cal': len(X_cal), 'n_fit': len(X_fit), 'msp_threshold': t})
                rows.append(m)

                Pcal = predict_proba_safe(pipe, X_cal, classes)
                qdict = mondrian_quantiles(Pcal, y_cal, classes, alpha=target_fpr)
                m2 = eval_open_world(pipe, X_test_known, y_test_known, X_test_unk, classes, method='conformal', qdict=qdict)
                m2.update({'scenario': 'S1_open_world', 'model': model_name, 'seed': seed, 'method': 'conformal',
                          'alpha': target_fpr, 'target_fpr': target_fpr, 'fit_s': fit_s, 'n_cal': len(X_cal), 'n_fit': len(X_fit), 'q_global': qdict['__global__']})
                rows.append(m2)

            # S3 selective recalibration
            X_tcal, X_tremain, y_tcal, y_tremain = train_test_split(
                X_test_known, y_test_known, test_size=0.9, random_state=seed, stratify=y_test_known)
            target_fpr = 0.05
            Pcal = predict_proba_safe(pipe, X_cal, classes)
            q_source = mondrian_quantiles(Pcal, y_cal, classes, alpha=target_fpr)
            m_no = eval_open_world(pipe, X_tremain, y_tremain, X_test_unk, classes, method='conformal', qdict=q_source)
            m_no.update({'scenario': 'S3_recalibration', 'model': model_name, 'seed': seed, 'method': 'conformal_no_adapt',
                         'alpha': target_fpr, 'target_fpr': target_fpr, 'fit_s': fit_s, 'n_cal': len(X_cal), 'n_tcal': len(X_tcal), 'n_fit': len(X_fit)})
            rows.append(m_no)

            Ptcal = predict_proba_safe(pipe, X_tcal, classes)
            q_target = mondrian_quantiles(Ptcal, y_tcal, classes, alpha=target_fpr)
            m_ad = eval_open_world(pipe, X_tremain, y_tremain, X_test_unk, classes, method='conformal', qdict=q_target)
            m_ad.update({'scenario': 'S3_recalibration', 'model': model_name, 'seed': seed, 'method': 'conformal_recalibrated',
                         'alpha': target_fpr, 'target_fpr': target_fpr, 'fit_s': fit_s, 'n_cal': len(X_cal), 'n_tcal': len(X_tcal), 'n_fit': len(X_fit)})
            rows.append(m_ad)

            t_src = tune_msp_threshold(pipe, X_cal, y_cal, classes, target_fpr=target_fpr)
            m_msp_no = eval_open_world(pipe, X_tremain, y_tremain, X_test_unk, classes, method='msp', msp_threshold=t_src)
            m_msp_no.update({'scenario': 'S3_recalibration', 'model': model_name, 'seed': seed, 'method': 'msp_no_adapt',
                             'alpha': '', 'target_fpr': target_fpr, 'fit_s': fit_s, 'n_cal': len(X_cal), 'n_tcal': len(X_tcal), 'n_fit': len(X_fit)})
            rows.append(m_msp_no)

            t_tgt = tune_msp_threshold(pipe, X_tcal, y_tcal, classes, target_fpr=target_fpr)
            m_msp_ad = eval_open_world(pipe, X_tremain, y_tremain, X_test_unk, classes, method='msp', msp_threshold=t_tgt)
            m_msp_ad.update({'scenario': 'S3_recalibration', 'model': model_name, 'seed': seed, 'method': 'msp_recalibrated',
                             'alpha': '', 'target_fpr': target_fpr, 'fit_s': fit_s, 'n_cal': len(X_cal), 'n_tcal': len(X_tcal), 'n_fit': len(X_fit)})
            rows.append(m_msp_ad)

            print(f'DONE {model_name} seed={seed} fit={fit_s:.1f}s', flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, 'metrics_all.csv'), index=False)
    group_cols = ['scenario', 'model', 'method', 'target_fpr']
    num_cols = ['known_macro_f1', 'known_bal_acc', 'known_acc_accepted', 'coverage_known', 'fpr_known_reject', 'udr_unknown_reject', 'auroc_unk_vs_known', 'fit_s']
    agg = df.groupby(group_cols)[num_cols].agg(['mean', 'std']).reset_index()
    agg.columns = ['_'.join([c for c in col if c]).strip('_') for col in agg.columns.values]
    agg.to_csv(os.path.join(RESULTS, 'summary.csv'), index=False)
    print('SAVED rows=', len(df))
    show = agg[agg['scenario'].isin(['S0_closed_known', 'S1_open_world', 'S3_recalibration'])]
    cols_show = ['scenario', 'model', 'method', 'target_fpr', 'known_macro_f1_mean', 'fpr_known_reject_mean', 'udr_unknown_reject_mean', 'auroc_unk_vs_known_mean']
    print(show[cols_show].to_string(index=False))


if __name__ == '__main__':
    main()
