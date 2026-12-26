import json, os, time, warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

BASE = r"C:\Users\Admin\jejen3180\Literatur\Scopus\IDS\NOVELTY_EXPERIMENT"
TRAIN_CSV = r"C:\Users\Admin\S3\PROJECT\Model UNSW-Nb15\a part of training and testing set\UNSW_NB15_training-set.csv"
TEST_CSV  = r"C:\Users\Admin\S3\PROJECT\Model UNSW-Nb15\a part of training and testing set\UNSW_NB15_testing-set.csv"
RESULTS = os.path.join(BASE, "results")

KNOWN = ["Normal","Generic","Exploits","DoS","Reconnaissance"]
UNKNOWN = ["Fuzzers","Backdoor","Analysis","Shellcode","Worms"]
CAT_COLS = ["proto","service","state"]
LABEL = "attack_cat"
SEEDS = [42,43,44,45,46]

def load_and_clean():
    train = pd.read_csv(TRAIN_CSV); test = pd.read_csv(TEST_CSV)
    for df in (train, test):
        if "id" in df.columns: df.drop(columns=["id"], inplace=True)
    train = train.drop_duplicates().reset_index(drop=True)
    test = test.drop_duplicates().reset_index(drop=True)
    feat_label_cols = list(train.columns)
    merged = test.merge(train[feat_label_cols].drop_duplicates(), on=feat_label_cols, how="left", indicator=True)
    test = merged[merged["_merge"] == "left_only"].drop(columns=["_merge"]).copy()
    feat_cols = [c for c in train.columns if c not in ["attack_cat", "label"]]
    feat_overlap = test.merge(train[feat_cols].drop_duplicates(), on=feat_cols, how="left", indicator=True)
    test = feat_overlap[feat_overlap["_merge"] == "left_only"].drop(columns=["_merge"]).copy()
    test = test.drop_duplicates().reset_index(drop=True)
    return train, test

def build_preprocessor(X_train):
    cat = [c for c in CAT_COLS if c in X_train.columns]
    num = [c for c in X_train.columns if c not in cat]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ("num", StandardScaler(), num),
    ])
    return pre

def fit_all(seed, X_fit, y_fit):
    pre = build_preprocessor(X_fit)
    rf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1, class_weight="balanced_subsample")
    pipe = Pipeline([("pre", pre), ("clf", rf)])
    t0=time.time(); pipe.fit(X_fit,y_fit); fit_s=time.time()-t0
    # IsolationForest on preprocessed fit features (unsupervised, known-only training data)
    X_fit_t = pipe.named_steps["pre"].transform(X_fit)
    iso = IsolationForest(n_estimators=200, random_state=seed, contamination=0.05, n_jobs=-1)
    t1=time.time(); iso.fit(X_fit_t); iso_fit_s=time.time()-t1
    return pipe, iso, fit_s, iso_fit_s

def proba_and_iso(pipe, iso, X, classes):
    proba = pipe.predict_proba(X)
    clf_classes = list(pipe.named_steps["clf"].classes_)
    out = np.zeros((len(X), len(classes)), dtype=float)
    for i,c in enumerate(classes):
        if c in clf_classes:
            out[:,i] = proba[:, clf_classes.index(c)]
    s = out.sum(axis=1, keepdims=True); s[s==0]=1
    out = out/s
    Xt = pipe.named_steps["pre"].transform(X)
    # higher = more anomalous. decision_function: lower = more abnormal. invert.
    iso_raw = -iso.decision_function(Xt)
    return out, iso_raw

def max_prob(proba): return proba.max(axis=1)

def norm01(v, lo, hi):
    if hi == lo: return np.zeros_like(v)
    return (v - lo) / (hi - lo)

def hybrid_uncertainty(proba, iso_raw, iso_lo, iso_hi, w_iso=0.5):
    msp_unc = 1.0 - max_prob(proba)
    iso_n = np.clip(norm01(iso_raw, iso_lo, iso_hi), 0, 1)
    return (1-w_iso)*msp_unc + w_iso*iso_n

def compute_from_scores(y_known, pred_k, scores_k, scores_u, classes, threshold):
    accept_k = scores_k <= threshold
    accept_u = scores_u <= threshold
    fpr_known_reject=1.0-float(accept_k.mean())
    udr=1.0-float(accept_u.mean())
    if accept_k.sum()>0:
        macro=f1_score(y_known[accept_k],pred_k[accept_k],labels=classes,average='macro',zero_division=0)
        bal=balanced_accuracy_score(y_known[accept_k],pred_k[accept_k])
        known_acc=float((y_known[accept_k].values==pred_k[accept_k]).mean())
    else:
        macro,bal,known_acc=0.0,0.0,0.0
    y_au=np.concatenate([np.zeros(len(scores_k)),np.ones(len(scores_u))])
    s_au=np.concatenate([scores_k,scores_u])
    try: auroc=roc_auc_score(y_au,s_au)
    except: auroc=float('nan')
    return {
        'known_macro_f1':float(macro),'known_bal_acc':float(bal),'known_acc_accepted':float(known_acc),
        'coverage_known':float(accept_k.mean()),'fpr_known_reject':float(fpr_known_reject),
        'udr_unknown_reject':float(udr),'auroc_unk_vs_known':float(auroc),
        'n_known':int(len(y_known)),'n_unknown':int(len(scores_u)),'n_known_accepted':int(accept_k.sum()),'n_unknown_rejected':int((~accept_u).sum())
    }, accept_u

def tune_threshold(scores_cal, target_fpr):
    # reject when score > threshold => accept when score <= threshold
    # want fraction rejected = target_fpr => threshold at quantile (1-target_fpr)
    return float(np.quantile(scores_cal, 1-target_fpr))

def conformal_scores_mondrian(proba, y_true, classes):
    cls_to_i={c:i for i,c in enumerate(classes)}
    idx=np.array([cls_to_i[y] for y in y_true])
    return 1.0-proba[np.arange(len(y_true)), idx]

def mondrian_quantiles(proba_cal, y_cal, classes, alpha):
    scores=conformal_scores_mondrian(proba_cal,y_cal,classes)
    q={}
    for c in classes:
        mask=(y_cal==c).values
        if mask.sum()==0: q[c]=1.0
        else:
            sc=scores[mask]; n=len(sc); k=min(max(int(np.ceil((n+1)*(1-alpha))),1),n)
            q[c]=float(np.sort(sc)[k-1])
    n=len(scores); k=min(max(int(np.ceil((n+1)*(1-alpha))),1),n)
    q['__global__']=float(np.sort(scores)[k-1]); return q

def conformal_accept(proba,pred,classes,qdict):
    cls_to_i={c:i for i,c in enumerate(classes)}
    idx=np.array([cls_to_i[p] for p in pred])
    nonconf=1.0-proba[np.arange(len(pred)),idx]
    thr=np.array([qdict.get(p,qdict['__global__']) for p in pred])
    return nonconf<=thr, nonconf

def compute_conformal(Pk,Pu,y_known,classes,qdict):
    pred_k=np.array(classes)[Pk.argmax(axis=1)]; pred_u=np.array(classes)[Pu.argmax(axis=1)]
    accept_k,nc_k=conformal_accept(Pk,pred_k,classes,qdict)
    accept_u,nc_u=conformal_accept(Pu,pred_u,classes,qdict)
    fpr_known_reject=1.0-float(accept_k.mean()); udr=1.0-float(accept_u.mean())
    if accept_k.sum()>0:
        macro=f1_score(y_known[accept_k],pred_k[accept_k],labels=classes,average='macro',zero_division=0)
        bal=balanced_accuracy_score(y_known[accept_k],pred_k[accept_k])
        known_acc=float((y_known[accept_k].values==pred_k[accept_k]).mean())
    else:
        macro,bal,known_acc=0.0,0.0,0.0
    y_au=np.concatenate([np.zeros(len(nc_k)),np.ones(len(nc_u))]); s_au=np.concatenate([nc_k,nc_u])
    try: auroc=roc_auc_score(y_au,s_au)
    except: auroc=float('nan')
    return {'known_macro_f1':float(macro),'known_bal_acc':float(bal),'known_acc_accepted':float(known_acc),
        'coverage_known':float(accept_k.mean()),'fpr_known_reject':float(fpr_known_reject),'udr_unknown_reject':float(udr),
        'auroc_unk_vs_known':float(auroc),'n_known':int(len(y_known)),'n_unknown':int(len(Pu)),'n_known_accepted':int(accept_k.sum()),'n_unknown_rejected':int((~accept_u).sum())}, accept_u

def add_perclass(perclass_rows, y_test_unk, accept_u, seed, method, target_fpr, scenario):
    vals=y_test_unk.values
    for cat in UNKNOWN:
        mask=vals==cat
        if mask.sum()==0: continue
        rej=(~accept_u[mask]).mean()
        perclass_rows.append({'scenario':scenario,'seed':seed,'method':method,'target_fpr':target_fpr,'attack_cat':cat,'n':int(mask.sum()),'udr_reject_rate':float(rej)})

def main():
    os.makedirs(RESULTS, exist_ok=True)
    train,test=load_and_clean()
    train_known=train[train[LABEL].isin(KNOWN)].copy()
    test_known=test[test[LABEL].isin(KNOWN)].copy()
    test_unk=test[~test[LABEL].isin(KNOWN)].copy()
    feat_cols=[c for c in train.columns if c not in ['attack_cat','label']]
    X_train_full=train_known[feat_cols]; y_train_full=train_known[LABEL]
    X_test_known=test_known[feat_cols]; y_test_known=test_known[LABEL]
    X_test_unk=test_unk[feat_cols]; y_test_unk=test_unk[LABEL]
    classes=KNOWN[:]
    rows=[]; perclass_rows=[]
    for seed in SEEDS:
        X_fit,X_cal,y_fit,y_cal=train_test_split(X_train_full,y_train_full,test_size=0.2,random_state=seed,stratify=y_train_full)
        pipe,iso,fit_s,iso_fit_s=fit_all(seed,X_fit,y_fit)
        Pk, iso_k = proba_and_iso(pipe,iso,X_test_known,classes)
        Pu, iso_u = proba_and_iso(pipe,iso,X_test_unk,classes)
        Pcal, iso_cal = proba_and_iso(pipe,iso,X_cal,classes)
        pred_k=np.array(classes)[Pk.argmax(axis=1)]
        # iso normalization bounds from calibration
        iso_lo, iso_hi = np.quantile(iso_cal,0.01), np.quantile(iso_cal,0.99)

        for target_fpr in [0.05,0.10]:
            # MSP
            t=tune_threshold(1-max_prob(Pcal), target_fpr)
            m,acc_u=compute_from_scores(y_test_known,pred_k,1-max_prob(Pk),1-max_prob(Pu),classes,t)
            m.update({'scenario':'S1_open_world','model':'RF','seed':seed,'method':'msp','target_fpr':target_fpr,'fit_s':fit_s})
            rows.append(m); add_perclass(perclass_rows,y_test_unk,acc_u,seed,'msp',target_fpr,'S1_open_world')
            # Conformal
            q=mondrian_quantiles(Pcal,y_cal,classes,alpha=target_fpr)
            m,acc_u=compute_conformal(Pk,Pu,y_test_known,classes,q)
            m.update({'scenario':'S1_open_world','model':'RF','seed':seed,'method':'conformal','target_fpr':target_fpr,'fit_s':fit_s})
            rows.append(m); add_perclass(perclass_rows,y_test_unk,acc_u,seed,'conformal',target_fpr,'S1_open_world')
            # Hybrid (MSP + ISO)
            w=0.5
            sc_cal=hybrid_uncertainty(Pcal,iso_cal,iso_lo,iso_hi,w)
            sc_k=hybrid_uncertainty(Pk,iso_k,iso_lo,iso_hi,w)
            sc_u=hybrid_uncertainty(Pu,iso_u,iso_lo,iso_hi,w)
            t=tune_threshold(sc_cal,target_fpr)
            m,acc_u=compute_from_scores(y_test_known,pred_k,sc_k,sc_u,classes,t)
            m.update({'scenario':'S1_open_world','model':'RF+ISO','seed':seed,'method':'hybrid_msp_iso','target_fpr':target_fpr,'fit_s':fit_s})
            rows.append(m); add_perclass(perclass_rows,y_test_unk,acc_u,seed,'hybrid_msp_iso',target_fpr,'S1_open_world')
            # ISO only
            sc_cal=hybrid_uncertainty(Pcal,iso_cal,iso_lo,iso_hi,1.0)
            sc_k=hybrid_uncertainty(Pk,iso_k,iso_lo,iso_hi,1.0)
            sc_u=hybrid_uncertainty(Pu,iso_u,iso_lo,iso_hi,1.0)
            t=tune_threshold(sc_cal,target_fpr)
            m,acc_u=compute_from_scores(y_test_known,pred_k,sc_k,sc_u,classes,t)
            m.update({'scenario':'S1_open_world','model':'RF+ISO','seed':seed,'method':'iso_only','target_fpr':target_fpr,'fit_s':fit_s})
            rows.append(m); add_perclass(perclass_rows,y_test_unk,acc_u,seed,'iso_only',target_fpr,'S1_open_world')

        # S3 recalibration target 0.05
        target_fpr=0.05
        X_tcal,X_tremain,y_tcal,y_tremain=train_test_split(X_test_known,y_test_known,test_size=0.9,random_state=seed,stratify=y_test_known)
        Pk_rem,iso_k_rem=proba_and_iso(pipe,iso,X_tremain,classes)
        Ptcal,iso_tcal=proba_and_iso(pipe,iso,X_tcal,classes)
        pred_k_rem=np.array(classes)[Pk_rem.argmax(axis=1)]
        # MSP no adapt / recal
        t_src=tune_threshold(1-max_prob(Pcal),target_fpr)
        m,acc_u=compute_from_scores(y_tremain,pred_k_rem,1-max_prob(Pk_rem),1-max_prob(Pu),classes,t_src)
        m.update({'scenario':'S3_recalibration','model':'RF','seed':seed,'method':'msp_no_adapt','target_fpr':target_fpr,'fit_s':fit_s,'n_tcal':len(X_tcal)}); rows.append(m)
        t_tgt=tune_threshold(1-max_prob(Ptcal),target_fpr)
        m,acc_u=compute_from_scores(y_tremain,pred_k_rem,1-max_prob(Pk_rem),1-max_prob(Pu),classes,t_tgt)
        m.update({'scenario':'S3_recalibration','model':'RF','seed':seed,'method':'msp_recalibrated','target_fpr':target_fpr,'fit_s':fit_s,'n_tcal':len(X_tcal)}); rows.append(m)
        # conformal no adapt / recal
        q_src=mondrian_quantiles(Pcal,y_cal,classes,alpha=target_fpr)
        m,acc_u=compute_conformal(Pk_rem,Pu,y_tremain,classes,q_src)
        m.update({'scenario':'S3_recalibration','model':'RF','seed':seed,'method':'conformal_no_adapt','target_fpr':target_fpr,'fit_s':fit_s,'n_tcal':len(X_tcal)}); rows.append(m)
        add_perclass(perclass_rows,y_test_unk,acc_u,seed,'conformal_no_adapt',target_fpr,'S3_recalibration')
        q_tgt=mondrian_quantiles(Ptcal,y_tcal,classes,alpha=target_fpr)
        m,acc_u=compute_conformal(Pk_rem,Pu,y_tremain,classes,q_tgt)
        m.update({'scenario':'S3_recalibration','model':'RF','seed':seed,'method':'conformal_recalibrated','target_fpr':target_fpr,'fit_s':fit_s,'n_tcal':len(X_tcal)}); rows.append(m)
        add_perclass(perclass_rows,y_test_unk,acc_u,seed,'conformal_recalibrated',target_fpr,'S3_recalibration')
        # hybrid no adapt / recal
        w=0.5
        iso_lo_s,iso_hi_s=np.quantile(iso_cal,0.01),np.quantile(iso_cal,0.99)
        sc_cal=hybrid_uncertainty(Pcal,iso_cal,iso_lo_s,iso_hi_s,w)
        sc_krem=hybrid_uncertainty(Pk_rem,iso_k_rem,iso_lo_s,iso_hi_s,w)
        sc_u=hybrid_uncertainty(Pu,iso_u,iso_lo_s,iso_hi_s,w)
        t_src=tune_threshold(sc_cal,target_fpr)
        m,acc_u=compute_from_scores(y_tremain,pred_k_rem,sc_krem,sc_u,classes,t_src)
        m.update({'scenario':'S3_recalibration','model':'RF+ISO','seed':seed,'method':'hybrid_no_adapt','target_fpr':target_fpr,'fit_s':fit_s,'n_tcal':len(X_tcal)}); rows.append(m)
        add_perclass(perclass_rows,y_test_unk,acc_u,seed,'hybrid_no_adapt',target_fpr,'S3_recalibration')
        iso_lo_t,iso_hi_t=np.quantile(iso_tcal,0.01),np.quantile(iso_tcal,0.99)
        sc_tcal=hybrid_uncertainty(Ptcal,iso_tcal,iso_lo_t,iso_hi_t,w)
        sc_krem=hybrid_uncertainty(Pk_rem,iso_k_rem,iso_lo_t,iso_hi_t,w)
        sc_u=hybrid_uncertainty(Pu,iso_u,iso_lo_t,iso_hi_t,w)
        t_tgt=tune_threshold(sc_tcal,target_fpr)
        m,acc_u=compute_from_scores(y_tremain,pred_k_rem,sc_krem,sc_u,classes,t_tgt)
        m.update({'scenario':'S3_recalibration','model':'RF+ISO','seed':seed,'method':'hybrid_recalibrated','target_fpr':target_fpr,'fit_s':fit_s,'n_tcal':len(X_tcal)}); rows.append(m)
        add_perclass(perclass_rows,y_test_unk,acc_u,seed,'hybrid_recalibrated',target_fpr,'S3_recalibration')
        print(f'DONE seed={seed} fit={fit_s:.1f}s iso={iso_fit_s:.1f}s', flush=True)

    df=pd.DataFrame(rows); df.to_csv(os.path.join(RESULTS,'metrics_v3.csv'), index=False)
    pc=pd.DataFrame(perclass_rows); pc.to_csv(os.path.join(RESULTS,'perclass_unknown_v3.csv'), index=False)
    gcols=['scenario','model','method','target_fpr']
    num=['known_macro_f1','known_bal_acc','known_acc_accepted','coverage_known','fpr_known_reject','udr_unknown_reject','auroc_unk_vs_known']
    agg=df.groupby(gcols)[num].agg(['mean','std']).reset_index()
    agg.columns=['_'.join([c for c in col if c]).strip('_') for col in agg.columns.values]
    agg.to_csv(os.path.join(RESULTS,'summary_v3.csv'), index=False)
    pcagg=pc.groupby(['scenario','method','target_fpr','attack_cat'])['udr_reject_rate'].agg(['mean','std']).reset_index()
    pcagg.to_csv(os.path.join(RESULTS,'perclass_unknown_summary_v3.csv'), index=False)
    print('SAVED v3 rows=',len(df))
    show=agg[['scenario','method','target_fpr','known_macro_f1_mean','fpr_known_reject_mean','udr_unknown_reject_mean','auroc_unk_vs_known_mean']]
    print(show.to_string(index=False))

if __name__=='__main__':
    main()
