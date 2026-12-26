import json, os, time, warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, IsolationForest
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
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    for df in (train, test):
        if "id" in df.columns:
            df.drop(columns=["id"], inplace=True)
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

def fit_model(seed, X_train, y_train):
    pre = build_preprocessor(X_train)
    model = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1, class_weight="balanced_subsample")
    pipe = Pipeline([("pre", pre), ("clf", model)])
    t0=time.time(); pipe.fit(X_train,y_train); fit_s=time.time()-t0
    return pipe, fit_s

def predict_proba_safe(pipe, X, classes):
    proba = pipe.predict_proba(X)
    clf_classes = list(pipe.named_steps["clf"].classes_)
    out = np.zeros((len(X), len(classes)), dtype=float)
    for i,c in enumerate(classes):
        if c in clf_classes:
            out[:,i] = proba[:, clf_classes.index(c)]
    s = out.sum(axis=1, keepdims=True); s[s==0]=1
    return out/s

def max_prob(proba): return proba.max(axis=1)

def conformal_scores(proba, y_true, classes):
    cls_to_i = {c:i for i,c in enumerate(classes)}
    idx = np.array([cls_to_i[y] for y in y_true])
    return 1.0 - proba[np.arange(len(y_true)), idx]

def mondrian_quantiles(proba_cal, y_cal, classes, alpha):
    scores = conformal_scores(proba_cal, y_cal, classes)
    q={}
    for c in classes:
        mask=(y_cal==c).values
        if mask.sum()==0: q[c]=1.0
        else:
            sc=scores[mask]; n=len(sc); k=min(max(int(np.ceil((n+1)*(1-alpha))),1),n)
            q[c]=float(np.sort(sc)[k-1])
    n=len(scores); k=min(max(int(np.ceil((n+1)*(1-alpha))),1),n)
    q["__global__"]=float(np.sort(scores)[k-1])
    return q

def conformal_accept(proba, pred, classes, qdict):
    cls_to_i={c:i for i,c in enumerate(classes)}
    idx=np.array([cls_to_i[p] for p in pred])
    nonconf=1.0-proba[np.arange(len(pred)), idx]
    thr=np.array([qdict.get(p,qdict["__global__"]) for p in pred])
    return nonconf<=thr, nonconf

def eval_known(y_true, y_pred, labels):
    macro=f1_score(y_true,y_pred,labels=labels,average="macro",zero_division=0)
    bal=balanced_accuracy_score(y_true,y_pred)
    return macro, bal

def compute_metrics(Pk, Pu, y_known, classes, method, qdict=None, msp_threshold=None):
    pred_k=np.array(classes)[Pk.argmax(axis=1)]
    pred_u=np.array(classes)[Pu.argmax(axis=1)]
    msp_k=max_prob(Pk); msp_u=max_prob(Pu)
    if method=="msp":
        accept_k=msp_k>=msp_threshold; accept_u=msp_u>=msp_threshold
        unc_k,unc_u=1-msp_k,1-msp_u
    elif method=="conformal":
        accept_k,nc_k=conformal_accept(Pk,pred_k,classes,qdict)
        accept_u,nc_u=conformal_accept(Pu,pred_u,classes,qdict)
        unc_k,unc_u=nc_k,nc_u
    else:
        raise ValueError(method)
    fpr_known_reject=1.0-float(accept_k.mean())
    udr=1.0-float(accept_u.mean())
    if accept_k.sum()>0:
        macro,bal=eval_known(y_known[accept_k],pred_k[accept_k],labels=classes)
        known_acc_accepted=float((y_known[accept_k].values==pred_k[accept_k]).mean())
    else:
        macro,bal,known_acc_accepted=0.0,0.0,0.0
    y_au=np.concatenate([np.zeros(len(unc_k)),np.ones(len(unc_u))])
    s_au=np.concatenate([unc_k,unc_u])
    try: auroc=roc_auc_score(y_au,s_au)
    except: auroc=float('nan')
    return {
        'known_macro_f1':float(macro),'known_bal_acc':float(bal),'known_acc_accepted':float(known_acc_accepted),
        'coverage_known':float(accept_k.mean()),'fpr_known_reject':float(fpr_known_reject),
        'udr_unknown_reject':float(udr),'auroc_unk_vs_known':float(auroc),
        'n_known':int(len(y_known)),'n_unknown':int(len(Pu)),'n_known_accepted':int(accept_k.sum()),'n_unknown_rejected':int((~accept_u).sum())
    }, accept_u

def main():
    os.makedirs(RESULTS, exist_ok=True)
    train,test = load_and_clean()
    train_known = train[train[LABEL].isin(KNOWN)].copy()
    test_known = test[test[LABEL].isin(KNOWN)].copy()
    test_unk = test[~test[LABEL].isin(KNOWN)].copy()
    feat_cols=[c for c in train.columns if c not in ['attack_cat','label']]
    X_train_full=train_known[feat_cols]; y_train_full=train_known[LABEL]
    X_test_known=test_known[feat_cols]; y_test_known=test_known[LABEL]
    X_test_unk=test_unk[feat_cols]; y_test_unk=test_unk[LABEL]
    classes=KNOWN[:]
    rows=[]
    perclass_rows=[]
    for seed in SEEDS:
        X_fit,X_cal,y_fit,y_cal=train_test_split(X_train_full,y_train_full,test_size=0.2,random_state=seed,stratify=y_train_full)
        pipe,fit_s=fit_model(seed,X_fit,y_fit)
        Pk=predict_proba_safe(pipe,X_test_known,classes)
        Pu=predict_proba_safe(pipe,X_test_unk,classes)
        Pcal=predict_proba_safe(pipe,X_cal,classes)

        for target_fpr in [0.05,0.10]:
            # MSP no adapt
            t=tune_msp_threshold_from_proba(Pcal,target_fpr)
            m,acc_u=compute_metrics(Pk,Pu,y_test_known,classes,method='msp',msp_threshold=t)
            m.update({'scenario':'S1_open_world','model':'RandomForest','seed':seed,'method':'msp','target_fpr':target_fpr,'fit_s':fit_s})
            rows.append(m)
            add_perclass(perclass_rows, test_unk, y_test_unk, acc_u, seed, 'msp', target_fpr, 'S1_open_world')
            # Conformal no adapt
            q=mondrian_quantiles(Pcal,y_cal,classes,alpha=target_fpr)
            m2,acc_u2=compute_metrics(Pk,Pu,y_test_known,classes,method='conformal',qdict=q)
            m2.update({'scenario':'S1_open_world','model':'RandomForest','seed':seed,'method':'conformal','target_fpr':target_fpr,'fit_s':fit_s})
            rows.append(m2)
            add_perclass(perclass_rows, test_unk, y_test_unk, acc_u2, seed, 'conformal', target_fpr, 'S1_open_world')

        # S3 recalibration target_fpr=0.05
        X_tcal,X_tremain,y_tcal,y_tremain=train_test_split(X_test_known,y_test_known,test_size=0.9,random_state=seed,stratify=y_test_known)
        Pk_rem=predict_proba_safe(pipe,X_tremain,classes)
        Ptcal=predict_proba_safe(pipe,X_tcal,classes)
        target_fpr=0.05
        # conf no adapt
        q_src=mondrian_quantiles(Pcal,y_cal,classes,alpha=target_fpr)
        m,acc_u=compute_metrics(Pk_rem,Pu,y_tremain,classes,method='conformal',qdict=q_src)
        m.update({'scenario':'S3_recalibration','model':'RandomForest','seed':seed,'method':'conformal_no_adapt','target_fpr':target_fpr,'fit_s':fit_s,'n_tcal':len(X_tcal)})
        rows.append(m)
        add_perclass(perclass_rows, test_unk, y_test_unk, acc_u, seed, 'conformal_no_adapt', target_fpr, 'S3_recalibration')
        # conf recalibrated
        q_tgt=mondrian_quantiles(Ptcal,y_tcal,classes,alpha=target_fpr)
        m,acc_u=compute_metrics(Pk_rem,Pu,y_tremain,classes,method='conformal',qdict=q_tgt)
        m.update({'scenario':'S3_recalibration','model':'RandomForest','seed':seed,'method':'conformal_recalibrated','target_fpr':target_fpr,'fit_s':fit_s,'n_tcal':len(X_tcal)})
        rows.append(m)
        add_perclass(perclass_rows, test_unk, y_test_unk, acc_u, seed, 'conformal_recalibrated', target_fpr, 'S3_recalibration')
        # msp no adapt / recalibrated
        t_src=tune_msp_threshold_from_proba(Pcal,target_fpr)
        m,acc_u=compute_metrics(Pk_rem,Pu,y_tremain,classes,method='msp',msp_threshold=t_src)
        m.update({'scenario':'S3_recalibration','model':'RandomForest','seed':seed,'method':'msp_no_adapt','target_fpr':target_fpr,'fit_s':fit_s,'n_tcal':len(X_tcal)})
        rows.append(m)
        t_tgt=tune_msp_threshold_from_proba(Ptcal,target_fpr)
        m,acc_u=compute_metrics(Pk_rem,Pu,y_tremain,classes,method='msp',msp_threshold=t_tgt)
        m.update({'scenario':'S3_recalibration','model':'RandomForest','seed':seed,'method':'msp_recalibrated','target_fpr':target_fpr,'fit_s':fit_s,'n_tcal':len(X_tcal)})
        rows.append(m)
        print(f'DONE seed={seed}', flush=True)

    df=pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS,'metrics_v2.csv'), index=False)
    pc=pd.DataFrame(perclass_rows)
    pc.to_csv(os.path.join(RESULTS,'perclass_unknown_v2.csv'), index=False)
    # summary
    gcols=['scenario','model','method','target_fpr']
    num=['known_macro_f1','known_bal_acc','known_acc_accepted','coverage_known','fpr_known_reject','udr_unknown_reject','auroc_unk_vs_known']
    agg=df.groupby(gcols)[num].agg(['mean','std']).reset_index()
    agg.columns=['_'.join([c for c in col if c]).strip('_') for col in agg.columns.values]
    agg.to_csv(os.path.join(RESULTS,'summary_v2.csv'), index=False)
    pcagg=pc.groupby(['scenario','method','target_fpr','attack_cat'])['udr_reject_rate'].agg(['mean','std','count']).reset_index()
    pcagg.to_csv(os.path.join(RESULTS,'perclass_unknown_summary_v2.csv'), index=False)
    print('SAVED v2')
    show=agg[['scenario','method','target_fpr','known_macro_f1_mean','fpr_known_reject_mean','udr_unknown_reject_mean','auroc_unk_vs_known_mean']]
    print(show.to_string(index=False))
    print('PERCLASS')
    print(pcagg.to_string(index=False))

def tune_msp_threshold_from_proba(Pcal, target_fpr):
    msp=max_prob(Pcal)
    return float(np.quantile(msp, target_fpr))

def add_perclass(perclass_rows, test_unk_df, y_test_unk, accept_u, seed, method, target_fpr, scenario):
    # accept_u is boolean array aligned to test_unk
    vals = y_test_unk.values
    for cat in UNKNOWN:
        mask = vals == cat
        if mask.sum()==0: continue
        rej = (~accept_u[mask]).mean()
        perclass_rows.append({'scenario':scenario,'seed':seed,'method':method,'target_fpr':target_fpr,'attack_cat':cat,'n':int(mask.sum()),'udr_reject_rate':float(rej)})

if __name__=='__main__':
    main()
