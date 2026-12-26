import json, os, time, warnings, math
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
BASE = r"C:\Users\Admin\jejen3180\Literatur\Scopus\IDS\NOVELTY_EXPERIMENT"
RESULTS = os.path.join(BASE, "results")
SEEDS = [42,43,44,45,46]

def build_preprocessor(X_train, cat_cols):
    cat = [c for c in cat_cols if c in X_train.columns]
    # also treat any remaining object/category/string cols as categorical
    for c in X_train.columns:
        if c not in cat and (X_train[c].dtype == object or str(X_train[c].dtype).startswith('category') or str(X_train[c].dtype).startswith('string')):
            # if looks boolean/numeric-ish, coerce to numeric instead
            s = X_train[c].astype(str).str.strip().replace({'-':np.nan,'':np.nan,'nan':np.nan,'None':np.nan,'<NA>':np.nan})
            lower = s.dropna().str.lower()
            uniq = set(lower.unique())
            if len(uniq)>0 and uniq.issubset({'t','f','true','false','0','1','0.0','1.0'}):
                X_train[c] = pd.to_numeric(s.str.lower().map({'t':1,'f':0,'true':1,'false':0,'1':1,'0':0,'1.0':1,'0.0':0}), errors='coerce').fillna(0)
                continue
            converted = pd.to_numeric(s, errors='coerce')
            non_na = s.notna().sum()
            if non_na>0 and converted.notna().sum() >= max(10, int(0.8*non_na)):
                X_train[c] = converted.fillna(0)
                continue
            cat.append(c)
    num = [c for c in X_train.columns if c not in cat]
    # final safety: coerce num cols
    for c in num:
        if X_train[c].dtype == object or str(X_train[c].dtype).startswith('string'):
            X_train[c] = pd.to_numeric(X_train[c], errors='coerce').fillna(0)
    transformers = []
    if cat:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    if num:
        transformers.append(("num", StandardScaler(), num))
    pre = ColumnTransformer(transformers, remainder='drop')
    return pre

def fit_model(seed, X_fit, y_fit, cat_cols):
    pre = build_preprocessor(X_fit, cat_cols)
    rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1, class_weight="balanced_subsample")
    pipe = Pipeline([("pre", pre), ("clf", rf)])
    t0=time.time(); pipe.fit(X_fit,y_fit); return pipe, time.time()-t0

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

def eval_known(y_true, y_pred, labels):
    macro=f1_score(y_true,y_pred,labels=labels,average='macro',zero_division=0)
    bal=balanced_accuracy_score(y_true,y_pred)
    return macro, bal

def compute_conformal(Pk,Pu,y_known,classes,qdict):
    pred_k=np.array(classes)[Pk.argmax(axis=1)]; pred_u=np.array(classes)[Pu.argmax(axis=1)]
    accept_k,nc_k=conformal_accept(Pk,pred_k,classes,qdict)
    accept_u,nc_u=conformal_accept(Pu,pred_u,classes,qdict)
    fpr_known_reject=1.0-float(accept_k.mean()); udr=1.0-float(accept_u.mean())
    if accept_k.sum()>0:
        macro,bal=eval_known(y_known[accept_k],pred_k[accept_k],labels=classes)
        known_acc=float((y_known[accept_k].values==pred_k[accept_k]).mean())
    else:
        macro,bal,known_acc=0.0,0.0,0.0
    y_au=np.concatenate([np.zeros(len(nc_k)),np.ones(len(nc_u))]); s_au=np.concatenate([nc_k,nc_u])
    try: auroc=roc_auc_score(y_au,s_au)
    except: auroc=float('nan')
    return {'known_macro_f1':float(macro),'known_bal_acc':float(bal),'known_acc_accepted':float(known_acc),
        'coverage_known':float(accept_k.mean()),'fpr_known_reject':float(fpr_known_reject),'udr_unknown_reject':float(udr),
        'auroc_unk_vs_known':float(auroc),'n_known':int(len(y_known)),'n_unknown':int(len(Pu)),'n_known_accepted':int(accept_k.sum()),'n_unknown_rejected':int((~accept_u).sum())}, accept_u

def tune_msp_threshold(Pcal, target_fpr):
    msp=max_prob(Pcal)
    return float(np.quantile(msp, target_fpr))

def compute_msp(Pk,Pu,y_known,classes,thr):
    pred_k=np.array(classes)[Pk.argmax(axis=1)]; pred_u=np.array(classes)[Pu.argmax(axis=1)]
    msp_k=max_prob(Pk); msp_u=max_prob(Pu)
    accept_k=msp_k>=thr; accept_u=msp_u>=thr
    fpr_known_reject=1.0-float(accept_k.mean()); udr=1.0-float(accept_u.mean())
    if accept_k.sum()>0:
        macro,bal=eval_known(y_known[accept_k],pred_k[accept_k],labels=classes)
        known_acc=float((y_known[accept_k].values==pred_k[accept_k]).mean())
    else:
        macro,bal,known_acc=0.0,0.0,0.0
    y_au=np.concatenate([np.zeros(len(msp_k)),np.ones(len(msp_u))]); s_au=np.concatenate([1-msp_k,1-msp_u])
    try: auroc=roc_auc_score(y_au,s_au)
    except: auroc=float('nan')
    return {'known_macro_f1':float(macro),'known_bal_acc':float(bal),'known_acc_accepted':float(known_acc),
        'coverage_known':float(accept_k.mean()),'fpr_known_reject':float(fpr_known_reject),'udr_unknown_reject':float(udr),
        'auroc_unk_vs_known':float(auroc),'n_known':int(len(y_known)),'n_unknown':int(len(Pu)),'n_known_accepted':int(accept_k.sum()),'n_unknown_rejected':int((~accept_u).sum())}, accept_u

def perclass(y_test_unk, accept_u, unknown_list, seed, method, target_fpr, scenario, dataset):
    vals=y_test_unk.values; rows=[]
    for cat in unknown_list:
        mask=vals==cat
        if mask.sum()==0: continue
        rows.append({'dataset':dataset,'scenario':scenario,'seed':seed,'method':method,'target_fpr':target_fpr,'attack_cat':cat,'n':int(mask.sum()),'udr_reject_rate':float((~accept_u[mask]).mean())})
    return rows

def clean_common(df, label_col, drop_cols):
    for c in drop_cols:
        if c in df.columns: df=df.drop(columns=[c])
    # strip col names
    df.columns=[c.strip() for c in df.columns]
    label_col=label_col.strip()
    # coerce object cols that are mostly numeric (handle '-' etc.)
    for c in df.columns:
        if c == label_col: continue
        if df[c].dtype == object or str(df[c].dtype).startswith('string'):
            s = df[c].astype(str).str.strip()
            s = s.replace({'-': np.nan, '': np.nan, 'nan': np.nan, 'None': np.nan, 'NaN': np.nan, '<NA>': np.nan})
            # map boolean-like
            lower = s.dropna().str.lower()
            uniq = set(lower.unique()[:10])
            if uniq.issubset({'t','f','true','false','0','1'}) and len(uniq)>0:
                mapped = s.str.lower().map({'t':1,'f':0,'true':1,'false':0,'1':1,'0':0})
                df[c] = pd.to_numeric(mapped, errors='coerce')
                continue
            converted = pd.to_numeric(s, errors='coerce')
            non_na = s.notna().sum()
            if non_na > 0 and converted.notna().sum() >= max(10, int(0.5*non_na)):
                df[c] = converted
            else:
                df[c] = s.fillna('missing').astype(str)
    # global replace stray markers then coerce numeric-like objects
    df = df.replace({'-': np.nan, ' - ': np.nan})
    # replace inf
    numcols=df.select_dtypes(include=[np.number]).columns
    df[numcols]=df[numcols].replace([np.inf,-np.inf], np.nan)
    # fill numeric nan
    for c in numcols:
        if df[c].isna().any():
            med=df[c].median()
            df[c]=df[c].fillna(0 if pd.isna(med) else med)
    # any remaining object cols: try numeric/boolean, else string
    for c in df.columns:
        if c==label_col: continue
        if df[c].dtype==object or str(df[c].dtype).startswith('string'):
            s=df[c].astype(str).str.strip().replace({'-':np.nan,'':np.nan,'nan':np.nan,'None':np.nan,'<NA>':np.nan})
            lower = s.dropna().str.lower()
            uniq = set(lower.unique())
            if len(uniq)>0 and uniq.issubset({'t','f','true','false','0','1','0.0','1.0'}):
                mapped = s.str.lower().map({'t':1,'f':0,'true':1,'false':0,'1':1,'0':0,'1.0':1,'0.0':0})
                df[c]=pd.to_numeric(mapped, errors='coerce').fillna(0)
                continue
            converted=pd.to_numeric(s, errors='coerce')
            non_na=s.notna().sum()
            if non_na>0 and converted.notna().sum() >= max(10, int(0.5*non_na)):
                df[c]=converted.fillna(0)
            else:
                df[c]=s.fillna('missing').astype(str)
    df=df.drop_duplicates().reset_index(drop=True)
    return df, label_col

def cap_stratified(df, label_col, max_per_class, seed=42):
    if max_per_class is None: return df
    parts=[]
    for k,g in df.groupby(label_col):
        if len(g)>max_per_class:
            parts.append(g.sample(n=max_per_class, random_state=seed))
        else:
            parts.append(g)
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)

def run_dataset(dataset_name, train_df, test_df, label_col, cat_cols, known, unknown, drop_cols, cap_per_class=None):
    # clean
    train_df, label_col = clean_common(train_df.copy(), label_col, drop_cols)
    test_df, _ = clean_common(test_df.copy(), label_col, drop_cols)
    # normalize labels
    train_df[label_col]=train_df[label_col].astype(str).str.strip()
    test_df[label_col]=test_df[label_col].astype(str).str.strip()
    # map any variant labels
    # cap for size
    train_df = cap_stratified(train_df, label_col, cap_per_class)
    test_df = cap_stratified(test_df, label_col, cap_per_class)

    n_train_before=len(train_df); n_test_before=len(test_df)
    # remove full-row overlaps
    feat_cols=[c for c in train_df.columns if c!=label_col]
    # only keep common cols
    common=[c for c in feat_cols if c in test_df.columns]
    train_df=train_df[common+[label_col]].copy(); test_df=test_df[common+[label_col]].copy()
    feat_cols=common
    merged=test_df.merge(train_df.drop_duplicates(), on=common+[label_col], how='left', indicator=True)
    test_df=merged[merged['_merge']=='left_only'].drop(columns=['_merge']).copy()
    n_after_full=len(test_df)
    feat_overlap=test_df.merge(train_df[feat_cols].drop_duplicates(), on=feat_cols, how='left', indicator=True)
    n_feat_overlap=int((feat_overlap['_merge']=='both').sum())
    test_df=feat_overlap[feat_overlap['_merge']=='left_only'].drop(columns=['_merge']).copy()
    test_df=test_df.drop_duplicates().reset_index(drop=True)

    # filter to known/unknown labels of interest (drop others)
    keep = set(known)|set(unknown)
    train_df=train_df[train_df[label_col].isin(keep)].copy()
    test_df=test_df[test_df[label_col].isin(keep)].copy()

    train_known=train_df[train_df[label_col].isin(known)].copy()
    train_excluded=train_df[train_df[label_col].isin(unknown)].copy()
    test_known=test_df[test_df[label_col].isin(known)].copy()
    test_unk=test_df[test_df[label_col].isin(unknown)].copy()

    stats={'dataset':dataset_name,'train_rows':int(len(train_df)),'test_rows_clean':int(len(test_df)),
           'removed_fullrow_overlap':int(n_test_before-n_after_full),'removed_feat_overlap':int(n_feat_overlap),
           'cap_per_class':cap_per_class,
           'train_known_rows':int(len(train_known)),'train_excluded_unknown_rows':int(len(train_excluded)),
           'test_known_rows':int(len(test_known)),'test_unknown_rows':int(len(test_unk)),
           'train_known_dist':train_known[label_col].value_counts().to_dict(),
           'test_known_dist':test_known[label_col].value_counts().to_dict(),
           'train_excluded_unknown_dist':train_excluded[label_col].value_counts().to_dict(),
           'test_unknown_dist':test_unk[label_col].value_counts().to_dict(),
           'known':known,'unknown':unknown}
    print(f"[{dataset_name}] { {k:stats[k] for k in ['train_rows','test_rows_clean','train_known_rows','train_excluded_unknown_rows','test_known_rows','test_unknown_rows']} }", flush=True)

    cat_cols2=[c for c in cat_cols if c in feat_cols]
    def coerce_X(X):
        X=X.copy()
        for c in X.columns:
            if X[c].dtype==object or str(X[c].dtype).startswith('string') or str(X[c].dtype).startswith('category'):
                s=X[c].astype(str).str.strip().replace({'-':np.nan,'':np.nan,'nan':np.nan,'None':np.nan,'<NA>':np.nan})
                lower=s.dropna().str.lower(); uniq=set(lower.unique())
                if len(uniq)>0 and uniq.issubset({'t','f','true','false','0','1','0.0','1.0'}):
                    X[c]=pd.to_numeric(s.str.lower().map({'t':1,'f':0,'true':1,'false':0,'1':1,'0':0,'1.0':1,'0.0':0}), errors='coerce').fillna(0)
                else:
                    converted=pd.to_numeric(s, errors='coerce')
                    non_na=s.notna().sum()
                    if non_na>0 and converted.notna().sum() >= max(10,int(0.8*non_na)):
                        X[c]=converted.fillna(0)
                    else:
                        X[c]=s.fillna('missing').astype(str)
        return X
    X_train_full=coerce_X(train_known[feat_cols]); y_train_full=train_known[label_col]
    X_test_known=coerce_X(test_known[feat_cols]); y_test_known=test_known[label_col]
    X_test_unk=coerce_X(test_unk[feat_cols]); y_test_unk=test_unk[label_col]
    classes=known[:]
    rows=[]; pc_rows=[]
    for seed in SEEDS:
        X_fit,X_cal,y_fit,y_cal=train_test_split(X_train_full,y_train_full,test_size=0.2,random_state=seed,stratify=y_train_full)
        pipe,fit_s=fit_model(seed,X_fit,y_fit,cat_cols2)
        Pk=predict_proba_safe(pipe,X_test_known,classes)
        Pu=predict_proba_safe(pipe,X_test_unk,classes)
        Pcal=predict_proba_safe(pipe,X_cal,classes)
        # S0
        pred_k=np.array(classes)[Pk.argmax(axis=1)]
        macro,bal=eval_known(y_test_known,pred_k,labels=classes)
        rows.append({'dataset':dataset_name,'scenario':'S0_closed_known','seed':seed,'method':'closed','target_fpr':'','fit_s':fit_s,
                     'known_macro_f1':macro,'known_bal_acc':bal,'known_acc_accepted':float((pred_k==y_test_known.values).mean()),
                     'coverage_known':1.0,'fpr_known_reject':0.0,'udr_unknown_reject':0.0,'auroc_unk_vs_known':float('nan'),
                     'n_known':len(X_test_known),'n_unknown':0})
        for target_fpr in [0.05,0.10]:
            t=tune_msp_threshold(Pcal,target_fpr)
            m,acc_u=compute_msp(Pk,Pu,y_test_known,classes,t)
            m.update({'dataset':dataset_name,'scenario':'S1_open_world','seed':seed,'method':'msp','target_fpr':target_fpr,'fit_s':fit_s})
            rows.append(m); pc_rows+=perclass(y_test_unk,acc_u,unknown,seed,'msp',target_fpr,'S1_open_world',dataset_name)
            q=mondrian_quantiles(Pcal,y_cal,classes,alpha=target_fpr)
            m,acc_u=compute_conformal(Pk,Pu,y_test_known,classes,q)
            m.update({'dataset':dataset_name,'scenario':'S1_open_world','seed':seed,'method':'conformal','target_fpr':target_fpr,'fit_s':fit_s})
            rows.append(m); pc_rows+=perclass(y_test_unk,acc_u,unknown,seed,'conformal',target_fpr,'S1_open_world',dataset_name)
        # S3
        X_tcal,X_tremain,y_tcal,y_tremain=train_test_split(X_test_known,y_test_known,test_size=0.9,random_state=seed,stratify=y_test_known)
        Pk_rem=predict_proba_safe(pipe,X_tremain,classes)
        Ptcal=predict_proba_safe(pipe,X_tcal,classes)
        target_fpr=0.05
        # conformal no adapt / recal
        q_src=mondrian_quantiles(Pcal,y_cal,classes,alpha=target_fpr)
        m,acc_u=compute_conformal(Pk_rem,Pu,y_tremain,classes,q_src)
        m.update({'dataset':dataset_name,'scenario':'S3_recalibration','seed':seed,'method':'conformal_no_adapt','target_fpr':target_fpr,'fit_s':fit_s,'n_tcal':len(X_tcal)})
        rows.append(m); pc_rows+=perclass(y_test_unk,acc_u,unknown,seed,'conformal_no_adapt',target_fpr,'S3_recalibration',dataset_name)
        q_tgt=mondrian_quantiles(Ptcal,y_tcal,classes,alpha=target_fpr)
        m,acc_u=compute_conformal(Pk_rem,Pu,y_tremain,classes,q_tgt)
        m.update({'dataset':dataset_name,'scenario':'S3_recalibration','seed':seed,'method':'conformal_recalibrated','target_fpr':target_fpr,'fit_s':fit_s,'n_tcal':len(X_tcal)})
        rows.append(m); pc_rows+=perclass(y_test_unk,acc_u,unknown,seed,'conformal_recalibrated',target_fpr,'S3_recalibration',dataset_name)
        # msp
        t_src=tune_msp_threshold(Pcal,target_fpr)
        m,acc_u=compute_msp(Pk_rem,Pu,y_tremain,classes,t_src)
        m.update({'dataset':dataset_name,'scenario':'S3_recalibration','seed':seed,'method':'msp_no_adapt','target_fpr':target_fpr,'fit_s':fit_s,'n_tcal':len(X_tcal)})
        rows.append(m)
        t_tgt=tune_msp_threshold(Ptcal,target_fpr)
        m,acc_u=compute_msp(Pk_rem,Pu,y_tremain,classes,t_tgt)
        m.update({'dataset':dataset_name,'scenario':'S3_recalibration','seed':seed,'method':'msp_recalibrated','target_fpr':target_fpr,'fit_s':fit_s,'n_tcal':len(X_tcal)})
        rows.append(m)
        print(f"  DONE {dataset_name} seed={seed} fit={fit_s:.1f}s", flush=True)
    return rows, pc_rows, stats

def load_unsw():
    tr=pd.read_csv(r"C:\Users\Admin\S3\PROJECT\Model UNSW-Nb15\a part of training and testing set\UNSW_NB15_training-set.csv")
    te=pd.read_csv(r"C:\Users\Admin\S3\PROJECT\Model UNSW-Nb15\a part of training and testing set\UNSW_NB15_testing-set.csv")
    known=['Normal','Generic','Exploits','DoS','Reconnaissance']
    unknown=['Fuzzers','Backdoor','Analysis','Shellcode','Worms']
    return 'UNSW-NB15', tr, te, 'attack_cat', ['proto','service','state'], known, unknown, ['id','label']

def load_toniot():
    p=r"C:\Users\Admin\S3\Data\ToN-IoT\train_test_network.csv"
    df=pd.read_csv(p)
    df=df.dropna(subset=['type'])
    # stratified split 60/40 by type to simulate separate capture split
    tr, te = train_test_split(df, test_size=0.4, random_state=42, stratify=df['type'])
    known=['normal','ddos','dos','injection','scanning','password']
    unknown=['backdoor','xss','ransomware','mitm']
    # drop obvious identifiers / label leak
    drop=['label','ts','src_ip','dst_ip','dns_query','http_uri','http_user_agent','http_orig_mime_types','http_resp_mime_types','weird_name','weird_addl','weird_notice','ssl_subject','ssl_issuer']
    cat=['proto','service','conn_state','dns_qclass','dns_qtype','dns_rcode','http_method','http_version','ssl_version','ssl_cipher','ssl_resumed','ssl_established']
    return 'ToN-IoT', tr, te, 'type', cat, known, unknown, drop

def load_cicids():
    base=r"C:\Users\Admin\S3\Data\CICIDS2017"
    files=[f for f in os.listdir(base) if f.endswith('.csv')]
    dfs=[]
    for f in files:
        df=pd.read_csv(os.path.join(base,f))
        df.columns=[c.strip() for c in df.columns]
        dfs.append(df)
    df=pd.concat(dfs, ignore_index=True)
    df=df.rename(columns={'Label':'label'})
    # normalize labels
    df['label']=df['label'].astype(str).str.strip()
    # map web attacks
    mapping={'Web Attack � Brute Force':'WebAttack-BruteForce','Web Attack � XSS':'WebAttack-XSS','Web Attack � Sql Injection':'WebAttack-SqlInjection',
             'Web Attack � Brute Force'.replace('�','?'):'WebAttack-BruteForce'}
    df['label']=df['label'].replace(mapping)
    # fix encoding issues by contains
    df.loc[df['label'].str.contains('Brute Force',na=False),'label']='WebAttack-BruteForce'
    df.loc[df['label'].str.contains('XSS',na=False),'label']='WebAttack-XSS'
    df.loc[df['label'].str.contains('Sql Injection',na=False),'label']='WebAttack-SqlInjection'
    # drop rows with Infinity/NaN heavy
    df=df.replace([np.inf,-np.inf],np.nan)
    numcols=df.select_dtypes(include=[np.number]).columns
    df[numcols]=df[numcols].fillna(0)
    # stratified split by label (simulate train/test capture split)
    tr, te = train_test_split(df, test_size=0.4, random_state=42, stratify=df['label'])
    known=['BENIGN','DoS Hulk','PortScan','DDoS','DoS GoldenEye','FTP-Patator','SSH-Patator']
    unknown=['DoS slowloris','DoS Slowhttptest','Bot','WebAttack-BruteForce','WebAttack-XSS','WebAttack-SqlInjection','Infiltration','Heartbleed']
    drop=['Flow ID','Source IP','Destination IP','Timestamp','Src IP','Dst IP','Src Port']
    cat=[]
    return 'CICIDS2017', tr, te, 'label', cat, known, unknown, drop

def main():
    os.makedirs(RESULTS, exist_ok=True)
    all_rows=[]; all_pc=[]; all_stats=[]
    loaders=[load_unsw, load_toniot, load_cicids]
    caps={'UNSW-NB15':None,'ToN-IoT':None,'CICIDS2017':50000} # cap per class for CICIDS2017 runtime
    for loader in loaders:
        name,tr,te,label_col,cat_cols,known,unknown,drop_cols = loader()
        rows,pc,stats = run_dataset(name,tr,te,label_col,cat_cols,known,unknown,drop_cols,cap_per_class=caps.get(name))
        all_rows+=rows; all_pc+=pc; all_stats.append(stats)
    df=pd.DataFrame(all_rows); df.to_csv(os.path.join(RESULTS,'metrics_3datasets.csv'), index=False)
    pc=pd.DataFrame(all_pc); pc.to_csv(os.path.join(RESULTS,'perclass_3datasets.csv'), index=False)
    with open(os.path.join(RESULTS,'data_stats_3datasets.json'),'w') as f: json.dump(all_stats,f,indent=2)
    gcols=['dataset','scenario','method','target_fpr']
    num=['known_macro_f1','known_bal_acc','known_acc_accepted','coverage_known','fpr_known_reject','udr_unknown_reject','auroc_unk_vs_known','fit_s']
    agg=df.groupby(gcols)[num].agg(['mean','std']).reset_index()
    agg.columns=['_'.join([c for c in col if c]).strip('_') for col in agg.columns.values]
    agg.to_csv(os.path.join(RESULTS,'summary_3datasets.csv'), index=False)
    show=agg[['dataset','scenario','method','target_fpr','known_macro_f1_mean','fpr_known_reject_mean','udr_unknown_reject_mean','auroc_unk_vs_known_mean']]
    print('\n=== SUMMARY ===')
    print(show.to_string(index=False))

if __name__=='__main__':
    main()
