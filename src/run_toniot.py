import json, os, time, warnings
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
warnings.filterwarnings("ignore")
BASE=r"C:\Users\Admin\jejen3180\Literatur\Scopus\IDS\NOVELTY_EXPERIMENT"
RESULTS=os.path.join(BASE,"results")
SEEDS=[42,43,44,45,46]

def build_preprocessor(X_train):
    cat=[c for c in X_train.columns if (not pd.api.types.is_numeric_dtype(X_train[c]))]
    num=[c for c in X_train.columns if c not in cat]
    tr=[]
    if cat: tr.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    if num: tr.append(("num", StandardScaler(), num))
    return ColumnTransformer(tr, remainder='drop')

def fit_model(seed,X_fit,y_fit):
    pre=build_preprocessor(X_fit)
    pipe=Pipeline([("pre",pre),("clf",RandomForestClassifier(n_estimators=200,random_state=seed,n_jobs=-1,class_weight="balanced_subsample"))])
    t0=time.time(); pipe.fit(X_fit,y_fit); return pipe,time.time()-t0

def predict_proba_safe(pipe,X,classes):
    proba=pipe.predict_proba(X); clf_classes=list(pipe.named_steps['clf'].classes_)
    out=np.zeros((len(X),len(classes)),dtype=float)
    for i,c in enumerate(classes):
        if c in clf_classes: out[:,i]=proba[:,clf_classes.index(c)]
    s=out.sum(axis=1,keepdims=True); s[s==0]=1; return out/s

def eval_known(y_true,y_pred,labels):
    return f1_score(y_true,y_pred,labels=labels,average='macro',zero_division=0), balanced_accuracy_score(y_true,y_pred)

def msp_threshold(Pcal,target_fpr): return float(np.quantile(Pcal.max(axis=1), target_fpr))

def conformal_q(Pcal,y_cal,classes,alpha):
    cls_to_i={c:i for i,c in enumerate(classes)}; idx=np.array([cls_to_i[y] for y in y_cal])
    scores=1.0-Pcal[np.arange(len(y_cal)),idx]; q={}
    for c in classes:
        mask=(y_cal==c).values
        if mask.sum()==0: q[c]=1.0
        else:
            sc=scores[mask]; n=len(sc); k=min(max(int(np.ceil((n+1)*(1-alpha))),1),n); q[c]=float(np.sort(sc)[k-1])
    n=len(scores); k=min(max(int(np.ceil((n+1)*(1-alpha))),1),n); q['__global__']=float(np.sort(scores)[k-1]); return q

def conf_accept(P,pred,classes,qdict):
    cls_to_i={c:i for i,c in enumerate(classes)}; idx=np.array([cls_to_i[p] for p in pred])
    nonconf=1.0-P[np.arange(len(pred)),idx]
    thr=np.array([qdict.get(p,qdict['__global__']) for p in pred])
    return nonconf<=thr, nonconf

def compute_msp(Pk,Pu,y_known,classes,thr):
    pred_k=np.array(classes)[Pk.argmax(axis=1)]; pred_u=np.array(classes)[Pu.argmax(axis=1)]
    msp_k=Pk.max(axis=1); msp_u=Pu.max(axis=1)
    accept_k=msp_k>=thr; accept_u=msp_u>=thr
    fpr=1.0-float(accept_k.mean()); udr=1.0-float(accept_u.mean())
    if accept_k.sum()>0:
        macro,bal=eval_known(y_known[accept_k],pred_k[accept_k],labels=classes); acc=float((y_known[accept_k].values==pred_k[accept_k]).mean())
    else: macro,bal,acc=0.0,0.0,0.0
    y_au=np.concatenate([np.zeros(len(msp_k)),np.ones(len(msp_u))]); s_au=np.concatenate([1-msp_k,1-msp_u])
    try: auroc=roc_auc_score(y_au,s_au)
    except: auroc=float('nan')
    return {'known_macro_f1':macro,'known_bal_acc':bal,'known_acc_accepted':acc,'coverage_known':float(accept_k.mean()),'fpr_known_reject':fpr,'udr_unknown_reject':udr,'auroc_unk_vs_known':auroc,'n_known':int(len(y_known)),'n_unknown':int(len(Pu)),'n_known_accepted':int(accept_k.sum()),'n_unknown_rejected':int((~accept_u).sum())}

def compute_conf(Pk,Pu,y_known,classes,qdict):
    pred_k=np.array(classes)[Pk.argmax(axis=1)]; pred_u=np.array(classes)[Pu.argmax(axis=1)]
    accept_k,nc_k=conf_accept(Pk,pred_k,classes,qdict); accept_u,nc_u=conf_accept(Pu,pred_u,classes,qdict)
    fpr=1.0-float(accept_k.mean()); udr=1.0-float(accept_u.mean())
    if accept_k.sum()>0:
        macro,bal=eval_known(y_known[accept_k],pred_k[accept_k],labels=classes); acc=float((y_known[accept_k].values==pred_k[accept_k]).mean())
    else: macro,bal,acc=0.0,0.0,0.0
    y_au=np.concatenate([np.zeros(len(nc_k)),np.ones(len(nc_u))]); s_au=np.concatenate([nc_k,nc_u])
    try: auroc=roc_auc_score(y_au,s_au)
    except: auroc=float('nan')
    return {'known_macro_f1':macro,'known_bal_acc':bal,'known_acc_accepted':acc,'coverage_known':float(accept_k.mean()),'fpr_known_reject':fpr,'udr_unknown_reject':udr,'auroc_unk_vs_known':auroc,'n_known':int(len(y_known)),'n_unknown':int(len(Pu)),'n_known_accepted':int(accept_k.sum()),'n_unknown_rejected':int((~accept_u).sum())}

# --- ToN-IoT ---
p=r"C:\Users\Admin\S3\Data\ToN-IoT\train_test_network.csv"
df=pd.read_csv(p)
df=df.dropna(subset=['type'])
df.columns=[c.strip() for c in df.columns]
label_col='type'
drop=['label','ts','src_ip','dst_ip','dns_query','http_uri','http_user_agent','http_orig_mime_types','http_resp_mime_types','weird_name','weird_addl','weird_notice','ssl_subject','ssl_issuer']
for c in drop:
    if c in df.columns: df=df.drop(columns=[c])
# clean
for c in df.columns:
    if c==label_col: continue
    if df[c].dtype==object or str(df[c].dtype).startswith('string'):
        s=df[c].astype(str).str.strip().replace({'-':np.nan,'':np.nan,'nan':np.nan,'None':np.nan,'<NA>':np.nan})
        lower=s.dropna().str.lower(); uniq=set(lower.unique())
        if len(uniq)>0 and uniq.issubset({'t','f','true','false','0','1','0.0','1.0'}):
            df[c]=pd.to_numeric(s.str.lower().map({'t':1,'f':0,'true':1,'false':0,'1':1,'0':0,'1.0':1,'0.0':0}), errors='coerce')
        else:
            converted=pd.to_numeric(s, errors='coerce')
            non_na=s.notna().sum()
            if non_na>0 and converted.notna().sum() >= max(10, int(0.7*non_na)):
                df[c]=converted
            else:
                df[c]=s.fillna('missing').astype(str)
# numeric cleanup
numcols=df.select_dtypes(include=[np.number]).columns
df[numcols]=df[numcols].replace([np.inf,-np.inf],np.nan)
for c in numcols:
    if df[c].isna().any():
        med=df[c].median(); df[c]=df[c].fillna(0 if pd.isna(med) else med)
# remaining object
for c in df.columns:
    if c==label_col: continue
    if df[c].dtype==object or str(df[c].dtype).startswith('string'):
        df[c]=df[c].fillna('missing').astype(str)

tr,te=train_test_split(df,test_size=0.4,random_state=42,stratify=df[label_col])
known=['normal','ddos','dos','injection','scanning','password']
unknown=['backdoor','xss','ransomware','mitm']
keep=set(known)|set(unknown)
tr=tr[tr[label_col].isin(keep)].copy(); te=te[te[label_col].isin(keep)].copy()
feat_cols=[c for c in tr.columns if c!=label_col]
merged=te.merge(tr.drop_duplicates(), on=feat_cols+[label_col], how='left', indicator=True)
te2=merged[merged['_merge']=='left_only'].drop(columns=['_merge']).copy()
fo=te2.merge(tr[feat_cols].drop_duplicates(), on=feat_cols, how='left', indicator=True)
te2=fo[fo['_merge']=='left_only'].drop(columns=['_merge']).copy().drop_duplicates().reset_index(drop=True)
train_known=tr[tr[label_col].isin(known)].copy(); test_known=te2[te2[label_col].isin(known)].copy(); test_unk=te2[te2[label_col].isin(unknown)].copy()
print('ToN-IoT stats', {'train_known':len(train_known),'test_known':len(test_known),'test_unk':len(test_unk),'test_clean':len(te2)}, flush=True)
Xtr=train_known[feat_cols]; ytr=train_known[label_col]
Xtk=test_known[feat_cols]; ytk=test_known[label_col]
Xtu=test_unk[feat_cols]; ytu=test_unk[label_col]
classes=known[:]; rows=[]
for seed in SEEDS:
    X_fit,X_cal,y_fit,y_cal=train_test_split(Xtr,ytr,test_size=0.2,random_state=seed,stratify=ytr)
    pipe,fit_s=fit_model(seed,X_fit,y_fit)
    Pk=predict_proba_safe(pipe,Xtk,classes); Pu=predict_proba_safe(pipe,Xtu,classes); Pcal=predict_proba_safe(pipe,X_cal,classes)
    pred_k=np.array(classes)[Pk.argmax(axis=1)]; macro,bal=eval_known(ytk,pred_k,labels=classes)
    rows.append({'dataset':'ToN-IoT','scenario':'S0_closed_known','seed':seed,'method':'closed','target_fpr':'','fit_s':fit_s,'known_macro_f1':macro,'known_bal_acc':bal,'known_acc_accepted':float((pred_k==ytk.values).mean()),'coverage_known':1.0,'fpr_known_reject':0.0,'udr_unknown_reject':0.0,'auroc_unk_vs_known':float('nan'),'n_known':len(Xtk),'n_unknown':0})
    for target_fpr in [0.05,0.10]:
        t=msp_threshold(Pcal,target_fpr); m=compute_msp(Pk,Pu,ytk,classes,t); m.update({'dataset':'ToN-IoT','scenario':'S1_open_world','seed':seed,'method':'msp','target_fpr':target_fpr,'fit_s':fit_s}); rows.append(m)
        q=conformal_q(Pcal,y_cal,classes,alpha=target_fpr); m=compute_conf(Pk,Pu,ytk,classes,q); m.update({'dataset':'ToN-IoT','scenario':'S1_open_world','seed':seed,'method':'conformal','target_fpr':target_fpr,'fit_s':fit_s}); rows.append(m)
    X_tcal,X_trem,y_tcal,y_trem=train_test_split(Xtk,ytk,test_size=0.9,random_state=seed,stratify=ytk)
    Pk_rem=predict_proba_safe(pipe,X_trem,classes); Ptcal=predict_proba_safe(pipe,X_tcal,classes)
    target_fpr=0.05
    q_src=conformal_q(Pcal,y_cal,classes,alpha=target_fpr); m=compute_conf(Pk_rem,Pu,y_trem,classes,q_src); m.update({'dataset':'ToN-IoT','scenario':'S3_recalibration','seed':seed,'method':'conformal_no_adapt','target_fpr':target_fpr,'fit_s':fit_s,'n_tcal':len(X_tcal)}); rows.append(m)
    q_tgt=conformal_q(Ptcal,y_tcal,classes,alpha=target_fpr); m=compute_conf(Pk_rem,Pu,y_trem,classes,q_tgt); m.update({'dataset':'ToN-IoT','scenario':'S3_recalibration','seed':seed,'method':'conformal_recalibrated','target_fpr':target_fpr,'fit_s':fit_s,'n_tcal':len(X_tcal)}); rows.append(m)
    t_src=msp_threshold(Pcal,target_fpr); m=compute_msp(Pk_rem,Pu,y_trem,classes,t_src); m.update({'dataset':'ToN-IoT','scenario':'S3_recalibration','seed':seed,'method':'msp_no_adapt','target_fpr':target_fpr,'fit_s':fit_s,'n_tcal':len(X_tcal)}); rows.append(m)
    t_tgt=msp_threshold(Ptcal,target_fpr); m=compute_msp(Pk_rem,Pu,y_trem,classes,t_tgt); m.update({'dataset':'ToN-IoT','scenario':'S3_recalibration','seed':seed,'method':'msp_recalibrated','target_fpr':target_fpr,'fit_s':fit_s,'n_tcal':len(X_tcal)}); rows.append(m)
    print(f'  DONE ToN-IoT seed={seed} fit={fit_s:.1f}s', flush=True)

pd.DataFrame(rows).to_csv(os.path.join(RESULTS,'metrics_toniot.csv'), index=False)
rdf=pd.DataFrame(rows); g=['dataset','scenario','method','target_fpr']
num=['known_macro_f1','known_bal_acc','known_acc_accepted','coverage_known','fpr_known_reject','udr_unknown_reject','auroc_unk_vs_known']
agg=rdf.groupby(g)[num].agg(['mean','std']).reset_index(); agg.columns=['_'.join([c for c in col if c]).strip('_') for col in agg.columns.values]
agg.to_csv(os.path.join(RESULTS,'summary_toniot.csv'), index=False)
show=agg[['scenario','method','target_fpr','known_macro_f1_mean','fpr_known_reject_mean','udr_unknown_reject_mean','auroc_unk_vs_known_mean']]
print(show.to_string(index=False))
