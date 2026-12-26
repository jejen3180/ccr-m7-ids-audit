import os, json, time, warnings, math
import numpy as np, pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
warnings.filterwarnings("ignore")
SEEDS=[42,43,44,45,46]
BASE=r"C:\Users\Admin\jejen3180\Literatur\Scopus\IDS\NOVELTY_EXPERIMENT"
RESULTS=os.path.join(BASE,"results")
os.makedirs(RESULTS,exist_ok=True)

class MLP(nn.Module):
    def __init__(self,d,nc):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,256),nn.ReLU(),nn.Dropout(0.2),nn.Linear(256,128),nn.ReLU(),nn.Dropout(0.2),nn.Linear(128,nc))
    def forward(self,x): return self.net(x)

def train_mlp(X,y,classes,seed=42,epochs=20,bs=1024):
    torch.manual_seed(seed); np.random.seed(seed)
    cls_to_i={c:i for i,c in enumerate(classes)}
    yi=np.array([cls_to_i[v] for v in y])
    ds=TensorDataset(torch.tensor(X,dtype=torch.float32), torch.tensor(yi,dtype=torch.long))
    dl=DataLoader(ds,batch_size=bs,shuffle=True)
    model=MLP(X.shape[1],len(classes))
    counts=np.bincount(yi,minlength=len(classes)).astype(float)
    w=counts.sum()/(len(classes)*np.maximum(counts,1))
    crit=nn.CrossEntropyLoss(weight=torch.tensor(w,dtype=torch.float32))
    opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    for ep in range(epochs):
        model.train()
        for xb,yb in dl:
            opt.zero_grad(); loss=crit(model(xb),yb); loss.backward(); opt.step()
    model.eval(); return model

def infer(model,X,bs=4096):
    model.eval(); outs=[]
    with torch.no_grad():
        for i in range(0,len(X),bs):
            xb=torch.tensor(X[i:i+bs],dtype=torch.float32)
            outs.append(model(xb).cpu().numpy())
    logits=np.concatenate(outs)
    e=np.exp(logits-logits.max(axis=1,keepdims=True)); prob=e/e.sum(axis=1,keepdims=True)
    return logits, prob

def energy(logits):
    return -(np.log(np.sum(np.exp(logits - logits.max(axis=1,keepdims=True)),axis=1)+1e-12) + logits.max(axis=1))

def build_preprocessor(X_train, max_cat_card=30):
    cat_all=[c for c in X_train.columns if (not pd.api.types.is_numeric_dtype(X_train[c]))]
    low_cat=[c for c in cat_all if X_train[c].nunique(dropna=False) <= max_cat_card]
    high_cat=[c for c in cat_all if c not in low_cat]
    num=[c for c in X_train.columns if c not in cat_all] + high_cat
    tr=[]
    if low_cat: tr.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), low_cat))
    if num: tr.append(("num", StandardScaler(), num))
    return ColumnTransformer(tr, remainder='drop'), low_cat, high_cat

def eval_known(y_true,y_pred,labels):
    return f1_score(y_true,y_pred,labels=labels,average='macro',zero_division=0), balanced_accuracy_score(y_true,y_pred)

def compute_score(Pk,Pu,y_known,classes,score_k,score_u,thr):
    pred_k=np.array(classes)[Pk.argmax(axis=1)]; pred_u=np.array(classes)[Pu.argmax(axis=1)]
    accept_k=score_k<=thr; accept_u=score_u<=thr
    fpr=1.0-float(accept_k.mean()); udr=1.0-float(accept_u.mean())
    if accept_k.sum()>0:
        macro,bal=eval_known(y_known[accept_k],pred_k[accept_k],classes); acc=float((y_known[accept_k].values==pred_k[accept_k]).mean())
    else: macro,bal,acc=0.0,0.0,0.0
    y_au=np.concatenate([np.zeros(len(score_k)),np.ones(len(score_u))]); s_au=np.concatenate([score_k,score_u])
    try: auroc=roc_auc_score(y_au,s_au)
    except: auroc=float('nan')
    return {'known_macro_f1':macro,'known_bal_acc':bal,'known_acc_accepted':acc,'coverage_known':float(accept_k.mean()),'fpr_known_reject':fpr,'udr_unknown_reject':udr,'auroc_unk_vs_known':auroc,'n_known':int(len(y_known)),'n_unknown':int(len(Pu)),'n_known_accepted':int(accept_k.sum()),'n_unknown_rejected':int((~accept_u).sum())}

def cap(df,label,max_per_class,seed=42):
    if max_per_class is None: return df
    parts=[]
    for k,g in df.groupby(label):
        parts.append(g.sample(n=max_per_class,random_state=seed) if len(g)>max_per_class else g)
    return pd.concat(parts).sample(frac=1.0,random_state=seed).reset_index(drop=True)

def clean_df(df, label_col, drop_cols):
    for c in drop_cols:
        if c in df.columns: df=df.drop(columns=[c])
    df.columns=[c.strip() for c in df.columns]
    label_col=label_col.strip()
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
    numcols=df.select_dtypes(include=[np.number]).columns
    df[numcols]=df[numcols].replace([np.inf,-np.inf],np.nan)
    for c in numcols:
        if df[c].isna().any():
            med=df[c].median(); df[c]=df[c].fillna(0 if pd.isna(med) else med)
    for c in df.columns:
        if c==label_col: continue
        if df[c].dtype==object or str(df[c].dtype).startswith('string'):
            df[c]=df[c].fillna('missing').astype(str)
    df=df.drop_duplicates().reset_index(drop=True)
    return df, label_col

def run_scenario(name, tr, te, label_col, known, unknown, drop_cols, cap_n=None):
    tr,label_col=clean_df(tr.copy(),label_col,drop_cols)
    te,_=clean_df(te.copy(),label_col,drop_cols)
    tr[label_col]=tr[label_col].astype(str).str.strip(); te[label_col]=te[label_col].astype(str).str.strip()
    tr=cap(tr,label_col,cap_n); te=cap(te,label_col,cap_n)
    keep=set(known)|set(unknown)
    tr=tr[tr[label_col].isin(keep)].copy(); te=te[te[label_col].isin(keep)].copy()
    feat_cols=[c for c in tr.columns if c!=label_col]
    common=[c for c in feat_cols if c in te.columns]
    tr=tr[common+[label_col]].copy(); te=te[common+[label_col]].copy(); feat_cols=common
    n_test_before=len(te)
    merged=te.merge(tr.drop_duplicates(), on=feat_cols+[label_col], how='left', indicator=True)
    te2=merged[merged['_merge']=='left_only'].drop(columns=['_merge']).copy()
    fo=te2.merge(tr[feat_cols].drop_duplicates(), on=feat_cols, how='left', indicator=True)
    te2=fo[fo['_merge']=='left_only'].drop(columns=['_merge']).copy().drop_duplicates().reset_index(drop=True)
    train_known=tr[tr[label_col].isin(known)].copy(); test_known=te2[te2[label_col].isin(known)].copy(); test_unk=te2[te2[label_col].isin(unknown)].copy()
    stats={'dataset':name,'train_rows':len(tr),'test_rows_clean':len(te2),'removed_overlap':n_test_before-len(te2),
           'train_known':len(train_known),'test_known':len(test_known),'test_unk':len(test_unk),
           'train_known_dist':train_known[label_col].value_counts().to_dict(),
           'test_known_dist':test_known[label_col].value_counts().to_dict(),
           'test_unk_dist':test_unk[label_col].value_counts().to_dict(),'cap':cap_n,'known':known,'unknown':unknown}
    print(f"[{name}] train_known={len(train_known)} test_known={len(test_known)} test_unk={len(test_unk)} removed_overlap={n_test_before-len(te2)}", flush=True)
    Xtr=train_known[feat_cols]; ytr=train_known[label_col]
    Xtk=test_known[feat_cols]; ytk=test_known[label_col]
    Xtu=test_unk[feat_cols]; ytu=test_unk[label_col]
    classes=known[:]
    rows=[]
    for seed in SEEDS:
        X_fit,X_cal,y_fit,y_cal=train_test_split(Xtr,ytr,test_size=0.2,random_state=seed,stratify=ytr)
        cat_all=[c for c in X_fit.columns if (not pd.api.types.is_numeric_dtype(X_fit[c]))]
        high_cat=[c for c in cat_all if X_fit[c].nunique(dropna=False) > 30]
        X_fit=X_fit.copy(); X_cal=X_cal.copy(); Xtk=Xtk.copy(); Xtu=Xtu.copy()
        for c in high_cat:
            freq=X_fit[c].value_counts(normalize=True)
            for _df in (X_fit,X_cal,Xtk,Xtu):
                _df[c]=_df[c].map(freq).fillna(0.0).astype(np.float32)
        pre,low_cat,_hc=build_preprocessor(X_fit)
        Xf=pre.fit_transform(X_fit).astype(np.float32); Xc=pre.transform(X_cal).astype(np.float32)
        Xk=pre.transform(Xtk).astype(np.float32); Xu=pre.transform(Xtu).astype(np.float32)
        model=train_mlp(Xf,y_fit.values,classes,seed=seed,epochs=20)
        Lc,Pc=infer(model,Xc); Lk,Pk=infer(model,Xk); Lu,Pu=infer(model,Xu)
        msp_c,msp_k,msp_u = 1-Pc.max(axis=1), 1-Pk.max(axis=1), 1-Pu.max(axis=1)
        en_c,en_k,en_u = energy(Lc), energy(Lk), energy(Lu)
        pred_k=np.array(classes)[Pk.argmax(axis=1)]; macro,bal=eval_known(ytk,pred_k,labels=classes)
        rows.append({'dataset':name,'scenario':'S0_closed_known','seed':seed,'method':'closed','target_fpr':'','known_macro_f1':macro,'known_bal_acc':bal,'fpr_known_reject':0.0,'udr_unknown_reject':0.0,'auroc_unk_vs_known':float('nan'),'n_known':len(Xtk),'n_unknown':0})
        for target_fpr in [0.05,0.10]:
            thr=float(np.quantile(msp_c,1-target_fpr))
            m=compute_score(Pk,Pu,ytk,classes,msp_k,msp_u,thr); m.update({'dataset':name,'scenario':'S1_open_world','seed':seed,'method':'msp','target_fpr':target_fpr}); rows.append(m)
            thr=float(np.quantile(en_c,1-target_fpr))
            m=compute_score(Pk,Pu,ytk,classes,en_k,en_u,thr); m.update({'dataset':name,'scenario':'S1_open_world','seed':seed,'method':'energy','target_fpr':target_fpr}); rows.append(m)
        X_tcal,X_trem,y_tcal,y_trem=train_test_split(Xtk,ytk,test_size=0.9,random_state=seed,stratify=ytk)
        Xtc=pre.transform(X_tcal).astype(np.float32); Xtrm=pre.transform(X_trem).astype(np.float32)
        Ltc,Ptc=infer(model,Xtc); Ltr,Ptr=infer(model,Xtrm)
        msp_tc,msp_tr=1-Ptc.max(axis=1),1-Ptr.max(axis=1)
        en_tc,en_tr=energy(Ltc), energy(Ltr)
        target_fpr=0.05
        for mname,sc_c,sc_trm,sc_u,sc_tc in [('msp',msp_c,msp_tr,msp_u,msp_tc),('energy',en_c,en_tr,en_u,en_tc)]:
            thr_src=float(np.quantile(sc_c,1-target_fpr))
            m=compute_score(Ptr,Pu,y_trem,classes,sc_trm,sc_u,thr_src); m.update({'dataset':name,'scenario':'S3_no_adapt','seed':seed,'method':mname+'_no_adapt','target_fpr':target_fpr,'n_tcal':len(X_tcal)}); rows.append(m)
            thr_tgt=float(np.quantile(sc_tc,1-target_fpr))
            m=compute_score(Ptr,Pu,y_trem,classes,sc_trm,sc_u,thr_tgt); m.update({'dataset':name,'scenario':'S3_recalibrated','seed':seed,'method':mname+'_recalibrated','target_fpr':target_fpr,'n_tcal':len(X_tcal)}); rows.append(m)
        print(f"  DONE {name} seed={seed}", flush=True)
    return rows, stats

# CICIDS2017 stratified (consistent with previous good run, anti-leakage)
base_cic=r"C:\Users\Admin\S3\Data\CICIDS2017"
files=sorted([f for f in os.listdir(base_cic) if f.endswith('.csv')])
dfs=[]
for f in files:
    df=pd.read_csv(os.path.join(base_cic,f)); df.columns=[c.strip() for c in df.columns]; dfs.append(df)
cdf=pd.concat(dfs,ignore_index=True).rename(columns={'Label':'label'})
cdf['label']=cdf['label'].astype(str).str.strip()
cdf.loc[cdf['label'].str.contains('Brute Force',na=False),'label']='WebAttack-BruteForce'
cdf.loc[cdf['label'].str.contains('XSS',na=False),'label']='WebAttack-XSS'
cdf.loc[cdf['label'].str.contains('Sql Injection',na=False),'label']='WebAttack-SqlInjection'
cdf=cdf.replace([np.inf,-np.inf],np.nan)
numcols=cdf.select_dtypes(include=[np.number]).columns
for c in numcols: cdf[c]=cdf[c].fillna(0)
cdf=cdf.drop_duplicates().reset_index(drop=True)
# stratified split
trc,tec=train_test_split(cdf,test_size=0.4,random_state=42,stratify=cdf['label'])
known_c=['BENIGN','DoS Hulk','PortScan','DDoS','DoS GoldenEye','FTP-Patator','SSH-Patator']
unknown_c=['DoS slowloris','DoS Slowhttptest','Bot','WebAttack-BruteForce','WebAttack-XSS','WebAttack-SqlInjection','Infiltration','Heartbleed']
rows_c,st_c=run_scenario('CICIDS2017', trc, tec, 'label', known_c, unknown_c, ['Flow ID','Source IP','Destination IP','Timestamp','Src IP','Dst IP','Src Port'], cap_n=50000)

# ToN-IoT stratified
ton=pd.read_csv(r"C:\Users\Admin\S3\Data\ToN-IoT\train_test_network.csv")
ton=ton.dropna(subset=['type']); ton.columns=[c.strip() for c in ton.columns]
trt,tet=train_test_split(ton,test_size=0.4,random_state=42,stratify=ton['type'])
known_t=['normal','ddos','dos','injection','scanning','password']
unknown_t=['backdoor','xss','ransomware','mitm']
drop_t=['label','ts','src_ip','dst_ip','dns_query','http_uri','http_user_agent','http_orig_mime_types','http_resp_mime_types','weird_name','weird_addl','weird_notice','ssl_subject','ssl_issuer']
rows_t,st_t=run_scenario('ToN-IoT', trt, tet, 'type', known_t, unknown_t, drop_t, cap_n=None)

all_rows=rows_c+rows_t
pd.DataFrame(all_rows).to_csv(os.path.join(RESULTS,'metrics_cicids_toniot_mlp.csv'), index=False)
with open(os.path.join(RESULTS,'data_stats_cicids_toniot_mlp.json'),'w') as f: json.dump([st_c,st_t],f,indent=2, default=str)
rdf=pd.DataFrame(all_rows)
g=['dataset','scenario','method','target_fpr']
num=['known_macro_f1','known_bal_acc','fpr_known_reject','udr_unknown_reject','auroc_unk_vs_known']
agg=rdf.groupby(g)[num].agg(['mean','std']).reset_index(); agg.columns=['_'.join([c for c in col if c]).strip('_') for col in agg.columns.values]
agg.to_csv(os.path.join(RESULTS,'summary_cicids_toniot_mlp.csv'), index=False)
print(agg[['dataset','scenario','method','target_fpr','fpr_known_reject_mean','udr_unknown_reject_mean','auroc_unk_vs_known_mean']].to_string(index=False))
