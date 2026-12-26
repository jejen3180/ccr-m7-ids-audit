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

def build_preprocessor(X_train):
    cat=[c for c in X_train.columns if (not pd.api.types.is_numeric_dtype(X_train[c]))]
    num=[c for c in X_train.columns if c not in cat]
    tr=[]
    if cat: tr.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    if num: tr.append(("num", StandardScaler(), num))
    return ColumnTransformer(tr, remainder='drop')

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

# ---- CICIDS2017 day/scenario split ----
base=r"C:\Users\Admin\S3\Data\CICIDS2017"
files=sorted([f for f in os.listdir(base) if f.endswith('.csv')])
dfs=[]
for f in files:
    df=pd.read_csv(os.path.join(base,f)); df.columns=[c.strip() for c in df.columns]
    df['__source_file']=f
    dfs.append(df)
df=pd.concat(dfs,ignore_index=True).rename(columns={'Label':'label'})
df['label']=df['label'].astype(str).str.strip()
df.loc[df['label'].str.contains('Brute Force',na=False),'label']='WebAttack-BruteForce'
df.loc[df['label'].str.contains('XSS',na=False),'label']='WebAttack-XSS'
df.loc[df['label'].str.contains('Sql Injection',na=False),'label']='WebAttack-SqlInjection'
df=df.replace([np.inf,-np.inf],np.nan)
numcols=df.select_dtypes(include=[np.number]).columns
for c in numcols: df[c]=df[c].fillna(0)
drop_cols=['Flow ID','Source IP','Destination IP','Timestamp','Src IP','Dst IP','Src Port','__source_file']
source_col='__source_file'
# define split
train_files={'Monday-WorkingHours.pcap_ISCX.csv','Tuesday-WorkingHours.pcap_ISCX.csv','Wednesday-workingHours.pcap_ISCX.csv'}
test_files={'Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv','Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv','Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv','Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv','Friday-WorkingHours-Morning.pcap_ISCX.csv'}
known=['BENIGN','FTP-Patator','SSH-Patator','DoS Hulk','DoS GoldenEye','DoS slowloris','DoS Slowhttptest','Heartbleed']
unknown=['Infiltration','WebAttack-BruteForce','WebAttack-XSS','WebAttack-SqlInjection','Bot','PortScan','DDoS']

# cap for runtime
def cap(df,label,max_per_class,seed=42):
    parts=[]
    for k,g in df.groupby(label):
        parts.append(g.sample(n=max_per_class,random_state=seed) if len(g)>max_per_class else g)
    return pd.concat(parts).sample(frac=1.0,random_state=seed).reset_index(drop=True)

df=cap(df,'label',30000)
tr=df[df[source_col].isin(train_files)].copy()
te=df[df[source_col].isin(test_files)].copy()
# keep relevant labels
keep=set(known)|set(unknown)
tr=tr[tr['label'].isin(keep)].copy(); te=te[te['label'].isin(keep)].copy()
# clean columns
for c in drop_cols:
    if c in tr.columns: tr=tr.drop(columns=[c])
    if c in te.columns: te=te.drop(columns=[c])
feat_cols=[c for c in tr.columns if c!='label']
common=[c for c in feat_cols if c in te.columns]
tr=tr[common+['label']].copy(); te=te[common+['label']].copy(); feat_cols=common
# anti-leakage
merged=te.merge(tr.drop_duplicates(), on=feat_cols+['label'], how='left', indicator=True)
te2=merged[merged['_merge']=='left_only'].drop(columns=['_merge']).copy()
fo=te2.merge(tr[feat_cols].drop_duplicates(), on=feat_cols, how='left', indicator=True)
te2=fo[fo['_merge']=='left_only'].drop(columns=['_merge']).copy().drop_duplicates().reset_index(drop=True)
train_known=tr[tr['label'].isin(known)].copy(); test_known=te2[te2['label'].isin(known)].copy(); test_unk=te2[te2['label'].isin(unknown)].copy()
print('CICIDS2017-day-split', {'train_known':len(train_known),'test_known':len(test_known),'test_unk':len(test_unk),'train_known_dist':train_known['label'].value_counts().to_dict(),'test_unk_dist':test_unk['label'].value_counts().to_dict()}, flush=True)

Xtr=train_known[feat_cols]; ytr=train_known['label']
Xtk=test_known[feat_cols]; ytk=test_known['label']
Xtu=test_unk[feat_cols]; ytu=test_unk['label']
classes=known[:]
rows=[]
for seed in SEEDS:
    X_fit,X_cal,y_fit,y_cal=train_test_split(Xtr,ytr,test_size=0.2,random_state=seed,stratify=ytr)
    pre=build_preprocessor(X_fit)
    Xf=pre.fit_transform(X_fit).astype(np.float32); Xc=pre.transform(X_cal).astype(np.float32)
    Xk=pre.transform(Xtk).astype(np.float32); Xu=pre.transform(Xtu).astype(np.float32)
    model=train_mlp(Xf,y_fit.values,classes,seed=seed,epochs=15)
    Lc,Pc=infer(model,Xc); Lk,Pk=infer(model,Xk); Lu,Pu=infer(model,Xu)
    msp_c,msp_k,msp_u = 1-Pc.max(axis=1), 1-Pk.max(axis=1), 1-Pu.max(axis=1)
    en_c,en_k,en_u = energy(Lc), energy(Lk), energy(Lu)
    for target_fpr in [0.05,0.10]:
        thr=float(np.quantile(msp_c,1-target_fpr))
        m=compute_score(Pk,Pu,ytk,classes,msp_k,msp_u,thr); m.update({'dataset':'CICIDS2017-day-split','scenario':'S1_open_world','seed':seed,'method':'mlp_msp','target_fpr':target_fpr}); rows.append(m)
        thr=float(np.quantile(en_c,1-target_fpr))
        m=compute_score(Pk,Pu,ytk,classes,en_k,en_u,thr); m.update({'dataset':'CICIDS2017-day-split','scenario':'S1_open_world','seed':seed,'method':'mlp_energy','target_fpr':target_fpr}); rows.append(m)
    # S3
    X_tcal,X_trem,y_tcal,y_trem=train_test_split(Xtk,ytk,test_size=0.9,random_state=seed,stratify=ytk)
    Xtc=pre.transform(X_tcal).astype(np.float32); Xtrm=pre.transform(X_trem).astype(np.float32)
    Ltc,Ptc=infer(model,Xtc); Ltr,Ptr=infer(model,Xtrm)
    msp_tc,msp_tr=1-Ptc.max(axis=1),1-Ptr.max(axis=1)
    en_tc,en_tr=energy(Ltc), energy(Ltr)
    target_fpr=0.05
    thr_src=float(np.quantile(msp_c,1-target_fpr)); m=compute_score(Ptr,Pu,y_trem,classes,msp_tr,msp_u,thr_src); m.update({'dataset':'CICIDS2017-day-split','scenario':'S3_recalibration','seed':seed,'method':'mlp_msp_no_adapt','target_fpr':target_fpr}); rows.append(m)
    thr_tgt=float(np.quantile(msp_tc,1-target_fpr)); m=compute_score(Ptr,Pu,y_trem,classes,msp_tr,msp_u,thr_tgt); m.update({'dataset':'CICIDS2017-day-split','scenario':'S3_recalibration','seed':seed,'method':'mlp_msp_recalibrated','target_fpr':target_fpr}); rows.append(m)
    thr_src=float(np.quantile(en_c,1-target_fpr)); m=compute_score(Ptr,Pu,y_trem,classes,en_tr,en_u,thr_src); m.update({'dataset':'CICIDS2017-day-split','scenario':'S3_recalibration','seed':seed,'method':'mlp_energy_no_adapt','target_fpr':target_fpr}); rows.append(m)
    thr_tgt=float(np.quantile(en_tc,1-target_fpr)); m=compute_score(Ptr,Pu,y_trem,classes,en_tr,en_u,thr_tgt); m.update({'dataset':'CICIDS2017-day-split','scenario':'S3_recalibration','seed':seed,'method':'mlp_energy_recalibrated','target_fpr':target_fpr}); rows.append(m)
    print(f'DONE seed={seed}', flush=True)

pd.DataFrame(rows).to_csv(os.path.join(RESULTS,'metrics_cicids2017_daysplit_mlp.csv'), index=False)
rdf=pd.DataFrame(rows); g=['dataset','scenario','method','target_fpr']
num=['known_macro_f1','known_bal_acc','fpr_known_reject','udr_unknown_reject','auroc_unk_vs_known']
agg=rdf.groupby(g)[num].agg(['mean','std']).reset_index(); agg.columns=['_'.join([c for c in col if c]).strip('_') for col in agg.columns.values]
agg.to_csv(os.path.join(RESULTS,'summary_cicids2017_daysplit_mlp.csv'), index=False)
print(agg[['scenario','method','target_fpr','fpr_known_reject_mean','udr_unknown_reject_mean','auroc_unk_vs_known_mean']].to_string(index=False))
