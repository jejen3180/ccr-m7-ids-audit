import json, os, time, warnings, math
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
warnings.filterwarnings("ignore")
SEEDS=[42,43,44,45,46]
BASE=r"C:\Users\Admin\jejen3180\Literatur\Scopus\IDS\NOVELTY_EXPERIMENT"
RESULTS=os.path.join(BASE,"results")
os.makedirs(RESULTS,exist_ok=True)

class AE(nn.Module):
    def __init__(self, d):
        super().__init__()
        h=max(16, min(64, d//2))
        z=max(8, min(32, d//4))
        self.enc=nn.Sequential(nn.Linear(d,h),nn.ReLU(),nn.Linear(h,z),nn.ReLU())
        self.dec=nn.Sequential(nn.Linear(z,h),nn.ReLU(),nn.Linear(h,d))
    def forward(self,x):
        r=self.dec(self.enc(x)); return r

def train_ae(X_train, seed=42, epochs=15, bs=1024):
    torch.manual_seed(seed); np.random.seed(seed)
    d=X_train.shape[1]
    model=AE(d)
    opt=torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn=nn.MSELoss()
    ds=TensorDataset(torch.tensor(X_train,dtype=torch.float32))
    dl=DataLoader(ds,batch_size=bs,shuffle=True)
    model.train()
    for ep in range(epochs):
        for (xb,) in dl:
            opt.zero_grad(); r=model(xb); loss=loss_fn(r,xb); loss.backward(); opt.step()
    model.eval()
    return model

def recon_error(model, X, bs=4096):
    model.eval(); errs=[]
    with torch.no_grad():
        for i in range(0,len(X),bs):
            xb=torch.tensor(X[i:i+bs],dtype=torch.float32)
            r=model(xb)
            e=((xb-r)**2).mean(dim=1).cpu().numpy(); errs.append(e)
    return np.concatenate(errs)

# load UNSW
TRAIN_CSV=r"C:\Users\Admin\S3\PROJECT\Model UNSW-Nb15\a part of training and testing set\UNSW_NB15_training-set.csv"
TEST_CSV=r"C:\Users\Admin\S3\PROJECT\Model UNSW-Nb15\a part of training and testing set\UNSW_NB15_testing-set.csv"
KNOWN=['Normal','Generic','Exploits','DoS','Reconnaissance']
UNKNOWN=['Fuzzers','Backdoor','Analysis','Shellcode','Worms']
CAT_COLS=['proto','service','state']; LABEL='attack_cat'
train=pd.read_csv(TRAIN_CSV); test=pd.read_csv(TEST_CSV)
for df in (train,test):
    if 'id' in df.columns: df.drop(columns=['id'],inplace=True)
train=train.drop_duplicates().reset_index(drop=True); test=test.drop_duplicates().reset_index(drop=True)
feat_label_cols=list(train.columns)
merged=test.merge(train[feat_label_cols].drop_duplicates(), on=feat_label_cols, how='left', indicator=True)
test=merged[merged['_merge']=='left_only'].drop(columns=['_merge']).copy()
feat_cols=[c for c in train.columns if c not in ['attack_cat','label']]
feat_overlap=test.merge(train[feat_cols].drop_duplicates(), on=feat_cols, how='left', indicator=True)
test=feat_overlap[feat_overlap['_merge']=='left_only'].drop(columns=['_merge']).copy()
test=test.drop_duplicates().reset_index(drop=True)
train_known=train[train[LABEL].isin(KNOWN)].copy()
test_known=test[test[LABEL].isin(KNOWN)].copy(); test_unk=test[test[LABEL].isin(UNKNOWN)].copy()
X_train_full=train_known[feat_cols]; y_train_full=train_known[LABEL]
X_test_known=test_known[feat_cols]; y_test_known=test_known[LABEL]
X_test_unk=test_unk[feat_cols]; y_test_unk=test_unk[LABEL]
classes=KNOWN[:]

def build_preprocessor(X_train):
    cat=[c for c in CAT_COLS if c in X_train.columns]; num=[c for c in X_train.columns if c not in cat]
    pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat),('num',StandardScaler(),num)])
    return pre

def fit_rf(seed,X_fit,y_fit):
    pre=build_preprocessor(X_fit)
    pipe=Pipeline([('pre',pre),('clf',RandomForestClassifier(n_estimators=300,random_state=seed,n_jobs=-1,class_weight='balanced_subsample'))])
    t0=time.time(); pipe.fit(X_fit,y_fit); return pipe,time.time()-t0

def prob_safe(pipe,X,classes):
    proba=pipe.predict_proba(X); cc=list(pipe.named_steps['clf'].classes_)
    out=np.zeros((len(X),len(classes)))
    for i,c in enumerate(classes):
        if c in cc: out[:,i]=proba[:,cc.index(c)]
    s=out.sum(axis=1,keepdims=True); s[s==0]=1; return out/s

def eval_known(y_true,y_pred,labels):
    return f1_score(y_true,y_pred,labels=labels,average='macro',zero_division=0), balanced_accuracy_score(y_true,y_pred)

def conf_q(Pcal,y_cal,classes,alpha):
    cls={c:i for i,c in enumerate(classes)}; idx=np.array([cls[y] for y in y_cal])
    scores=1.0-Pcal[np.arange(len(y_cal)),idx]; q={}
    for c in classes:
        m=(y_cal==c).values
        if m.sum()==0: q[c]=1.0
        else:
            sc=scores[m]; n=len(sc); k=min(max(int(math.ceil((n+1)*(1-alpha))),1),n); q[c]=float(np.sort(sc)[k-1])
    n=len(scores); k=min(max(int(math.ceil((n+1)*(1-alpha))),1),n); q['__global__']=float(np.sort(scores)[k-1]); return q

def conf_accept(P,pred,classes,qdict):
    cls={c:i for i,c in enumerate(classes)}; idx=np.array([cls[p] for p in pred])
    nc=1.0-P[np.arange(len(pred)),idx]; thr=np.array([qdict.get(p,qdict['__global__']) for p in pred])
    return nc<=thr,nc

def compute(Pk,Pu,y_known,classes,method,thr=None,qdict=None,score_k=None,score_u=None):
    pred_k=np.array(classes)[Pk.argmax(axis=1)]; pred_u=np.array(classes)[Pu.argmax(axis=1)]
    if method=='msp':
        accept_k=Pk.max(axis=1)>=thr; accept_u=Pu.max(axis=1)>=thr; unc_k=1-Pk.max(axis=1); unc_u=1-Pu.max(axis=1)
    elif method=='conformal':
        accept_k,nc_k=conf_accept(Pk,pred_k,classes,qdict); accept_u,nc_u=conf_accept(Pu,pred_u,classes,qdict); unc_k,unc_u=nc_k,nc_u
    elif method=='score':
        accept_k=score_k<=thr; accept_u=score_u<=thr; unc_k,unc_u=score_k,score_u
    else: raise ValueError(method)
    fpr=1.0-float(accept_k.mean()); udr=1.0-float(accept_u.mean())
    if accept_k.sum()>0:
        macro,bal=eval_known(y_known[accept_k],pred_k[accept_k],classes); acc=float((y_known[accept_k].values==pred_k[accept_k]).mean())
    else: macro,bal,acc=0.0,0.0,0.0
    y_au=np.concatenate([np.zeros(len(unc_k)),np.ones(len(unc_u))]); s_au=np.concatenate([unc_k,unc_u])
    try: auroc=roc_auc_score(y_au,s_au)
    except: auroc=float('nan')
    return {'known_macro_f1':macro,'known_bal_acc':bal,'known_acc_accepted':acc,'coverage_known':float(accept_k.mean()),'fpr_known_reject':fpr,'udr_unknown_reject':udr,'auroc_unk_vs_known':auroc,'n_known':int(len(y_known)),'n_unknown':int(len(Pu)),'n_known_accepted':int(accept_k.sum()),'n_unknown_rejected':int((~accept_u).sum())}

rows=[]
for seed in SEEDS:
    X_fit,X_cal,y_fit,y_cal=train_test_split(X_train_full,y_train_full,test_size=0.2,random_state=seed,stratify=y_train_full)
    pipe,fit_s=fit_rf(seed,X_fit,y_fit)
    pre=pipe.named_steps['pre']
    Xf=pre.transform(X_fit); Xc=pre.transform(X_cal); Xk=pre.transform(X_test_known); Xu=pre.transform(X_test_unk)
    ae=train_ae(Xf, seed=seed, epochs=15)
    rc=recon_error(ae,Xc); rk=recon_error(ae,Xk); ru=recon_error(ae,Xu)
    Pcal=prob_safe(pipe,X_cal,classes); Pk=prob_safe(pipe,X_test_known,classes); Pu=prob_safe(pipe,X_test_unk,classes)
    # normalize recon by cal stats
    r_lo,r_hi=np.quantile(rc,0.01), np.quantile(rc,0.99)
    def rnorm(r): 
        return np.clip((r-r_lo)/(r_hi-r_lo+1e-12),0,10)
    rn_c,rn_k,rn_u=rnorm(rc),rnorm(rk),rnorm(ru)
    msp_c,msp_k,msp_u=1-Pcal.max(axis=1),1-Pk.max(axis=1),1-Pu.max(axis=1)
    # hybrid score
    for w in [0.0,0.3,0.5,0.7,1.0]:
        sc_c=(1-w)*msp_c + w*rn_c; sc_k=(1-w)*msp_k + w*rn_k; sc_u=(1-w)*msp_u + w*rn_u
        for target_fpr in [0.05,0.10]:
            thr=float(np.quantile(sc_c,1-target_fpr))
            m=compute(Pk,Pu,y_test_known,classes,method='score',thr=thr,score_k=sc_k,score_u=sc_u)
            m.update({'scenario':'S1_open_world','seed':seed,'method':f'hybrid_ae_w{w}','target_fpr':target_fpr,'fit_s':fit_s})
            rows.append(m)
    # conformal baseline
    for target_fpr in [0.05,0.10]:
        q=conf_q(Pcal,y_cal,classes,alpha=target_fpr)
        m=compute(Pk,Pu,y_test_known,classes,method='conformal',qdict=q)
        m.update({'scenario':'S1_open_world','seed':seed,'method':'conformal','target_fpr':target_fpr,'fit_s':fit_s}); rows.append(m)
        thr=float(np.quantile(msp_c,1-target_fpr))
        m=compute(Pk,Pu,y_test_known,classes,method='msp',thr=1-np.quantile(Pcal.max(axis=1),target_fpr))
        m.update({'scenario':'S1_open_world','seed':seed,'method':'msp','target_fpr':target_fpr,'fit_s':fit_s}); rows.append(m)
    # S3 recalibration for best hybrid w=0.5 and conformal
    X_tcal,X_trem,y_tcal,y_trem=train_test_split(X_test_known,y_test_known,test_size=0.9,random_state=seed,stratify=y_test_known)
    Pk_rem=prob_safe(pipe,X_trem,classes); Ptcal=prob_safe(pipe,X_tcal,classes)
    Xtc=pre.transform(X_tcal); Xtrm=pre.transform(X_trem)
    rt=recon_error(ae,Xtc); rtr=recon_error(ae,Xtrm)
    rn_tc,rn_tr=rnorm(rt),rnorm(rtr)
    msp_tc,msp_tr=1-Ptcal.max(axis=1),1-Pk_rem.max(axis=1)
    target_fpr=0.05
    # conformal
    q_src=conf_q(Pcal,y_cal,classes,alpha=target_fpr)
    m=compute(Pk_rem,Pu,y_trem,classes,method='conformal',qdict=q_src); m.update({'scenario':'S3_recalibration','seed':seed,'method':'conformal_no_adapt','target_fpr':target_fpr}); rows.append(m)
    q_tgt=conf_q(Ptcal,y_tcal,classes,alpha=target_fpr)
    m=compute(Pk_rem,Pu,y_trem,classes,method='conformal',qdict=q_tgt); m.update({'scenario':'S3_recalibration','seed':seed,'method':'conformal_recalibrated','target_fpr':target_fpr}); rows.append(m)
    for w in [0.3,0.5,0.7]:
        sc_c=(1-w)*msp_c+w*rn_c; sc_rem=(1-w)*msp_tr+w*rn_tr; sc_u2=(1-w)*msp_u+w*rn_u
        thr_src=float(np.quantile(sc_c,1-target_fpr))
        m=compute(Pk_rem,Pu,y_trem,classes,method='score',thr=thr_src,score_k=sc_rem,score_u=sc_u2); m.update({'scenario':'S3_recalibration','seed':seed,'method':f'hybrid_ae_w{w}_no_adapt','target_fpr':target_fpr}); rows.append(m)
        sc_tc=(1-w)*msp_tc+w*rn_tc
        thr_tgt=float(np.quantile(sc_tc,1-target_fpr))
        m=compute(Pk_rem,Pu,y_trem,classes,method='score',thr=thr_tgt,score_k=sc_rem,score_u=sc_u2); m.update({'scenario':'S3_recalibration','seed':seed,'method':f'hybrid_ae_w{w}_recalibrated','target_fpr':target_fpr}); rows.append(m)
    print(f'DONE seed={seed}', flush=True)

pd.DataFrame(rows).to_csv(os.path.join(RESULTS,'metrics_unsw_ae.csv'), index=False)
rdf=pd.DataFrame(rows); g=['scenario','method','target_fpr']
num=['known_macro_f1','known_bal_acc','fpr_known_reject','udr_unknown_reject','auroc_unk_vs_known']
agg=rdf.groupby(g)[num].agg(['mean','std']).reset_index(); agg.columns=['_'.join([c for c in col if c]).strip('_') for col in agg.columns.values]
agg.to_csv(os.path.join(RESULTS,'summary_unsw_ae.csv'), index=False)
show=agg[['scenario','method','target_fpr','fpr_known_reject_mean','udr_unknown_reject_mean','auroc_unk_vs_known_mean']]
print(show.to_string(index=False))
