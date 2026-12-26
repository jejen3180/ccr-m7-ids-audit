import json, os, time, warnings, math
import numpy as np, pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.covariance import EmpiricalCovariance
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
warnings.filterwarnings("ignore")
SEEDS=[42,43,44,45,46]
BASE=r"C:\Users\Admin\jejen3180\Literatur\Scopus\IDS\NOVELTY_EXPERIMENT"
RESULTS=os.path.join(BASE,"results")
TRAIN_CSV=r"C:\Users\Admin\S3\PROJECT\Model UNSW-Nb15\a part of training and testing set\UNSW_NB15_training-set.csv"
TEST_CSV=r"C:\Users\Admin\S3\PROJECT\Model UNSW-Nb15\a part of training and testing set\UNSW_NB15_testing-set.csv"
KNOWN=['Normal','Generic','Exploits','DoS','Reconnaissance']
UNKNOWN=['Fuzzers','Backdoor','Analysis','Shellcode','Worms']
CAT_COLS=['proto','service','state']; LABEL='attack_cat'

class MLP(nn.Module):
    def __init__(self,d,nc):
        super().__init__()
        self.fc1=nn.Linear(d,256); self.fc2=nn.Linear(256,128); self.fc3=nn.Linear(128,nc)
        self.drop=nn.Dropout(0.2)
    def forward(self,x):
        h=torch.relu(self.fc1(x)); h=self.drop(h)
        z=torch.relu(self.fc2(h)); z2=self.drop(z)
        out=self.fc3(z2)
        return out, z  # logits, penultimate

def train_mlp(X,y,classes,seed=42,epochs=25,bs=1024):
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
            opt.zero_grad(); logits,_=model(xb); loss=crit(logits,yb); loss.backward(); opt.step()
    model.eval(); return model

def infer(model,X,bs=4096):
    model.eval(); logits_list=[]; feat_list=[]
    with torch.no_grad():
        for i in range(0,len(X),bs):
            xb=torch.tensor(X[i:i+bs],dtype=torch.float32)
            lo,fe=model(xb); logits_list.append(lo.cpu().numpy()); feat_list.append(fe.cpu().numpy())
    logits=np.concatenate(logits_list); feats=np.concatenate(feat_list)
    e=np.exp(logits-logits.max(axis=1,keepdims=True)); prob=e/e.sum(axis=1,keepdims=True)
    return logits, prob, feats

def energy(logits):
    return -(np.log(np.sum(np.exp(logits - logits.max(axis=1,keepdims=True)),axis=1)+1e-12) + logits.max(axis=1))

# data
train=pd.read_csv(TRAIN_CSV); test=pd.read_csv(TEST_CSV)
for df in (train,test):
    if 'id' in df.columns: df.drop(columns=['id'],inplace=True)
train=train.drop_duplicates().reset_index(drop=True); test=test.drop_duplicates().reset_index(drop=True)
feat_label_cols=list(train.columns)
merged=test.merge(train[feat_label_cols].drop_duplicates(), on=feat_label_cols, how='left', indicator=True)
test=merged[merged['_merge']=='left_only'].drop(columns=['_merge']).copy()
feat_cols=[c for c in train.columns if c not in ['attack_cat','label']]
feat_overlap=test.merge(train[feat_cols].drop_duplicates(), on=feat_cols, how='left', indicator=True)
test=feat_overlap[feat_overlap['_merge']=='left_only'].drop(columns=['_merge']).copy().drop_duplicates().reset_index(drop=True)
train_known=train[train[LABEL].isin(KNOWN)].copy()
test_known=test[test[LABEL].isin(KNOWN)].copy(); test_unk=test[test[LABEL].isin(UNKNOWN)].copy()
X_train_full=train_known[feat_cols]; y_train_full=train_known[LABEL]
X_test_known=test_known[feat_cols]; y_test_known=test_known[LABEL]
X_test_unk=test_unk[feat_cols]; y_test_unk=test_unk[LABEL]
classes=KNOWN[:]

def build_preprocessor(X_train):
    cat=[c for c in CAT_COLS if c in X_train.columns]; num=[c for c in X_train.columns if c not in cat]
    return ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat),('num',StandardScaler(),num)])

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
    return {'known_macro_f1':macro,'known_bal_acc':bal,'coverage_known':float(accept_k.mean()),'fpr_known_reject':fpr,'udr_unknown_reject':udr,'auroc_unk_vs_known':auroc,'n_known':int(len(y_known)),'n_unknown':int(len(Pu))}

def maha_scores(feats, means, inv_cov, classes, pred):
    # min mahalanobis over class means? or use predicted class
    cls_to_i={c:i for i,c in enumerate(classes)}
    # distance to predicted class mean
    dists=[]
    for i,p in enumerate(pred):
        mu=means[cls_to_i[p]]; diff=feats[i]-mu
        d=float(np.sqrt(max(diff.dot(inv_cov).dot(diff),0)))
        dists.append(d)
    return np.array(dists)

rows=[]
for seed in SEEDS:
    X_fit,X_cal,y_fit,y_cal=train_test_split(X_train_full,y_train_full,test_size=0.2,random_state=seed,stratify=y_train_full)
    pre=build_preprocessor(X_fit)
    Xf=pre.fit_transform(X_fit).astype(np.float32); Xc=pre.transform(X_cal).astype(np.float32)
    Xk=pre.transform(X_test_known).astype(np.float32); Xu=pre.transform(X_test_unk).astype(np.float32)
    model=train_mlp(Xf,y_fit.values,classes,seed=seed,epochs=25)
    Lc,Pc,Fc=infer(model,Xc); Lk,Pk,Fk=infer(model,Xk); Lu,Pu,Fu=infer(model,Xu)
    # class means from fit
    Lf,Pf,Ff=infer(model,Xf)
    means=[]
    for c in classes:
        mask=(y_fit.values==c)
        means.append(Ff[mask].mean(axis=0))
    means=np.stack(means)
    # shared cov
    centered=[]
    for i,c in enumerate(classes):
        mask=(y_fit.values==c)
        centered.append(Ff[mask]-means[i])
    centered=np.concatenate(centered,axis=0)
    cov=np.cov(centered,rowvar=False) + 1e-5*np.eye(centered.shape[1])
    inv_cov=np.linalg.pinv(cov)

    pred_c=np.array(classes)[Pc.argmax(axis=1)]; pred_k=np.array(classes)[Pk.argmax(axis=1)]; pred_u=np.array(classes)[Pu.argmax(axis=1)]
    maha_c=maha_scores(Fc,means,inv_cov,classes,pred_c)
    maha_k=maha_scores(Fk,means,inv_cov,classes,pred_k)
    maha_u=maha_scores(Fu,means,inv_cov,classes,pred_u)

    msp_c,msp_k,msp_u = 1-Pc.max(axis=1), 1-Pk.max(axis=1), 1-Pu.max(axis=1)
    en_c,en_k,en_u = energy(Lc), energy(Lk), energy(Lu)

    def norm(cal,arr):
        lo,hi=np.quantile(cal,0.01),np.quantile(cal,0.99)
        return np.clip((arr-lo)/(hi-lo+1e-12),-5,5)
    en_c_n,en_k_n,en_u_n=norm(en_c,en_c),norm(en_c,en_k),norm(en_c,en_u)
    ma_c_n,ma_k_n,ma_u_n=norm(maha_c,maha_c),norm(maha_c,maha_k),norm(maha_c,maha_u)
    ms_c_n,ms_k_n,ms_u_n=norm(msp_c,msp_c),norm(msp_c,msp_k),norm(msp_c,msp_u)

    for target_fpr in [0.05,0.10]:
        for name,sc_c,sc_k,sc_u in [
            ('msp',msp_c,msp_k,msp_u),
            ('energy',en_c,en_k,en_u),
            ('mahalanobis',maha_c,maha_k,maha_u),
            ('hyb_energy_maha',(en_c_n+ma_c_n)/2,(en_k_n+ma_k_n)/2,(en_u_n+ma_u_n)/2),
            ('hyb_msp_energy_maha',(ms_c_n+en_c_n+ma_c_n)/3,(ms_k_n+en_k_n+ma_k_n)/3,(ms_u_n+en_u_n+ma_u_n)/3),
        ]:
            thr=float(np.quantile(sc_c,1-target_fpr))
            m=compute_score(Pk,Pu,y_test_known,classes,sc_k,sc_u,thr)
            m.update({'scenario':'S1_open_world','seed':seed,'method':name,'target_fpr':target_fpr})
            rows.append(m)
    # S3 for best candidates
    X_tcal,X_trem,y_tcal,y_trem=train_test_split(X_test_known,y_test_known,test_size=0.9,random_state=seed,stratify=y_test_known)
    Xtc=pre.transform(X_tcal).astype(np.float32); Xtrm=pre.transform(X_trem).astype(np.float32)
    Ltc,Ptc,Ftc=infer(model,Xtc); Ltr,Ptr,Ftr=infer(model,Xtrm)
    pred_tc=np.array(classes)[Ptc.argmax(axis=1)]; pred_tr=np.array(classes)[Ptr.argmax(axis=1)]
    maha_tc=maha_scores(Ftc,means,inv_cov,classes,pred_tc); maha_tr=maha_scores(Ftr,means,inv_cov,classes,pred_tr)
    msp_tc,msp_tr=1-Ptc.max(axis=1),1-Ptr.max(axis=1)
    en_tc,en_tr=energy(Ltc), energy(Ltr)
    en_tc_n,ma_tc_n,ms_tc_n=norm(en_c,en_tc),norm(maha_c,maha_tc),norm(msp_c,msp_tc)
    en_tr_n,ma_tr_n,ms_tr_n=norm(en_c,en_tr),norm(maha_c,maha_tr),norm(msp_c,msp_tr)
    target_fpr=0.05
    for name,sc_c,sc_trm,sc_u,sc_tc in [
        ('energy',en_c,en_tr,en_u,en_tc),
        ('mahalanobis',maha_c,maha_tr,maha_u,maha_tc),
        ('hyb_energy_maha',(en_c_n+ma_c_n)/2,(en_tr_n+ma_tr_n)/2,(en_u_n+ma_u_n)/2,(en_tc_n+ma_tc_n)/2),
    ]:
        thr_src=float(np.quantile(sc_c,1-target_fpr))
        m=compute_score(Ptr,Pu,y_trem,classes,sc_trm,sc_u,thr_src); m.update({'scenario':'S3_recalibration','seed':seed,'method':name+'_no_adapt','target_fpr':target_fpr}); rows.append(m)
        thr_tgt=float(np.quantile(sc_tc,1-target_fpr))
        m=compute_score(Ptr,Pu,y_trem,classes,sc_trm,sc_u,thr_tgt); m.update({'scenario':'S3_recalibration','seed':seed,'method':name+'_recalibrated','target_fpr':target_fpr}); rows.append(m)
    print(f'DONE seed={seed}', flush=True)

pd.DataFrame(rows).to_csv(os.path.join(RESULTS,'metrics_unsw_mlp_maha.csv'), index=False)
rdf=pd.DataFrame(rows); g=['scenario','method','target_fpr']
num=['known_macro_f1','known_bal_acc','fpr_known_reject','udr_unknown_reject','auroc_unk_vs_known']
agg=rdf.groupby(g)[num].agg(['mean','std']).reset_index(); agg.columns=['_'.join([c for c in col if c]).strip('_') for col in agg.columns.values]
agg.to_csv(os.path.join(RESULTS,'summary_unsw_mlp_maha.csv'), index=False)
print(agg[['scenario','method','target_fpr','fpr_known_reject_mean','udr_unknown_reject_mean','auroc_unk_vs_known_mean']].to_string(index=False))
