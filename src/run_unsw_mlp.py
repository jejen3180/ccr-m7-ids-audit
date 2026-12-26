import json, os, time, warnings, math
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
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
        self.net=nn.Sequential(nn.Linear(d,256),nn.ReLU(),nn.Dropout(0.2),nn.Linear(256,128),nn.ReLU(),nn.Dropout(0.2),nn.Linear(128,nc))
    def forward(self,x): return self.net(x)

def train_mlp(X,y,classes,seed=42,epochs=20,bs=1024):
    torch.manual_seed(seed); np.random.seed(seed)
    cls_to_i={c:i for i,c in enumerate(classes)}
    yi=np.array([cls_to_i[v] for v in y])
    ds=TensorDataset(torch.tensor(X,dtype=torch.float32), torch.tensor(yi,dtype=torch.long))
    dl=DataLoader(ds,batch_size=bs,shuffle=True)
    model=MLP(X.shape[1],len(classes))
    # class weights
    counts=np.bincount(yi,minlength=len(classes)).astype(float)
    w=counts.sum()/(len(classes)*np.maximum(counts,1))
    crit=nn.CrossEntropyLoss(weight=torch.tensor(w,dtype=torch.float32))
    opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    model.train()
    for ep in range(epochs):
        for xb,yb in dl:
            opt.zero_grad(); loss=crit(model(xb),yb); loss.backward(); opt.step()
    model.eval(); return model

def logits_and_prob(model,X,bs=4096):
    model.eval(); outs=[]
    with torch.no_grad():
        for i in range(0,len(X),bs):
            xb=torch.tensor(X[i:i+bs],dtype=torch.float32)
            outs.append(model(xb).cpu().numpy())
    logits=np.concatenate(outs)
    # softmax
    e=np.exp(logits-logits.max(axis=1,keepdims=True)); prob=e/e.sum(axis=1,keepdims=True)
    return logits, prob

def energy_score(logits): # higher = more unknown (less confident)
    return -np.log(np.sum(np.exp(logits),axis=1)+1e-12) * -1  # -energy = -(-logsumexp)=logsumexp; we want higher=unknown so use -logsumexp? standard: energy = -logsumexp(logits); lower(more negative)=known confident. unknown -> higher (closer to 0)
    # actually energy = -T*logsumexp(logits/T). T=1. known confident -> very negative. unknown -> less negative (higher). So score = energy is higher for unknown.

def energy(logits):
    return -np.log(np.sum(np.exp(logits - logits.max(axis=1,keepdims=True)),axis=1)+1e-12) - logits.max(axis=1) # = -logsumexp; more negative = known. higher = unknown

# reuse data load from v1 logic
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

def compute_conf(Pk,Pu,y_known,classes,qdict):
    pred_k=np.array(classes)[Pk.argmax(axis=1)]; pred_u=np.array(classes)[Pu.argmax(axis=1)]
    accept_k,nc_k=conf_accept(Pk,pred_k,classes,qdict); accept_u,nc_u=conf_accept(Pu,pred_u,classes,qdict)
    fpr=1.0-float(accept_k.mean()); udr=1.0-float(accept_u.mean())
    if accept_k.sum()>0:
        macro,bal=eval_known(y_known[accept_k],pred_k[accept_k],classes); acc=float((y_known[accept_k].values==pred_k[accept_k]).mean())
    else: macro,bal,acc=0.0,0.0,0.0
    y_au=np.concatenate([np.zeros(len(nc_k)),np.ones(len(nc_u))]); s_au=np.concatenate([nc_k,nc_u])
    try: auroc=roc_auc_score(y_au,s_au)
    except: auroc=float('nan')
    return {'known_macro_f1':macro,'known_bal_acc':bal,'known_acc_accepted':acc,'coverage_known':float(accept_k.mean()),'fpr_known_reject':fpr,'udr_unknown_reject':udr,'auroc_unk_vs_known':auroc,'n_known':int(len(y_known)),'n_unknown':int(len(Pu)),'n_known_accepted':int(accept_k.sum()),'n_unknown_rejected':int((~accept_u).sum())}

rows=[]
for seed in SEEDS:
    X_fit,X_cal,y_fit,y_cal=train_test_split(X_train_full,y_train_full,test_size=0.2,random_state=seed,stratify=y_train_full)
    pre=build_preprocessor(X_fit)
    Xf=pre.fit_transform(X_fit); Xc=pre.transform(X_cal); Xk=pre.transform(X_test_known); Xu=pre.transform(X_test_unk)
    model=train_mlp(Xf,y_fit.values,classes,seed=seed,epochs=25)
    Lc,Pc=logits_and_prob(model,Xc); Lk,Pk=logits_and_prob(model,Xk); Lu,Pu=logits_and_prob(model,Xu)
    # scores: higher = more unknown
    msp_c,msp_k,msp_u = 1-Pc.max(axis=1), 1-Pk.max(axis=1), 1-Pu.max(axis=1)
    en_c,en_k,en_u = energy(Lc), energy(Lk), energy(Lu) # higher = unknown
    # normalize energy to quantiles
    elo,ehi=np.quantile(en_c,0.01),np.quantile(en_c,0.99)
    en_c_n=np.clip((en_c-elo)/(ehi-elo+1e-12),-5,5); en_k_n=np.clip((en_k-elo)/(ehi-elo+1e-12),-5,5); en_u_n=np.clip((en_u-elo)/(ehi-elo+1e-12),-5,5)
    mlo,mhi=np.quantile(msp_c,0.01),np.quantile(msp_c,0.99)
    msp_c_n=np.clip((msp_c-mlo)/(mhi-mlo+1e-12),-5,5); msp_k_n=np.clip((msp_k-mlo)/(mhi-mlo+1e-12),-5,5); msp_u_n=np.clip((msp_u-mlo)/(mhi-mlo+1e-12),-5,5)

    for target_fpr in [0.05,0.10]:
        # msp
        thr=float(np.quantile(msp_c,1-target_fpr))
        m=compute_score(Pk,Pu,y_test_known,classes,msp_k,msp_u,thr); m.update({'scenario':'S1_open_world','seed':seed,'method':'mlp_msp','target_fpr':target_fpr}); rows.append(m)
        # energy
        thr=float(np.quantile(en_c,1-target_fpr))
        m=compute_score(Pk,Pu,y_test_known,classes,en_k,en_u,thr); m.update({'scenario':'S1_open_world','seed':seed,'method':'mlp_energy','target_fpr':target_fpr}); rows.append(m)
        # conformal
        q=conf_q(Pc,y_cal,classes,alpha=target_fpr)
        m=compute_conf(Pk,Pu,y_test_known,classes,q); m.update({'scenario':'S1_open_world','seed':seed,'method':'mlp_conformal','target_fpr':target_fpr}); rows.append(m)
        # hybrid msp+energy
        for w in [0.5]:
            sc_c=(1-w)*msp_c_n+w*en_c_n; sc_k=(1-w)*msp_k_n+w*en_k_n; sc_u=(1-w)*msp_u_n+w*en_u_n
            thr=float(np.quantile(sc_c,1-target_fpr))
            m=compute_score(Pk,Pu,y_test_known,classes,sc_k,sc_u,thr); m.update({'scenario':'S1_open_world','seed':seed,'method':'mlp_hybrid_msp_energy','target_fpr':target_fpr}); rows.append(m)
    # S3
    X_tcal,X_trem,y_tcal,y_trem=train_test_split(X_test_known,y_test_known,test_size=0.9,random_state=seed,stratify=y_test_known)
    Xtc=pre.transform(X_tcal); Xtrm=pre.transform(X_trem)
    Ltc,Ptc=logits_and_prob(model,Xtc); Ltr,Ptr=logits_and_prob(model,Xtrm)
    msp_tc,msp_tr=1-Ptc.max(axis=1),1-Ptr.max(axis=1)
    en_tc,en_tr=energy(Ltc), energy(Ltr)
    en_tc_n=np.clip((en_tc-elo)/(ehi-elo+1e-12),-5,5); en_tr_n=np.clip((en_tr-elo)/(ehi-elo+1e-12),-5,5)
    msp_tc_n=np.clip((msp_tc-mlo)/(mhi-mlo+1e-12),-5,5); msp_tr_n=np.clip((msp_tr-mlo)/(mhi-mlo+1e-12),-5,5)
    target_fpr=0.05
    # conformal
    q_src=conf_q(Pc,y_cal,classes,alpha=target_fpr)
    m=compute_conf(Ptr,Pu,y_trem,classes,q_src); m.update({'scenario':'S3_recalibration','seed':seed,'method':'mlp_conformal_no_adapt','target_fpr':target_fpr}); rows.append(m)
    q_tgt=conf_q(Ptc,y_tcal,classes,alpha=target_fpr)
    m=compute_conf(Ptr,Pu,y_trem,classes,q_tgt); m.update({'scenario':'S3_recalibration','seed':seed,'method':'mlp_conformal_recalibrated','target_fpr':target_fpr}); rows.append(m)
    # msp
    thr_src=float(np.quantile(msp_c,1-target_fpr)); m=compute_score(Ptr,Pu,y_trem,classes,msp_tr,msp_u,thr_src); m.update({'scenario':'S3_recalibration','seed':seed,'method':'mlp_msp_no_adapt','target_fpr':target_fpr}); rows.append(m)
    thr_tgt=float(np.quantile(msp_tc,1-target_fpr)); m=compute_score(Ptr,Pu,y_trem,classes,msp_tr,msp_u,thr_tgt); m.update({'scenario':'S3_recalibration','seed':seed,'method':'mlp_msp_recalibrated','target_fpr':target_fpr}); rows.append(m)
    # energy
    thr_src=float(np.quantile(en_c,1-target_fpr)); m=compute_score(Ptr,Pu,y_trem,classes,en_tr,en_u,thr_src); m.update({'scenario':'S3_recalibration','seed':seed,'method':'mlp_energy_no_adapt','target_fpr':target_fpr}); rows.append(m)
    thr_tgt=float(np.quantile(en_tc,1-target_fpr)); m=compute_score(Ptr,Pu,y_trem,classes,en_tr,en_u,thr_tgt); m.update({'scenario':'S3_recalibration','seed':seed,'method':'mlp_energy_recalibrated','target_fpr':target_fpr}); rows.append(m)
    print(f'DONE seed={seed}', flush=True)

pd.DataFrame(rows).to_csv(os.path.join(RESULTS,'metrics_unsw_mlp.csv'), index=False)
rdf=pd.DataFrame(rows); g=['scenario','method','target_fpr']
num=['known_macro_f1','known_bal_acc','fpr_known_reject','udr_unknown_reject','auroc_unk_vs_known']
agg=rdf.groupby(g)[num].agg(['mean','std']).reset_index(); agg.columns=['_'.join([c for c in col if c]).strip('_') for col in agg.columns.values]
agg.to_csv(os.path.join(RESULTS,'summary_unsw_mlp.csv'), index=False)
print(agg[['scenario','method','target_fpr','fpr_known_reject_mean','udr_unknown_reject_mean','auroc_unk_vs_known_mean']].to_string(index=False))
