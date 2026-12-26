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
    # coerce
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
    # anti-leakage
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
    print(f"  known_dist={stats['train_known_dist']}", flush=True)
    print(f"  unk_dist={stats['test_unk_dist']}", flush=True)
    Xtr=train_known[feat_cols]; ytr=train_known[label_col]
    Xtk=test_known[feat_cols]; ytk=test_known[label_col]
    Xtu=test_unk[feat_cols]; ytu=test_unk[label_col]
    classes=known[:]
    rows=[]
    for seed in SEEDS:
        X_fit,X_cal,y_fit,y_cal=train_test_split(Xtr,ytr,test_size=0.2,random_state=seed,stratify=ytr)
        pre=build_preprocessor(X_fit)
        Xf=pre.fit_transform(X_fit).astype(np.float32); Xc=pre.transform(X_cal).astype(np.float32)
        Xk=pre.transform(Xtk).astype(np.float32); Xu=pre.transform(Xtu).astype(np.float32)
        model=train_mlp(Xf,y_fit.values,classes,seed=seed,epochs=20)
        Lc,Pc=infer(model,Xc); Lk,Pk=infer(model,Xk); Lu,Pu=infer(model,Xu)
        msp_c,msp_k,msp_u = 1-Pc.max(axis=1), 1-Pk.max(axis=1), 1-Pu.max(axis=1)
        en_c,en_k,en_u = energy(Lc), energy(Lk), energy(Lu)
        # S0
        pred_k=np.array(classes)[Pk.argmax(axis=1)]; macro,bal=eval_known(ytk,pred_k,labels=classes)
        rows.append({'dataset':name,'scenario':'S0_closed_known','seed':seed,'method':'closed','target_fpr':'','known_macro_f1':macro,'known_bal_acc':bal,'fpr_known_reject':0.0,'udr_unknown_reject':0.0,'auroc_unk_vs_known':float('nan'),'n_known':len(Xtk),'n_unknown':0})
        for target_fpr in [0.05,0.10]:
            thr=float(np.quantile(msp_c,1-target_fpr))
            m=compute_score(Pk,Pu,ytk,classes,msp_k,msp_u,thr); m.update({'dataset':name,'scenario':'S1_open_world','seed':seed,'method':'msp','target_fpr':target_fpr}); rows.append(m)
            thr=float(np.quantile(en_c,1-target_fpr))
            m=compute_score(Pk,Pu,ytk,classes,en_k,en_u,thr); m.update({'dataset':name,'scenario':'S1_open_world','seed':seed,'method':'energy','target_fpr':target_fpr}); rows.append(m)
        # S3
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

# ----- Dataset 1: UNSW-NB15 (official split) -----
TRAIN_CSV=r"C:\Users\Admin\S3\PROJECT\Model UNSW-Nb15\a part of training and testing set\UNSW_NB15_training-set.csv"
TEST_CSV=r"C:\Users\Admin\S3\PROJECT\Model UNSW-Nb15\a part of training and testing set\UNSW_NB15_testing-set.csv"
tr=pd.read_csv(TRAIN_CSV); te=pd.read_csv(TEST_CSV)
for df in (tr,te):
    if 'id' in df.columns: df.drop(columns=['id'],inplace=True)
KNOWN=['Normal','Generic','Exploits','DoS','Reconnaissance']
UNKNOWN=['Fuzzers','Backdoor','Analysis','Shellcode','Worms']
rows1,st1=run_scenario('UNSW-NB15', tr, te, 'attack_cat', KNOWN, UNKNOWN, ['label'], cap_n=None)

# ----- Dataset 2: CICIDS2017 day-scenario split -----
base=r"C:\Users\Admin\S3\Data\CICIDS2017"
files=sorted([f for f in os.listdir(base) if f.endswith('.csv')])
dfs=[]
for f in files:
    df=pd.read_csv(os.path.join(base,f)); df.columns=[c.strip() for c in df.columns]; df['__source_file']=f; dfs.append(df)
cdf=pd.concat(dfs,ignore_index=True).rename(columns={'Label':'label'})
cdf['label']=cdf['label'].astype(str).str.strip()
cdf.loc[cdf['label'].str.contains('Brute Force',na=False),'label']='WebAttack-BruteForce'
cdf.loc[cdf['label'].str.contains('XSS',na=False),'label']='WebAttack-XSS'
cdf.loc[cdf['label'].str.contains('Sql Injection',na=False),'label']='WebAttack-SqlInjection'
cdf=cdf.replace([np.inf,-np.inf],np.nan)
numcols=cdf.select_dtypes(include=[np.number]).columns
for c in numcols: cdf[c]=cdf[c].fillna(0)
train_files={'Monday-WorkingHours.pcap_ISCX.csv','Tuesday-WorkingHours.pcap_ISCX.csv','Wednesday-workingHours.pcap_ISCX.csv','Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv'}
test_files={'Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv','Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv','Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv','Friday-WorkingHours-Morning.pcap_ISCX.csv'}
# Known classes appear in both train and test? Need BENIGN in both, and we include DDoS in train only as known? better make known appear in train and benign in both.
# Design: known = BENIGN, DoS Hulk, DoS GoldenEye, DoS slowloris, DoS Slowhttptest, FTP-Patator, SSH-Patator, DDoS (trained on Mon/Tue/Wed/Fri-DDos)
# unknown = PortScan, Bot, Infiltration, WebAttack-* (appear in test days)
# test known = BENIGN from test days (shifted BENIGN) + none of the known attacks appear in test files except none. so known test is BENIGN only.
# That's limited but explicit. Let's also include PortScan as known? PortScan is in Fri-PortScan (test file) - then it would be unknown by file split. No.
# Better: train on Mon,Tue,Wed,Fri-PortScan; test on Thu-web,Thu-infil,Fri-DDoS,Fri-Bot. known={BENIGN,DoS Hulk,DoS GoldenEye,DoS slowloris,DoS Slowhttptest,FTP-Patator,SSH-Patator,PortScan} unknown={DDoS,Bot,Infiltration,WebAttack-* ,Heartbleed}
train_files2={'Monday-WorkingHours.pcap_ISCX.csv','Tuesday-WorkingHours.pcap_ISCX.csv','Wednesday-workingHours.pcap_ISCX.csv','Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv'}
test_files2={'Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv','Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv','Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv','Friday-WorkingHours-Morning.pcap_ISCX.csv'}
known2=['BENIGN','DoS Hulk','DoS GoldenEye','DoS slowloris','DoS Slowhttptest','FTP-Patator','SSH-Patator','PortScan']
unknown2=['DDoS','Bot','Infiltration','WebAttack-BruteForce','WebAttack-XSS','WebAttack-SqlInjection','Heartbleed']
tr2=cdf[cdf['__source_file'].isin(train_files2)].copy(); te2=cdf[cdf['__source_file'].isin(test_files2)].copy()
# drop source file later in clean
rows2,st2=run_scenario('CICIDS2017-day-split', tr2, te2, 'label', known2, unknown2, ['Flow ID','Source IP','Destination IP','Timestamp','Src IP','Dst IP','Src Port','__source_file'], cap_n=30000)

# ----- Dataset 3: X-IIoTID temporal/class split -----
x=pd.read_csv(r"C:\Users\Admin\S3\Data\X-IIoTID\X-IIoTID dataset.csv", low_memory=False)
# make binary-ish normal vs attacks by class2, but we need multiclass known. Use class1 as label.
# Known: Normal + large attack families. Unknown: rare/different ones.
x=x.rename(columns={'class1':'label'})
x['label']=x['label'].astype(str).str.strip()
# drop obvious IDs / timestamps
drop_x=['Date','Timestamp','Scr_IP','Des_IP','Scr_port','Des_port']
# choose known/unknown by size and semantics
# known: Normal, RDOS, Scanning_vulnerability, Generic_scanning, BruteForce, MQTT_cloud_broker_subscription, Discovering_resources
# unknown: Exfiltration, insider_malcious, Modbus_register_reading, False_data_injection, C&C, Dictionary, TCP Relay, fuzzing, Reverse_shell, crypto-ransomware, MitM, Fake_notification
known3=['Normal','RDOS','Scanning_vulnerability','Generic_scanning','BruteForce','MQTT_cloud_broker_subscription','Discovering_resources']
unknown3=['Exfiltration','insider_malcious','Modbus_register_reading','False_data_injection','C&C','Dictionary','TCP Relay','fuzzing','Reverse_shell','crypto-ransomware','MitM','Fake_notification']
# temporal-ish split by Date: sort by Date and split 60/40
x['Date_parsed']=pd.to_datetime(x['Date'], errors='coerce')
x=x.sort_values(['Date_parsed']).reset_index(drop=True)
# stratified-by-label split within sorted order not trivial; use 60/40 random stratified but keep as domain shift proxy? better use date-based: first 60% rows as train, last 40% as test
cut=int(len(x)*0.6)
tr3=x.iloc[:cut].copy(); te3=x.iloc[cut:].copy()
# also ensure unknown not in train
rows3,st3=run_scenario('X-IIoTID-split', tr3, te3, 'label', known3, unknown3, drop_x+['Date_parsed','class2','class3'], cap_n=30000)

all_rows=rows1+rows2+rows3
all_stats=[st1,st2,st3]
pd.DataFrame(all_rows).to_csv(os.path.join(RESULTS,'metrics_main_3datasets.csv'), index=False)
with open(os.path.join(RESULTS,'data_stats_main_3datasets.json'),'w') as f: json.dump(all_stats,f,indent=2, default=str)
rdf=pd.DataFrame(all_rows)
g=['dataset','scenario','method','target_fpr']
num=['known_macro_f1','known_bal_acc','known_acc_accepted','coverage_known','fpr_known_reject','udr_unknown_reject','auroc_unk_vs_known']
agg=rdf.groupby(g)[num].agg(['mean','std']).reset_index(); agg.columns=['_'.join([c for c in col if c]).strip('_') for col in agg.columns.values]
agg.to_csv(os.path.join(RESULTS,'summary_main_3datasets.csv'), index=False)
show=agg[['dataset','scenario','method','target_fpr','known_macro_f1_mean','fpr_known_reject_mean','udr_unknown_reject_mean','auroc_unk_vs_known_mean']]
print('\n=== SUMMARY ===')
print(show.to_string(index=False))
