
"""Smoke test: UNSW only, 2 partitions x 1 seed, v5 metrics/aggregation.
Saves raw scores (.npz) and partition manifest. Checks Claude's smoke criteria.
"""
import os, json, argparse, warnings, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from partitions_v5 import sample_partitions, as_runner_parts
from metrics_v5 import evaluate_v5
from aggregate_v5 import partition_table, bootstrap_ci, paired_compare

# reuse loaders/utilities from v4
import run_audit_v4 as v4

RES = os.path.join(os.path.dirname(__file__), "..", "results", "audit_v5_smoke")
os.makedirs(RES, exist_ok=True)

def main():
    name='unsw'
    tr0, te0, _parts_old, benign, extra = v4.load_unsw()
    # compute counts on the actual train/test windows used
    # UNSW uses official split: tr0 is train, te0 is test
    train_counts = tr0['label'].value_counts().to_dict()
    test_counts = te0['label'].value_counts().to_dict()
    parts_meta = sample_partitions(train_counts, test_counts, benign=benign,
                                   n_partitions=2, seed=2026,
                                   n_unknown_range=(3,5), min_known_train=200,
                                   min_unknown_test=300, min_per_unknown_test=1,
                                   max_jaccard=0.9)
    parts = as_runner_parts(parts_meta)
    manifest = {'dataset':name,'seed':2026,'n_partitions':len(parts_meta),'partitions':[]}
    rows=[]; raw_store={}
    seeds=[42]
    for pi,(known,unknown) in enumerate(parts):
        meta = parts_meta[pi]
        manifest['partitions'].append({**meta,'partition':pi,'seeds':seeds})
        for seed in seeds:
            tr_raw, te_raw = tr0.copy(), te0.copy()
            tr_k, te_k, te_u, st = v4.split_clean(tr_raw, te_raw, known, unknown, None, seed)
            try:
                X_fit, X_cal, y_fit, y_cal = train_test_split(
                    tr_k.drop(columns="label"), tr_k["label"], test_size=0.2,
                    random_state=seed, stratify=tr_k["label"])
            except ValueError:
                X_fit, X_cal, y_fit, y_cal = train_test_split(
                    tr_k.drop(columns="label"), tr_k["label"], test_size=0.2,
                    random_state=seed)
            pre = v4.build_pre(X_fit)
            Xf = pre.fit_transform(X_fit).astype(np.float32); Xc = pre.transform(X_cal).astype(np.float32)
            Xk = pre.transform(te_k.drop(columns="label")).astype(np.float32)
            Xu = pre.transform(te_u.drop(columns="label")).astype(np.float32)
            yk, yu = te_k["label"].values, te_u["label"].values
            classes = list(known)
            score_sets, pk, pu = v4.mlp_scores(Xf, y_fit.values, Xc, Xk, Xu, classes, seed)
            score_sets.update(v4.maha_scores(Xf, y_fit.values, Xc, Xk, Xu, classes))
            if len(Xf) > 60000:
                ix = np.random.RandomState(seed).choice(len(Xf), 60000, replace=False)
                score_sets.update(v4.ae_scores(Xf[ix], Xc, Xk, Xu, seed))
            else:
                score_sets.update(v4.ae_scores(Xf, Xc, Xk, Xu, seed))
            score_sets.update(v4.knn_scores(Xf, y_fit.values, Xc, Xk, Xu, seed))
            all_idx = np.arange(len(yk))
            try:
                cal_idx, eval_idx = train_test_split(all_idx, test_size=0.10, random_state=seed+1000, stratify=yk)
            except ValueError:
                cal_idx, eval_idx = train_test_split(all_idx, test_size=0.10, random_state=seed+1000)
            for mname,(sc,sk,su,pk_m,pu_m) in score_sets.items():
                has_class = mname != 'ae'  # explicit per method
                # save raw scores
                np.savez_compressed(os.path.join(RES, f'raw_{name}_p{pi}_s{seed}_{mname}.npz'),
                    sc=sc,sk=sk,su=su,pk=pk_m,pu=pu_m,yk=yk,yu=yu,cal_idx=cal_idx,eval_idx=eval_idx)
                for alpha in (0.05,0.10):
                    thr = float(np.quantile(sc, 1-alpha))
                    m = evaluate_v5(sc,sk,su,yk,yu,pk_m,pu_m,classes,benign,thr,has_class_pred=has_class)
                    m.update(dataset=name,partition=pi,seed=seed,method=mname,target_fpr=alpha,scenario='S1_open_world',threshold=thr)
                    rows.append(m)
                    thr_re = float(np.quantile(sk[cal_idx],1-alpha))
                    m_re = evaluate_v5(sc,sk[eval_idx],su,yk[eval_idx],yu,pk_m[eval_idx],pu_m,classes,benign,thr_re,has_class_pred=has_class)
                    m_re.update(dataset=name,partition=pi,seed=seed,method=mname,target_fpr=alpha,scenario='S3_recalibration',threshold=thr_re)
                    rows.append(m_re)
            print(f'{name} p{pi} seed={seed} done', flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(os.path.join(RES,'metrics_unsw_smoke.csv'), index=False)
    with open(os.path.join(RES,'partition_manifest_unsw.json'),'w') as f: json.dump(manifest,f,indent=2)
    # aggregate (partition-level; will be descriptive because n_partitions<6)
    tab = partition_table(df)
    bootstrap_ci(tab).to_csv(os.path.join(RES,'ci_unsw_smoke.csv'), index=False)
    paired_compare(tab,'msp','energy').to_csv(os.path.join(RES,'tests_unsw_smoke.csv'), index=False)
    # smoke checks
    checks=[]
    s1=df[(df.scenario=='S1_open_world')&(df.target_fpr==0.05)]
    # oscr NaN for AE
    ae_oscr = s1[s1.method=='ae']['oscr'].tolist()
    checks.append(('ae_oscr_is_nan', all(pd.isna(x) for x in ae_oscr), ae_oscr))
    # delta/clf_only only for classifier methods
    for m in ['ae','msp','energy','maha','knn']:
        sub=s1[s1.method==m]
        has_delta = sub['delta_attack_det'].notna().any()
        checks.append((f'{m}_delta_present', has_delta, None))
    # clf_only identical for msp and energy same partition/seed
    for (pi,seed),g in s1[s1.method.isin(['msp','energy'])].groupby(['partition','seed']):
        a=g[g.method=='msp'][['clf_only_benign_far','clf_only_attack_det']].iloc[0]
        b=g[g.method=='energy'][['clf_only_benign_far','clf_only_attack_det']].iloc[0]
        same = np.allclose(a.values.astype(float), b.values.astype(float), equal_nan=True)
        checks.append((f'clf_only_identical_p{pi}_s{seed}', same, {'msp':a.to_dict(),'energy':b.to_dict()}))
    # AUROC consistency bound
    for _,r in s1.iterrows():
        if pd.notna(r['auroc']) and pd.notna(r['fpr_at_tpr95']):
            ok = r['auroc'] >= 0.95*(1-r['fpr_at_tpr95']) - 1e-6
            checks.append((f"auroc_bound_{r['method']}_p{int(r['partition'])}", ok, {'auroc':r['auroc'],'fpr_at_tpr95':r['fpr_at_tpr95']}))
    with open(os.path.join(RES,'smoke_checks.json'),'w') as f: json.dump(checks,f,indent=2,default=str)
    for c in checks: print(c[0], c[1])
    print('WROTE smoke outputs to', RES)

if __name__=='__main__':
    main()
