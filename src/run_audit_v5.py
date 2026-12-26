
"""Audit v5: partition-level random splits + v5 metrics + raw score saving.
Run: python src/run_audit_v5.py --dataset unsw --n_partitions 10 --n_seeds 3
"""
import os, json, argparse, warnings, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from partitions_v5 import sample_partitions, as_runner_parts
from metrics_v5 import evaluate_v5
from aggregate_v5 import partition_table, bootstrap_ci, paired_compare
import run_audit_v4 as v4

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['unsw','cicids_day','xiiotid'])
    ap.add_argument('--n_partitions', type=int, default=10)
    ap.add_argument('--n_seeds', type=int, default=3)
    ap.add_argument('--part_seed', type=int, default=2026)
    ap.add_argument('--outdir', default=None)
    ap.add_argument('--part_start', type=int, default=0)
    ap.add_argument('--part_end', type=int, default=None)
    ap.add_argument('--part_list', default=None)
    ap.add_argument('--seed_list', default=None)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    name=args.dataset
    res = args.outdir or os.path.join(os.path.dirname(__file__), '..', 'results', 'audit_v5')
    os.makedirs(res, exist_ok=True)
    if name == 'unsw':
        tr0, te0, _old, benign, extra = v4.load_unsw(); drop_cols=()
        train_counts = tr0['label'].value_counts().to_dict(); test_counts = te0['label'].value_counts().to_dict()
        n_unk_range=(3,5)
    elif name == 'cicids_day':
        tr0, te0, _old, benign, _ = v4.load_cicids_day(); drop_cols=("Flow ID","Source IP","Destination IP","Timestamp")
        # counts based on full data labels present per day split logic is complex; use overall known-pool counts on train-day rows
        train_days = {"Monday-WorkingHours.pcap_ISCX.csv", "Tuesday-WorkingHours.pcap_ISCX.csv", "Wednesday-workingHours.pcap_ISCX.csv"}
        tr_days = tr0[tr0["__source_file"].isin(train_days)]
        train_counts = tr_days['label'].value_counts().to_dict()
        test_counts = tr0['label'].value_counts().to_dict() # conservative; sample_partitions checks test presence
        n_unk_range=(2,4)
    elif name == 'xiiotid':
        tr0, _drop, _old, benign, _ = v4.load_xiiotid(); te0=None
        # Leakage control: auxiliary label columns class2/class3, timestamps,
        # addresses and ports must never enter features.
        drop_cols = ("Date","Timestamp","Scr_IP","Des_IP","Scr_port","Des_port",
                     "__dt","class2","class3")
        cut=int(len(tr0)*0.6); tr_part, te_part = tr0.iloc[:cut], tr0.iloc[cut:]
        train_counts = tr_part['label'].value_counts().to_dict(); test_counts = te_part['label'].value_counts().to_dict()
        n_unk_range=(4,8)
    else:
        raise ValueError(name)

    if name == 'cicids_day':
        # Day-scenario shift: known pool is defined by >=200 rows in Mon/Tue/Wed;
        # unknown pool is held-out Thu/Fri attack classes with >=200 test rows.
        # Rare classes (<200 source-day rows: Heartbleed, Infiltration,
        # WebAttack-SqlInjection) are excluded rather than silently assigned.
        import itertools
        train_days = {"Monday-WorkingHours.pcap_ISCX.csv", "Tuesday-WorkingHours.pcap_ISCX.csv",
                      "Wednesday-workingHours.pcap_ISCX.csv"}
        test_days = set(tr0["__source_file"].unique()) - train_days
        src_c = tr0[tr0["__source_file"].isin(train_days)]["label"].value_counts().to_dict()
        tgt_c = tr0[tr0["__source_file"].isin(test_days)]["label"].value_counts().to_dict()
        known_pool = sorted([c for c, n in src_c.items() if n >= 200])
        unknown_pool = sorted([c for c, n in tgt_c.items() if c not in known_pool and n >= 200])
        cands = []
        for k in n_unk_range:
            cands += list(itertools.combinations(unknown_pool, k))
        rng_p = np.random.RandomState(args.part_seed)
        order = rng_p.permutation(len(cands))
        parts_meta = []
        for ix in order:
            u = sorted(cands[ix])
            if any(len(set(u) & set(p["unknown"])) / max(1, len(set(u) | set(p["unknown"]))) > 0.7
                   for p in parts_meta):
                continue
            nk, nu = len(known_pool), len(u)
            parts_meta.append(dict(known=known_pool, unknown=u,
                                   openness=float(1.0 - np.sqrt(2.0 * nk / (nk + (nk + nu)))),
                                   n_known_attack_in_test=1,
                                   excluded_rare_classes=sorted((set(src_c) | set(tgt_c))
                                                                - set(known_pool) - set(unknown_pool))))
            if len(parts_meta) >= args.n_partitions:
                break
    else:
        parts_meta = sample_partitions(train_counts, test_counts, benign=benign,
                                       n_partitions=args.n_partitions, seed=args.part_seed,
                                       n_unknown_range=n_unk_range, min_known_train=200,
                                       min_known_test_attack=1, min_unknown_test=200,
                                       min_per_unknown_test=1, max_jaccard=0.7)
    parts = as_runner_parts(parts_meta)
    seeds = [int(x) for x in args.seed_list.split(',')] if args.seed_list else list(range(42, 42+args.n_seeds))
    part_set = set(int(x) for x in args.part_list.split(',')) if args.part_list else None
    manifest = {'dataset':name,'part_seed':args.part_seed,'n_partitions':len(parts_meta),'n_seeds':len(seeds),'seeds':seeds,'partitions':[]}
    rows=[]; stats_all=[]; shifts=[]
    tag = f'_{args.tag}' if args.tag else ''
    end_pi = args.part_end if args.part_end is not None else len(parts)
    for pi,(known,unknown) in enumerate(parts):
        if pi < args.part_start or pi >= end_pi or (part_set is not None and pi not in part_set):
            continue
        meta = parts_meta[pi]
        manifest['partitions'].append({**meta,'partition':pi})
        for seed in seeds:
            if name == 'cicids_day':
                tr_raw, te_raw = v4.make_cicids_partition(tr0, known, unknown, seed)
            elif name == 'xiiotid':
                cut = int(len(tr0)*0.6)
                tr_raw = tr0.iloc[:cut].drop(columns=list(drop_cols), errors='ignore').copy()
                te_raw = tr0.iloc[cut:].drop(columns=list(drop_cols), errors='ignore').copy()
                still = [c for c in drop_cols if c in tr_raw.columns or c in te_raw.columns]
                if still:
                    raise RuntimeError(f'X-IIoTID leakage columns not dropped: {still}')
            else:
                tr_raw, te_raw = tr0.copy(), te0.copy()
            tr_k, te_k, te_u, st = v4.split_clean(tr_raw, te_raw, known, unknown, None if name!='cicids_day' else 30000, seed)
            st.update(dataset=name, partition=pi, seed=seed, known=known, unknown=unknown)
            stats_all.append(st)
            try:
                X_fit, X_cal, y_fit, y_cal = train_test_split(tr_k.drop(columns='label'), tr_k['label'], test_size=0.2, random_state=seed, stratify=tr_k['label'])
            except ValueError:
                X_fit, X_cal, y_fit, y_cal = train_test_split(tr_k.drop(columns='label'), tr_k['label'], test_size=0.2, random_state=seed)
            pre = v4.build_pre(X_fit)
            Xf = pre.fit_transform(X_fit).astype(np.float32); Xc = pre.transform(X_cal).astype(np.float32)
            Xk = pre.transform(te_k.drop(columns='label')).astype(np.float32)
            Xu = pre.transform(te_u.drop(columns='label')).astype(np.float32)
            yk, yu = te_k['label'].values, te_u['label'].values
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
                np.savez_compressed(os.path.join(res, f'raw_{name}_p{pi}_s{seed}_{mname}.npz'),
                    sc=sc,sk=sk,su=su,pk=np.asarray(pk_m),pu=np.asarray(pu_m),yk=yk,yu=yu,cal_idx=cal_idx,eval_idx=eval_idx)
                for alpha in (0.05,0.10):
                    thr = float(np.quantile(sc, 1-alpha))
                    m = evaluate_v5(sc,sk,su,yk,yu,pk_m,pu_m,classes,benign,thr,has_class_pred=has_class)
                    m.update(dataset=name,partition=pi,seed=seed,method=mname,target_fpr=alpha,scenario='S1_open_world',threshold=thr,openness=meta['openness'])
                    rows.append(m)
                    thr_re = float(np.quantile(sk[cal_idx],1-alpha))
                    m_re = evaluate_v5(sc,sk[eval_idx],su,yk[eval_idx],yu,pk_m[eval_idx],pu_m,classes,benign,thr_re,has_class_pred=has_class)
                    m_re.update(dataset=name,partition=pi,seed=seed,method=mname,target_fpr=alpha,scenario='S3_recalibration',threshold=thr_re,openness=meta['openness'])
                    rows.append(m_re)
            if seed == seeds[0]:
                shifts.append(dict(dataset=name,partition=pi,openness=meta['openness'],
                                   mmd_known_train_vs_known_test=v4.mmd_shallow(Xf,Xk,seed=seed),
                                   mmd_known_train_vs_unknown_test=v4.mmd_shallow(Xf,Xu,seed=seed),
                                   test_known_label_count=len(st['test_known_labels'])))
            print(f'{name} p{pi} seed={seed} done', flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(os.path.join(res,f'metrics_{name}{tag}.csv'), index=False)
    with open(os.path.join(res,f'partition_manifest_{name}{tag}.json'),'w') as f: json.dump(manifest,f,indent=2)
    with open(os.path.join(res,f'stats_{name}{tag}.json'),'w') as f: json.dump({'splits':stats_all,'shift':shifts}, f, indent=2, default=str)
    tab = partition_table(df)
    bootstrap_ci(tab).to_csv(os.path.join(res,f'ci_{name}{tag}.csv'), index=False)
    paired_compare(tab,'msp','energy').to_csv(os.path.join(res,f'tests_{name}{tag}.csv'), index=False)
    tab.to_csv(os.path.join(res,f'partition_level_{name}{tag}.csv'), index=False)
    print(f'WROTE {name} v5 {tag}', flush=True)

if __name__=='__main__':
    main()
