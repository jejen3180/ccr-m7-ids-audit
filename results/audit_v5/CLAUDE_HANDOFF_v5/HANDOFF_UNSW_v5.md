# Handoff: UNSW-NB15 audit v5 (partition-level)

Files for review:
- `ci_unsw.csv` (bootstrap 95% CI over partitions; n_partitions=10)
- `tests_unsw.csv` (paired MSP vs Energy differences over partitions, Wilcoxon when n>=6)
- `partition_manifest_unsw.json` (10 random unknown-class partitions, seed=2026, max Jaccard 0.6667, openness 0.0925--0.1835)
- `metrics_unsw.csv`, `partition_level_unsw.csv`, `stats_unsw.json`, `raw_unsw_p*_s*_<method>.npz`
- `run_unsw.log`

Command: `python src/run_audit_v5.py --dataset unsw --n_partitions 10 --n_seeds 3`
Design: 10 partitions x 3 seeds x 5 methods (msp, energy, maha, knn, ae) x 2 target FPRs (0.05, 0.10) x 2 scenarios (S1_open_world, S3_recalibration) = 600 metric rows. Seeds are averaged within partition before bootstrap; partition is the unit of replication.

Integrity checks (all pass):
- AUROC in [0,1] for all 600 rows (min 0.3328, max 0.8530; 0 bound violations; v4 had 279/300).
- `oscr` NaN for AE (no class head); `clf_only_*` and `delta_*` NaN for AE.
- `clf_only_benign_far` and `clf_only_attack_det` identical for MSP and Energy within each partition/seed/scenario/alpha.
- `fpr_at_tpr95` in [0,1].

Selected means over 10 partitions (S1_open_world, target FPR=0.10):
| Method | AUROC mean [95% CI] | UDR mean [95% CI] | known-reject FPR | benign FAR (rej) | attack det (rej) | OSCR | FPR@TPR95 |
|---|---|---|---|---|---|---|---|
| energy | 0.7572 [0.7213, 0.7944] | 0.2771 [0.2113, 0.3480] | 0.1023 | 0.0278 | 0.2254 | 0.6731 | 0.5144 |
| msp | 0.7191 [0.6878, 0.7495] | 0.1899 [0.1367, 0.2557] | 0.0956 | 0.0326 | 0.1820 | 0.6552 | 0.5168 |
| knn | 0.5660 [0.4928, 0.6370] | 0.2696 [0.1768, 0.3668] | 0.1302 | 0.1042 | 0.2197 | 0.4314 | 0.8973 |
| ae | 0.5415 [0.4632, 0.6227] | 0.2592 [0.1740, 0.3486] | 0.1191 | 0.1064 | 0.1952 | NaN | 0.9402 |
| maha | 0.4796 [0.4148, 0.5492] | 0.1982 [0.1459, 0.2612] | 0.1263 | 0.1407 | 0.1478 | 0.3552 | 0.9526 |

Paired MSP - Energy (S1_open_world, target FPR=0.10):
- AUROC diff -0.0381 [-0.0599, -0.0166], p_wilcoxon=0.0273 (energy higher in 7/10 partitions)
- UDR diff -0.0872 [-0.1259, -0.0542], p=0.0020 (energy higher in 10/10)
- attack_det_rej diff -0.0434 [-0.0653, -0.0232], p=0.0020
- fpr_at_tpr95 diff +0.0024 [-0.0517, +0.0545], p=0.8457 (no matched-sensitivity advantage)
- benign_far_rej diff +0.0049 [+0.0005, +0.0091], p=0.0840

Interpretation boundary: on UNSW-NB15 alone, energy ranks above MSP in this protocol; this is one dataset/one classifier family and does not establish a globally best method. `attack_det_clf_or_rej` and `delta_attack_det` are also in `ci_unsw.csv` for the alert-based comparison that includes classifier heads.

X-IIoTID leakage diagnosis (parallel run, 1 partition x 1 seed, v5 metrics):
- A chronological + full leakage control (77 features): MSP AUROC 0.8637, energy 0.8461, MSP UDR 0.8152.
- B chronological + no drop (v4, 179 features): MSP 0.9989, energy 0.9995, UDR 0.9995.
- C drop only auxiliary label columns (`class2`,`class3`,`__dt`): 0.9141 / 0.8844.
- D drop only Date/Timestamp/IP (keeps `class2`,`class3`): 0.9983 / 0.9983.
- E stratified random + full leakage control: 0.7329 / 0.7206, MSP UDR 0.6739.
- F chronological + full leakage control + exact-duplicate removal: 0.8555 / 0.8378, MSP UDR 0.8015.
=> v4's ~0.998 X-IIoTID AUROC is a label-column leakage artifact (`class2`/`class3`), not a valid open-world result. With full leakage control the chronological split is separable (AUROC ~0.86), so Phase-1's 0.187/0.206 was a label-support/partition artifact rather than a general inverted-ranking property. `run_audit_v5.py` now drops all nine leakage-prone columns before X-IIoTID splits.
