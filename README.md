# CCR-M7: Class-Conditional Risk-Calibrated Rejection for Open-World IDS

This repository contains the manuscript source, figures, evaluation code, and audit artifacts for:

> **Class-conditional risk-calibrated rejection for open-world intrusion detection under distribution shift**  
> Januar Al Amien, Hadhrami Ab Ghani, Nurul Izrin Md Saleh, Soni (2026). Manuscript prepared for *Computer Networks* (Elsevier).

## What this is

- **CCR-M7** is a class-conditional risk-calibrated rejection rule over a rank-normalized ensemble (MSP + Energy + Mahalanobis).
- It keeps the fused score fixed and allocates the target false-positive budget **per predicted known class** (with a global fallback for sparse classes).
- The claim is narrow and auditable: improved risk allocation (worst-class known FPR), not a universal detector or a guarantee under distribution shift.

## Key audited result (S3 recalibration, target FPR = 0.10, 10 partitions x 3 seeds)

| Dataset | M7-global worst-class FPR | CCR-M7 worst-class FPR | M7 UDR | CCR-M7 UDR |
|---|---:|---:|---:|---:|
| UNSW-NB15 | 0.563 | 0.118 | 0.255 | 0.252 |
| CICIDS2017 day-shift | 1.000 | 0.285 | 0.474 | 0.402 |
| X-IIoTID (leakage-audited) | 0.928 | 0.606 | 0.356 | 0.417 |

Threshold-free metrics (AUROC/FPR@TPR95) are unchanged because CCR-M7 uses the same score and only changes classwise thresholds. UDR/benign-FAR effects are dataset-dependent.

## Repository layout

- `paper/` - Elsevier CAS (cas-dc) LaTeX source (`main_CN.tex`, numbered refs), compiled PDF, figures, BibTeX.
- `src/` - experiment and evaluation scripts (`eval_ccr_m7.py` computes CCR-M7 from v5 raw score matrices).
- `results/audit_v5/` - partition-level metrics, confidence intervals, paired tests, manifests, and logs (no raw `.npz` matrices).
- `results/audit_v5/ccr_m7/` - CCR-M7 metrics/CI/tests/per-class/worst-class outputs.
- `results/audit_v5/CLAUDE_HANDOFF_v5/` - checksum-backed handoff package.
- `results/diagnosis_xiiotid_v5/` - X-IIoTID leakage diagnosis (invalid tuple-drop run quarantined).
- `AUDIT_NUMBER_SOURCES.md` - number-to-source audit.

## Reproduce CCR-M7 evaluation

The CCR-M7 evaluation reuses the leakage-controlled v5 raw score matrices produced by `src/run_audit_v5.py` (not included because of size). With those matrices present in `results/audit_v5/`:

```bash
python src/eval_ccr_m7.py
```

Outputs are written to `results/audit_v5/ccr_m7/`.

## Data

Experiments use public datasets (cite the original sources):
- UNSW-NB15 (Moustafa & Slay)
- CICIDS2017 (Sharafaldin et al.)
- X-IIoTID (Al-Hawawreh et al.)

Raw datasets are not redistributed here. A previously near-perfect X-IIoTID run was quarantined after a leakage audit (tuple-drop bug); corrected results are reported as leakage-audited but dataset-specific.

## License

- Code: MIT (see `LICENSE`).
- Manuscript text/figures: CC BY 4.0 unless otherwise noted.

## Citation

See `CITATION.cff`.
