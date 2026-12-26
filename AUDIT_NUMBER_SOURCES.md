# Audit Sumber Angka Naskah (Final v5, bersih)

Dokumen ini mengunci asal setiap angka pada naskah final (Tabel I–VIII, Gambar 1–3, Abstrak, Results, dan Conclusion).
Satu-satunya sumber sah adalah berkas kanonik di `Experiment/results/audit_v5/` hasil audit v5 bersih.

## Arsitektur audit

- Unit replikasi = **partisi** (`n = 10` partisi unknown-class per dataset); 3 seed dirata-ratakan di dalam partisi sebelum bootstrap.
- Bootstrap 95% CI: 10.000 resample atas partisi (`seed=0`).
- Uji berpasangan: Wilcoxon two-sided + Holm–Bonferroni dalam keluarga 4 metrik yang sudah ditentukan di muka (`known_reject_fpr`, `udr`, `auroc`, `fpr_at_tpr95`); efek ukur `delta_p` = paired win-rate.
- `fpr_at_tpr95` memakai `quantile(s_u, 0.05)`; AUROC OSCR bernilai NaN untuk AE karena tidak punya head kelas.
- `clf_only_*` = deteksi serangan classifier-only pada partisi yang sama; `delta_attack_det` = selisih deteksi dengan rejection.

## Sumber per bagian naskah

| Bagian | Berkas kanonik | Keterangan |
|---|---|---|
| Tabel I (pool partisi) | `partition_manifest_{unsw,cicids_day,xiiotid}.json` | 10 partisi/dataset, `part_seed=2026`, Jaccard maks 0.7 |
| Tabel II (jumlah sampel) | `stats_{unsw,cicids_day,xiiotid}.json` | rata-rata 30 split per dataset; X-IIoTID memakai drop-sebelum-split |
| Tabel III (definisi metrik) | `metrics_v5.py` | FPR known-rejection vs benign FAR dibedakan eksplisit |
| Tabel IV (hasil utama S1, alpha=0.10) | `combo_ci_{unsw,cicids_day,xiiotid}.csv`, `metrics_{...}.csv` | dibangkitkan otomatis oleh `build_doc.py` |
| Tabel V (rekalibrasi S3) | `combo_metrics_{unsw,cicids_day,xiiotid}.csv` | 10% slice target-known berlabel |
| Tabel VI (ablasi M7) | `combo_ci_{unsw,cicids_day}.csv`, `stats_holm_cicids_ablation.csv` | MSP+Energy vs M7 (S1, alpha=0.10) |
| Tabel VII (diagnosis leakage X-IIoTID) | `Experiment/results/diagnosis_xiiotid_v5/` | diagnosis 1 partisi, bukan klaim utama |
| Tabel VIII (perbandingan prior) | full-text: CORAL-IDS, FIRCE, FADES, Soltani; abstrak: sisanya | lihat `prior_fulltext/` dan `prior_abstracts.json` |
| Gambar 2 (komposisi test) | `stats_{unsw,cicids_day,xiiotid}.json` | known/unknown test mean |
| Gambar 3 (UDR/FPR/AUROC) | `combo_ci_{unsw,cicids_day,xiiotid}.csv` | S1, alpha=0.10, CI atas partisi |
| Uji Holm di teks | `stats_holm_v5.csv`, `stats_holm_cicids_ablation.csv` | M7 vs Energy, 4 metrik |

## Angka kunci yang dipakai di naskah (S1, alpha=0.10)

| Dataset | Metode | AUROC | UDR | FPR known-rej | FPR@TPR95 |
|---|---|---|---|---|---|
| UNSW-NB15 | MSP | 0.719 [0.688, 0.750] | 0.190 [0.137, 0.256] | 0.096 [0.088, 0.104] | 0.517 [0.474, 0.569] |
| UNSW-NB15 | Energy | 0.757 [0.721, 0.794] | 0.277 [0.211, 0.348] | 0.102 [0.093, 0.111] | 0.514 [0.461, 0.575] |
| UNSW-NB15 | M7 | 0.756 [0.734, 0.776] | 0.264 [0.235, 0.299] | 0.105 [0.099, 0.110] | 0.555 [0.527, 0.582] |
| CICIDS2017 day | MSP | 0.722 [0.673, 0.776] | 0.470 [0.392, 0.588] | 0.110 [0.110, 0.110] | 0.744 [0.601, 0.822] |
| CICIDS2017 day | Energy | 0.714 [0.651, 0.779] | 0.461 [0.385, 0.580] | 0.099 [0.099, 0.099] | 0.794 [0.644, 0.882] |
| CICIDS2017 day | M7 | 0.792 [0.754, 0.836] | 0.477 [0.397, 0.595] | 0.110 [0.110, 0.110] | 0.599 [0.462, 0.733] |
| X-IIoTID | MSP | 0.565 [0.446, 0.681] | 0.236 [0.134, 0.340] | 0.116 [0.107, 0.124] | 0.756 [0.608, 0.885] |
| X-IIoTID | Energy | 0.569 [0.449, 0.690] | 0.298 [0.172, 0.418] | 0.128 [0.122, 0.135] | 0.736 [0.631, 0.838] |
| X-IIoTID | M7 | 0.698 [0.606, 0.791] | 0.383 [0.246, 0.528] | 0.122 [0.116, 0.129] | 0.632 [0.526, 0.736] |

Classifier-only attack detection (MSP partitions, S1 alpha=0.10): UNSW 0.805; CICIDS-day 0.312; X-IIoTID 0.695.

## Uji Holm (M7 vs Energy, S1 alpha=0.10)

| Dataset | Metrik | Selisih | p mentah | p Holm | delta_p |
|---|---|---|---|---|---|
| unsw | known_reject_fpr | +0.0024 | 0.4922 | 1.0000 | +0.2 |
| unsw | udr | -0.0129 | 1.0000 | 1.0000 | +0.0 |
| unsw | auroc | -0.0011 | 1.0000 | 1.0000 | +0.0 |
| unsw | fpr_at_tpr95 | +0.0408 | 0.1934 | 1.0000 | +0.6 |
| cicids_day | known_reject_fpr | +0.0107 | 0.0020 | 0.0391 | +1.0 |
| cicids_day | udr | +0.0151 | 0.0020 | 0.0391 | +1.0 |
| cicids_day | auroc | +0.0774 | 0.0137 | 0.1230 | +0.6 |
| cicids_day | fpr_at_tpr95 | -0.1945 | 0.0195 | 0.1562 | -0.6 |
| xiiotid | known_reject_fpr | -0.0060 | 0.0039 | 0.0703 | -0.8 |
| xiiotid | udr | +0.0843 | 0.0039 | 0.0703 | +0.8 |
| xiiotid | auroc | +0.1282 | 0.0020 | 0.0391 | +1.0 |
| xiiotid | fpr_at_tpr95 | -0.1047 | 0.0273 | 0.3828 | -0.8 |

## Berkas yang DITARIK (tidak boleh dipakai)

- `Experiment/results/audit_v4/` — audit lama dinyatakan tidak valid (`INVALID_V4_DO_NOT_USE_FOR_PAPER.txt`).
- `Experiment/results/audit_v5/_invalid_xiiotid_before_leakfix/` — 161 berkas X-IIoTID lama (AUROC ~1.000) karena `Date, Timestamp, Scr_IP, Des_IP, Scr_port, Des_port, __dt, class2, class3` dibuang **setelah** dedup/split; lihat `INVALID_DO_NOT_USE.txt`.
- `Experiment/results/audit_v5/_invalid_xiiotid_v5b_drop_tuple_bug/` — 190 berkas X-IIoTID v5b tidak valid karena `drop(columns=tuple)` gagal membuang kolom leakage; lihat `INVALID_DO_NOT_USE.txt`. Hasil bersih final berasal dari `run_audit_v5.py` dengan `drop(columns=list(...))` + guard.
- `Manuscript/_DISCARDED_composite/` — tabel composite Tahap 1 yang mencampur partition tidak koheren.
- `Experiment/results/{summary_*,data_stats_*}` Tahap 1 hanya untuk referensi historis, bukan sumber angka naskah final.

## Catatan batas klaim

- Tidak ada klaim SOTA, 'pertama', atau pemenang universal; hasil bersifat kondisional pada protokol, partisi, dan dataset ini.
- X-IIoTID dilaporkan sebagai kasus benchmark dengan leakage audit, bukan bukti robustness deployment.
- RADIUS dan Rahaman et al. hanya terverifikasi pada level abstrak (Nature HTML challenge), sehingga kode Tabel VIII ditandai abstract-level.
