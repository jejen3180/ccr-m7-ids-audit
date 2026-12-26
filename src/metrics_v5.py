"""
metrics_v5.py -- drop-in replacement for evaluate() in run_audit_v4.py.

Fixes
-----
1. fpr_at_tpr95 : v4 used quantile(s_u, 0.95) while rejection is "s > thr", which
   gives TPR ~ 5 %, i.e. it actually measured FPR@TPR5. Correct threshold is
   quantile(s_u, 0.05) so that 95 % of unknowns are rejected.
2. oscr         : v4 returned P(correct AND accepted) at ONE operating point
   (equal to coverage for the autoencoder, hence ~1-alpha). The real OSCR
   (Dhamija et al., 2018) is the area under CCR-vs-FPR_unknown. Undefined (NaN)
   for methods without a class head.
   The old quantity is kept under the honest name `accept_correct_rate`.
3. Alert metrics are reported on two comparable bases:
     *_rej        : alert = rejected only                 (all methods, incl. AE)
     *_clf_or_rej : alert = rejected OR pred != benign    (class-head methods only)
   plus a classifier-only baseline with NO rejection (`clf_only_*`), so the added
   value of rejection can actually be read off.

Convention: larger score = more unknown-like; accept if s <= thr, reject if s > thr.
"""
import numpy as np
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score


def fpr_at_unknown_tpr(s_k, s_u, tpr=0.95):
    """Fraction of known rejected at the threshold that rejects `tpr` of unknowns."""
    s_k, s_u = np.asarray(s_k, float), np.asarray(s_u, float)
    if len(s_u) == 0 or len(s_k) == 0:
        return np.nan
    thr = float(np.quantile(s_u, 1.0 - tpr, method="lower"))
    return float(np.mean(s_k > thr))


def oscr_auc(s_k, s_u, correct_k):
    """Area under CCR(t) vs FPR_unknown(t). Ties handled via unique thresholds."""
    s_k, s_u = np.asarray(s_k, float), np.asarray(s_u, float)
    correct_k = np.asarray(correct_k, bool)
    nk, nu = len(s_k), len(s_u)
    if nk == 0 or nu == 0:
        return np.nan
    ck, cu = -s_k, -s_u                       # confidence = -score
    thr = np.unique(np.concatenate([ck, cu]))[::-1]   # high -> low confidence
    order = np.argsort(ck)
    ck_s = ck[order]
    cor_s = correct_k[order].astype(float)
    suffix = np.concatenate([np.cumsum(cor_s[::-1])[::-1], [0.0]])
    ccr = suffix[np.searchsorted(ck_s, thr, side="left")] / nk
    cu_s = np.sort(cu)
    fpr = (nu - np.searchsorted(cu_s, thr, side="left")) / nu
    fpr = np.concatenate([[0.0], fpr])
    ccr = np.concatenate([[0.0], ccr])
    _trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy>=2 / <2
    return float(_trapz(ccr, fpr))


def evaluate_v5(s_c, s_k, s_u, y_k, y_u, pk, pu, classes, benign, thr,
                has_class_pred=True):
    s_k, s_u = np.asarray(s_k, float), np.asarray(s_u, float)
    y_k = np.asarray(y_k)
    ak, au = s_k <= thr, s_u <= thr
    rej_k, rej_u = ~ak, ~au

    # ---- known-class quality on accepted samples (labels present only) ----
    macro, bal = np.nan, np.nan
    if has_class_pred:
        pk_a = np.asarray(pk)
        labs = np.unique(y_k[ak]) if ak.any() else []
        if len(labs) >= 2:
            macro = f1_score(y_k[ak], pk_a[ak], labels=labs, average="macro",
                             zero_division=0)
            bal = balanced_accuracy_score(y_k[ak], pk_a[ak])
        elif ak.any():
            bal = float((y_k[ak] == pk_a[ak]).mean())

    # ---- threshold-free separability ----
    yau = np.r_[np.zeros(len(s_k)), np.ones(len(s_u))]
    auroc = roc_auc_score(yau, np.r_[s_k, s_u]) if len(s_k) and len(s_u) else np.nan
    fpr95 = fpr_at_unknown_tpr(s_k, s_u, 0.95)
    if has_class_pred:
        correct = (np.asarray(pk) == y_k)
        oscr = oscr_auc(s_k, s_u, correct)
        accept_correct = float(np.mean(correct & ak))
    else:
        oscr, accept_correct = np.nan, np.nan

    # ---- operational metrics ----
    bmask = (y_k == benign) if benign is not None else np.zeros(len(y_k), bool)
    amask_k = ~bmask
    n_att = amask_k.sum() + len(s_u)

    def _rates(alert_k, alert_u):
        bfar = float(alert_k[bmask].mean()) if bmask.any() else np.nan
        adr = (float(np.r_[alert_k[amask_k], alert_u].mean())
               if n_att > 0 else np.nan)
        return bfar, adr

    bfar_rej, adr_rej = _rates(rej_k, rej_u)
    out = dict(
        known_reject_fpr=float(rej_k.mean()), udr=float(rej_u.mean()),
        auroc=float(auroc), fpr_at_tpr95=fpr95,
        oscr=oscr, accept_correct_rate=accept_correct,
        macro_f1=float(macro), bal_acc=float(bal),
        benign_far_rej=bfar_rej, attack_det_rej=adr_rej,
        coverage_known=float(ak.mean()), n_known=len(s_k), n_unknown=len(s_u),
    )
    if has_class_pred and benign is not None:
        pk_a, pu_a = np.asarray(pk), np.asarray(pu)
        b2, a2 = _rates(rej_k | (pk_a != benign), rej_u | (pu_a != benign))
        b0, a0 = _rates(pk_a != benign, pu_a != benign)       # no rejection
        out.update(benign_far_clf_or_rej=b2, attack_det_clf_or_rej=a2,
                   clf_only_benign_far=b0, clf_only_attack_det=a0,
                   # value added by rejection on top of the classifier alone
                   delta_attack_det=a2 - a0, delta_benign_far=b2 - b0)
    else:
        for k in ("benign_far_clf_or_rej", "attack_det_clf_or_rej",
                  "clf_only_benign_far", "clf_only_attack_det",
                  "delta_attack_det", "delta_benign_far"):
            out[k] = np.nan
    return out
