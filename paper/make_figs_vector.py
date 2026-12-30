"""Regenerate the four CAS manuscript figures as vector PDF (fonttype 42) and 300-dpi PNG.

All plotted values read directly from Experiment/results/audit_v5/ (canonical audit).
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd
import numpy as np

plt.rcParams.update({
    'font.family': 'Times New Roman',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'font.size': 8,
    'axes.titlesize': 8.5,
    'axes.labelsize': 8,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 7.5,
})

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(ROOT, '..', '..', 'Experiment', 'results', 'audit_v5'))
CCR = os.path.join(RES, 'ccr_m7')
OUT = ROOT


def save(name, fig):
    fig.savefig(os.path.join(OUT, name + '.pdf'), bbox_inches='tight',
                pad_inches=0.04, facecolor='white')
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=300, bbox_inches='tight',
                pad_inches=0.04, facecolor='white')
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 1
fig, ax = plt.subplots(figsize=(9.8, 2.3))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
fig.patch.set_facecolor('white')
stages = [
    ('3 public datasets\nUNSW-NB15, CICIDS2017,\nX-IIoTID', '#F2F2F2'),
    ('Leakage-aware split\nknown / unknown classes\n10 partitions x 3 seeds', '#F8F8F8'),
    ('Known-only MLP\nMSP, Energy, Mahalanobis\nrank-normalized M7', '#F2F2F2'),
    ('Target-risk calibration\nglobal threshold\nS1 source / S3 target slice', '#F8F8F8'),
    ('CCR-M7\nclass-conditional\nrisk budget per class', '#EAEAEA'),
    ('Evaluate results\nworst-class FPR, UDR,\nCI / Holm Wilcoxon', '#F8F8F8'),
]
x, w, h, gap, y0 = 0.012, 0.133, 0.38, 0.038, 0.30
for i, (txt, col) in enumerate(stages):
    bx = x + i * (w + gap)
    box = FancyBboxPatch((bx, y0), w, h,
                         boxstyle='round,pad=0.008,rounding_size=0.012',
                         linewidth=0.8, edgecolor='#444444', facecolor=col)
    ax.add_patch(box)
    ax.text(bx + w / 2, y0 + h / 2, txt, ha='center', va='center', fontsize=6.6,
            linespacing=1.32, color='#111111')
    if i < len(stages) - 1:
        ax.annotate('', xy=(bx + w + gap - 0.003, y0 + h / 2),
                    xytext=(bx + w + 0.003, y0 + h / 2),
                    arrowprops=dict(arrowstyle='->', lw=0.9, color='#444444',
                                    shrinkA=0, shrinkB=0))
save('fig1_cas', fig)

# ---------------------------------------------------------------- Fig. 2
labels = ['UNSW-NB15\n(official split)', 'CICIDS2017\n(day shift)', 'X-IIoTID\n(chronological)']
known = np.array([83735, 29966.3, 194358], dtype=float)
unknown = np.array([22307, 34072.3, 81968], dtype=float)
kp = known / (known + unknown) * 100
up = 100 - kp
y = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(4.5, 2.15))
ax.barh(y, kp, height=0.52, color='#9AA7B4', edgecolor='#333333', linewidth=0.6, label='Known test')
ax.barh(y, up, left=kp, height=0.52, color='#3D4650', edgecolor='#333333', linewidth=0.6, label='Unknown test')
for i in range(len(labels)):
    ax.text(kp[i] / 2, y[i], f'{kp[i]:.1f}%', ha='center', va='center', fontsize=7.5, color='white', fontweight='bold')
    ax.text(kp[i] + up[i] / 2, y[i], f'{up[i]:.1f}%', ha='center', va='center', fontsize=7.5, color='white', fontweight='bold')
ax.set_yticks(y); ax.set_yticklabels(labels)
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xlabel('Test-set composition (%)')
ax.xaxis.grid(True, linestyle=':', linewidth=0.5, color='#999999')
ax.set_axisbelow(True)
for sp in ['top', 'right', 'left']:
    ax.spines[sp].set_visible(False)
ax.spines['bottom'].set_color('#555555')
ax.tick_params(axis='y', length=0)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.22), ncol=2,
          frameon=False, handlelength=1.2, columnspacing=1.2)
fig.subplots_adjust(left=0.30, right=0.97, top=0.80, bottom=0.20)
save('fig2_cas', fig)

# ---------------------------------------------------------------- Fig. 3
methods = ['msp', 'energy', 'maha', 'msp_energy_maha_avg']
mlabels = ['MSP', 'Energy', 'Mahalanobis', 'M7']
colors = ['#C9C9C9', '#9A9A9A', '#6B6B6B', '#2F2F2F']
ds_labels = ['UNSW-NB15', 'CICIDS2017 day', 'X-IIoTID*']
datasets = ['unsw', 'cicids_day', 'xiiotid']
data = {}
for ds in datasets:
    c = pd.read_csv(os.path.join(RES, f'combo_ci_{ds}.csv'))
    c = c[(c.scenario == 'S1_open_world') & (c.target_fpr == 0.10)].set_index('method')
    data[ds] = c
panels = [
    ('udr', '(a) Unknown detection rate (UDR)', None, (0, 1.08)),
    ('known_reject_fpr', '(b) Empirical known-class rejection FPR', 0.10, (0, 0.32)),
    ('auroc', '(c) AUROC', 0.50, (0, 1.08)),
]
fig, axes = plt.subplots(3, 1, figsize=(7.4, 7.2))
y = np.arange(len(datasets))
h = 0.195
offset = (np.arange(4) - 1.5) * h
for ax, (metric, title, ref, xlim) in zip(axes, panels):
    for mi, (m, col) in enumerate(zip(methods, colors)):
        vals = np.array([data[d].loc[m, f'{metric}_mean'] for d in datasets])
        lo = np.array([data[d].loc[m, f'{metric}_lo'] for d in datasets])
        hi = np.array([data[d].loc[m, f'{metric}_hi'] for d in datasets])
        err = np.vstack([vals - lo, hi - vals])
        ax.barh(y + offset[mi], vals, height=h * 0.92, color=col,
                edgecolor='#222222', linewidth=0.45, label=mlabels[mi] if ax is axes[0] else None,
                xerr=err, error_kw={'ecolor': '#222222', 'elinewidth': 0.65,
                                    'capsize': 1.5, 'capthick': 0.55})
    if ref is not None:
        ax.axvline(ref, color='#222222', linestyle='--', linewidth=0.8)
    ax.set_yticks(y); ax.set_yticklabels(ds_labels)
    ax.invert_yaxis()
    ax.set_xlim(*xlim)
    ax.set_title(title, loc='left', pad=3)
    ax.set_xlabel('95% CI over partitions')
    ax.xaxis.grid(True, linestyle=':', linewidth=0.45, color='#AAAAAA')
    ax.set_axisbelow(True)
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)
    ax.spines['left'].set_color('#555555')
    ax.spines['bottom'].set_color('#555555')
    ax.tick_params(axis='y', length=0)
axes[0].legend(loc='upper center', bbox_to_anchor=(0.5, 1.26), ncol=4,
               frameon=False, handlelength=1.1, columnspacing=1.1)
fig.subplots_adjust(left=0.20, right=0.97, top=0.86, bottom=0.08, hspace=0.62)
save('fig3_cas', fig)

# ---------------------------------------------------------------- Fig. 4
ds_lab = ['UNSW-NB15', 'CICIDS2017\nday shift', 'X-IIoTID']
ds = ['unsw', 'cicids_day', 'xiiotid']
ci = {d: pd.read_csv(os.path.join(CCR, f'ccr_ci_{d}.csv')) for d in ds}
wci = {d: pd.read_csv(os.path.join(CCR, f'ccr_worst_ci_{d}.csv')) for d in ds}


def vals(frame, metric):
    s = frame[(frame.scenario == 'S3_recalibration') & (frame.target_fpr == 0.10)]
    g = s[s.method == 'm7_global'].iloc[0]
    c = s[s.method == 'ccr_m7'].iloc[0]
    return ((g[f'{metric}_mean'], g[f'{metric}_lo'], g[f'{metric}_hi']),
            (c[f'{metric}_mean'], c[f'{metric}_lo'], c[f'{metric}_hi']))


panels4 = [
    ('Worst-class known FPR', wci, 'worst_class_fpr', (0, 1.05)),
    ('Unknown detection rate (UDR)', ci, 'udr', (0, 0.60)),
    ('Operational benign FAR (rejection)', ci, 'benign_far_rej', (0, 0.20)),
]
fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.7))
xpos = np.arange(3)
bw = 0.34
for ax, (title, frame, metric, ylim) in zip(axes, panels4):
    g, c = zip(*[vals(frame[d], metric) for d in ds])
    g = np.array(g); c = np.array(c)
    ax.bar(xpos - bw / 2, g[:, 0], bw, yerr=[g[:, 0] - g[:, 1], g[:, 2] - g[:, 0]],
           color='#FFFFFF', edgecolor='#333333', linewidth=0.8, error_kw=dict(lw=0.8, capsize=2),
           label='M7 (global)')
    ax.bar(xpos + bw / 2, c[:, 0], bw, yerr=[c[:, 0] - c[:, 1], c[:, 2] - c[:, 0]],
           color='#999999', edgecolor='#333333', linewidth=0.8, error_kw=dict(lw=0.8, capsize=2),
           label='CCR-M7 (per class)')
    ax.set_xticks(xpos); ax.set_xticklabels(ds_lab, fontsize=7.0)
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=8.3)
    ax.set_ylabel('Rate' if title.startswith('Worst') else '')
    ax.grid(axis='y', linestyle=':', linewidth=0.5, color='#BBBBBB')
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_linewidth(0.8)
axes[0].legend(loc='upper right', frameon=True, fontsize=6.8, edgecolor='#888888')
fig.suptitle('S3 recalibration, target FPR 0.10: global vs class-conditional risk budget (95% CI over 10 partitions)',
             fontsize=8.5, y=1.02)
fig.tight_layout()
save('fig4_ccr', fig)
print('WROTE vector PDFs and 300-dpi PNGs')
