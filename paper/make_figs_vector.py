"""Regenerate the four CAS manuscript figures as vector PDF (fonttype 42) and 300-dpi PNG.

All plotted values read directly from Experiment/results/audit_v5/ (canonical audit).
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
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
# Colorblind-safe two-tier workflow (Okabe-Ito inspired), designed at final
# publication width so that no effective font size falls below 7.5 pt.
NAVY, MUTED, BORDER = '#1F2A37', '#5A6B7B', '#C7D0D9'
BLUE, TEAL, ORANGE, PURPLE = '#1F6FB2', '#00806A', '#C85A17', '#7A5195'
BLUE_T, TEAL_T, ORANGE_T, PURPLE_T = '#EAF2F8', '#E7F4F1', '#FBEEE6', '#F1ECF6'

fig, ax = plt.subplots(figsize=(7.2, 3.45))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
fig.patch.set_facecolor('white')

def draw_card(x, y, w, h, num, title, body, accent, tint, highlight=False):
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle='round,pad=0.004,rounding_size=0.018',
                         linewidth=1.8 if highlight else 0.9,
                         edgecolor=accent if highlight else BORDER,
                         facecolor=tint, zorder=2)
    ax.add_patch(box)
    ax.add_patch(FancyBboxPatch((x + 0.006, y + 0.014), 0.008, h - 0.028,
                                boxstyle='round,pad=0.001,rounding_size=0.004',
                                linewidth=0, facecolor=accent, zorder=3))
    cx, cy = x + 0.036, y + h - 0.052
    ax.add_patch(Circle((cx, cy), 0.022, facecolor=accent, edgecolor='none', zorder=4))
    ax.text(cx, cy, str(num), ha='center', va='center', fontsize=7.5,
            color='white', fontweight='bold', zorder=5)
    ax.text(x + 0.070, y + h - 0.052, title, ha='left', va='center',
            fontsize=8.6, color=NAVY, fontweight='bold', zorder=5)
    ax.text(x + 0.022, y + h - 0.106, body, ha='left', va='top',
            fontsize=7.7, color=NAVY, linespacing=1.38, zorder=5)

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                 mutation_scale=10, lw=1.35, color=MUTED,
                                 shrinkA=0, shrinkB=0, zorder=6))

top = [
    (1, 'Data and split', 'UNSW-NB15, CICIDS2017,\nX-IIoTID; 10 partitions\n$\\times$ 3 seeds; leakage control', BLUE, BLUE_T),
    (2, 'Known-only scores', 'MLP trained on known classes\nMSP, Energy, Mahalanobis\nrank-normalized M7 fusion', TEAL, TEAL_T),
    (3, 'Target-risk calibration', 'global M7 threshold $T_g$\nS3: 90% calibration slice\n10% held out; $\\alpha=0.10$', PURPLE, PURPLE_T),
]
w, gap, yt, ht = 0.300, 0.035, 0.56, 0.34
for i, (num, title, body, ac, tint) in enumerate(top):
    x = 0.02 + i * (w + gap)
    draw_card(x, yt, w, ht, num, title, body, ac, tint)
    if i < len(top) - 1:
        arrow(x + w + 0.005, yt + ht / 2, x + w + gap - 0.005, yt + ht / 2)

# Transition from global calibration (S1/S3) to class-conditional rule
arrow(0.840, yt - 0.006, 0.840, 0.452)

# Bottom tier flows right-to-left (numbered badges 4 -> 5 -> 6)
bottom = [
    (4, 'CCR-M7 (this work)', '$T_c=Q_{1-\\alpha}(R\\mid D_{cal}^c)$\nper-predicted-class threshold\nglobal fallback if $|D_{cal}^c|<20$', ORANGE, ORANGE_T, True),
    (5, 'Partition evaluation', 'worst-class known FPR, UDR\nbenign false-alarm rate, CI\npaired Wilcoxon + Holm $p$', BLUE, BLUE_T, False),
    (6, 'Audit and scope', 'X-IIoTID column-drop diagnosis\ninvalid runs quarantined\nauditable risk-allocation rule', TEAL, TEAL_T, False),
]
yb, hb = 0.10, 0.34
for i, (num, title, body, ac, tint, hi) in enumerate(bottom):
    x = 0.02 + (2 - i) * (w + gap)
    draw_card(x, yb, w, hb, num, title, body, ac, tint, hi)
    if i < len(bottom) - 1:
        xr = 0.02 + (1 - i) * (w + gap)
        arrow(x + 0.006, yb + hb / 2, xr - 0.005, yb + hb / 2)

# Compact colour key (no title inside figure; see caption)
for x, col, lab in [(0.02, BLUE, 'Data, split and evaluation'),
                    (0.24, TEAL, 'Scores and audit'),
                    (0.41, PURPLE, 'Global calibration'),
                    (0.60, ORANGE, 'Proposed CCR-M7')]:
    ax.add_patch(FancyBboxPatch((x, 0.030), 0.018, 0.026,
                                boxstyle='round,pad=0.001,rounding_size=0.003',
                                linewidth=0, facecolor=col, zorder=3))
    ax.text(x + 0.026, 0.043, lab, ha='left', va='center',
            fontsize=7.5, color=MUTED, zorder=3)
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
