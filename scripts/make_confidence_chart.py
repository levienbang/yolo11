#!/usr/bin/env python3
"""Biểu đồ so sánh YOLO và mô hình từ đặc trưng bao trên 20% ảnh cuối (từ test_last20_confidence.csv)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

ROOT = Path(__file__).resolve().parents[1]
te = pd.read_csv(ROOT / 'results/video-classification/test_last20_confidence.csv')
BLUE, ORANGE, INK, MUTED, GRID = '#257de0', '#f47230', '#1f1f1f', '#6b6b6b', '#e6e6e6'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED})

yok, mok = te.ycls == te.label, te.ml_cls == te.label
veh = te.groupby('tid').agg(label=('label', 'first'), y=('ycls', lambda s: s.mode()[0]), m=('ml_cls', lambda s: s.mode()[0]))
acc = {'Theo lượt phát hiện': (yok.mean() * 100, mok.mean() * 100),
       'Theo xe': ((veh.y == veh.label).mean() * 100, (veh.m == veh.label).mean() * 100)}

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={'width_ratios': [1, 1.25]})
x = np.arange(len(acc)); w = 0.34
for k, (name, col) in enumerate([('YOLO', BLUE), ('Đặc trưng bao', ORANGE)]):
    vals = [v[k] for v in acc.values()]
    bars = a.bar(x + (k - 0.5) * (w + 0.02), vals, w, color=col, label=name, zorder=2)
    for bar, v in zip(bars, vals):
        a.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f'{v:.1f}%'.replace('.', ','), ha='center', fontsize=9, color=INK)
a.set_xticks(x, acc.keys()); a.set_ylim(0, 105); a.set_yticks(range(0, 101, 20)); a.set_ylabel('Độ chính xác (%)')
a.yaxis.grid(True, color=GRID, zorder=0); a.spines[['top', 'right']].set_visible(False)
a.legend(frameon=False, loc='upper center', ncol=2, bbox_to_anchor=(0.5, -0.1)); a.set_title('(a) Độ chính xác trên 20% ảnh cuối', fontsize=11)

data = [te.conf[yok], te.conf[~yok], te.ml_conf[mok], te.ml_conf[~mok]]
pos = [0.8, 1.6, 3.0, 3.8]
bp = b.boxplot(data, positions=pos, widths=0.55, patch_artist=True, showfliers=False,
               medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
for patch, col, alpha in zip(bp['boxes'], [BLUE, BLUE, ORANGE, ORANGE], [1, 0.35, 1, 0.35]):
    patch.set(facecolor=col, alpha=alpha, edgecolor=MUTED)
b.set_xticks(pos, ['đúng', 'sai', 'đúng', 'sai'])
for cx, name, auc in [(1.2, 'YOLO', '0,54'), (3.4, 'Đặc trưng bao', '0,81')]:
    b.text(cx, -0.13, f'{name}  (AUROC {auc})', ha='center', transform=b.get_xaxis_transform(), fontsize=10, color=INK)
b.set_ylim(0, 1.02); b.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:.1f}'.replace('.', ','))); b.set_ylabel('Độ tin cậy'); b.yaxis.grid(True, color=GRID, zorder=0)
b.spines[['top', 'right']].set_visible(False)
b.set_title('(b) Độ tin cậy khi dự đoán đúng và sai', fontsize=11)
plt.tight_layout()
out = ROOT / 'report/overleaf/figs/confidence_compare.png'
plt.savefig(out, dpi=180); print(out)
