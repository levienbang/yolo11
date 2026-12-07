#!/usr/bin/env python3
"""Biểu đồ loss huấn luyện và kiểm tra theo độ sâu cây (đọc rf_depth_curve.csv)."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / 'results/video-classification/rf_depth_curve.csv')
d = d[d.depth.notna() & (d.depth.astype(str) != 'None')].astype({'depth': int})
BLUE, ORANGE, INK, MUTED, GRID = '#257de0', '#f47230', '#1f1f1f', '#6b6b6b', '#e6e6e6'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED})
fig, a = plt.subplots(figsize=(7, 3.8))
a.plot(d.depth, d.train_loss, color=BLUE, lw=2, marker='o', ms=3.5, label='Huấn luyện (80% đầu)')
a.plot(d.depth, d.test_loss, color=ORANGE, lw=2, marker='o', ms=3.5, label='Kiểm tra (20% cuối)')
a.axvline(8, color=MUTED, lw=1, ls='--'); a.text(8.3, 0.6, 'độ sâu chọn: 8', fontsize=9, color=INK)
a.set_xlabel('Độ sâu tối đa của cây'); a.set_ylabel('Log loss')
a.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f'{v:.1f}'.replace('.', ',')))
a.set_xticks(range(0, 25, 4)); a.yaxis.grid(True, color=GRID); a.spines[['top', 'right']].set_visible(False)
a.legend(frameon=False, loc='upper right')
plt.tight_layout()
out = ROOT / 'results/video-classification/rf_depth_curve.png'
plt.savefig(out, dpi=180); print(out)
