#!/usr/bin/env python3
"""Hai ma trận nhầm lẫn (YOLO và mô hình từ đặc trưng bao) trên 20% thời lượng cuối video, đếm theo từng ảnh."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from make_report_confusion_pair import matrix, LABELS

t = pd.read_csv(ROOT / 'results/video-classification/test_last20_confidence.csv')
plt.rcParams.update({'font.family': 'DejaVu Sans'})
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6))
for ax, (col, title) in zip(axes, [('ycls', '(a) YOLO'), ('ml_cls', '(b) Random forest')]):
    counts = pd.crosstab(pd.Categorical(t.label, LABELS), pd.Categorical(t[col], LABELS), dropna=False).to_numpy()
    matrix(ax, counts, False)
    ax.set_title(title, fontsize=13)
fig.tight_layout(pad=.8)
out = ROOT / 'report/overleaf/figs/video_confusion_pair.png'
fig.savefig(out, dpi=220, bbox_inches='tight'); print(out)
