#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Copyright (C) 2026 nhóm sinh viên trên. Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và README.
"""Figures for the O_beta-hull experiments, from results/beta/summary.json and the labeled data.

python scripts/make_beta_figures.py --output-dir outputs/beta-figures
"""
import argparse
import json
import sys
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
from beta_experiments import vehicles, regions, SWEEP
from vehicle_pipeline.hull_common import compute_hull, obeta_polygon

NAVY, YELLOW, GRAY, LIGHT, RED = '#0E1726', '#FFB000', '#8A93A3', '#D6DBE4', '#C8102E'
CLS_COLORS = {'car': NAVY, 'truck': '#0F6E56', 'bus': '#712B13', 'motorcycle': YELLOW}
plt.rcParams.update({'font.family': 'Arial', 'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': GRAY, 'axes.labelcolor': '#333333',
                     'xtick.color': '#333333', 'ytick.color': '#333333'})


def uniqueness(summary, out):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for c, col in CLS_COLORS.items():
        ax.plot(SWEEP, [100 * summary['uniqueness'][str(b)][c] for b in SWEEP], 'o-', color=col, lw=1.6,
                ms=4, label=f"{c} ({summary['counts'][c]})")
    ax.plot(SWEEP, [100 * summary['uniqueness'][str(b)]['all'] for b in SWEEP], '--', color=GRAY, lw=1.4,
            label='tất cả (540)')
    for b in (45, 90):
        ax.axvline(b, color=LIGHT, lw=1, zorder=0)
    ax.set_xticks(SWEEP)
    ax.set_xlabel('β (độ)'); ax.set_ylabel('% xe có bao duy nhất')
    ax.set_ylim(0, 102); ax.legend(frameon=False, fontsize=9, ncol=3, loc='lower center')
    fig.tight_layout(); fig.savefig(out / 'beta_uniqueness.png', dpi=200); plt.close(fig)


def hull_panels(vs, out):
    """Car, motorcycle, and a vehicle whose pi/4 hull is not unique."""
    pick = []
    car = next(v for v in vs if v['cls'] == 'car' and len(v['contour']) > 400)
    moto = next(v for v in vs if v['cls'] == 'motorcycle' and len(v['contour']) > 250
                and obeta_polygon(v['contour'], 45)[1]['unique'])
    bad = next(v for v in vs if not obeta_polygon(v['contour'], 45)[1]['unique'] and len(v['contour']) > 200)
    titles = ['ô tô', 'xe máy', 'xe máy: bao π/4 không duy nhất']
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, v, t in zip(axes, (car, moto, bad), titles):
        c = v['contour']
        lo, hi = c.min(axis=0), c.max(axis=0)
        box = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]], lo])
        ax.plot(box[:, 0], box[:, 1], color=GRAY, lw=1.1, ls='--', label='hộp chữ nhật')
        h90 = compute_hull(c, 'oquickhull'); h45 = compute_hull(c, 'obeta', 45)
        ax.plot(h90[:, 0], h90[:, 1], color=NAVY, lw=1.4, label='bao trực giao')
        ax.plot(h45[:, 0], h45[:, 1], color=YELLOW, lw=1.6, label='beta hull (β = π/4)')
        ax.set_title(t, fontsize=11); ax.invert_yaxis(); ax.set_aspect('equal'); ax.axis('off')
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=10, ncol=3, loc='lower center')
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(out / 'beta_hulls.png', dpi=200); plt.close(fig)


def overlap_scene(dataset, vs, out):
    """Image where boxes overlap most: boxes vs hulls, overlap pixels in red."""
    by_image = {}
    for v in vs:
        by_image.setdefault(v['image'], []).append(v)
    best, best_px = None, -1
    for img, group in by_image.items():
        if len(group) < 4:
            continue
        regs = [regions(v) for v in group]
        px = int((np.sum([r['box'] for r in regs], 0) >= 2).sum())
        if px > best_px:
            best, best_px, best_regs = img, px, regs
    path = next(dataset.rglob(best))
    image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    rows = np.flatnonzero(image.max(axis=(1, 2)) > 20)     # drop letterbox bars
    r0, r1 = rows.min(), rows.max() + 1
    best_regs = [{k: m[r0:r1] for k, m in r.items()} for r in best_regs]
    image = image[r0:r1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, method, title in zip(axes, ('box', 'hull90'), ('hình chữ nhật bao', 'bao trực giao π/2')):
        stack = np.sum([r[method] for r in best_regs], 0)
        shown = image.copy()
        shown[stack >= 1] = (0.55 * shown[stack >= 1] + 0.45 * np.array([255, 176, 0])).astype(np.uint8)
        shown[stack >= 2] = (0.3 * shown[stack >= 2] + 0.7 * np.array([200, 16, 46])).astype(np.uint8)
        ax.imshow(shown); ax.axis('off')
        ax.set_title(f'{title}: {int((stack >= 2).sum()):,} điểm ảnh chồng lấn'.replace(',', '.'), fontsize=11)
    fig.tight_layout(); fig.savefig(out / 'overlap_scene.png', dpi=170); plt.close(fig)
    return best


def classification(summary, out):
    names = {'box': 'chỉ hình chữ nhật', 'box+mask_fill (ref)': 'hình chữ nhật\n+ tỉ lệ vùng nhãn chuẩn',
             'box+hull90': 'hình chữ nhật\n+ bao π/2', 'box+hull90+hull45': 'hình chữ nhật\n+ bao π/2 + π/4'}
    keys = list(names)
    res = summary['classification']
    m = [100 * res[k]['macro_f1_mean'] for k in keys]; s = [100 * res[k]['macro_f1_std'] for k in keys]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bars = ax.bar(range(len(keys)), m, yerr=s, capsize=4, color=[GRAY, GRAY, NAVY, YELLOW], width=0.6)
    for b, v in zip(bars, m):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f'{v:.1f}'.replace('.', ','), ha='center', fontsize=10)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([names[k] for k in keys], fontsize=9)
    ax.set_ylabel('macro-F1 (%)'); ax.set_ylim(0, 75)
    fig.tight_layout(); fig.savefig(out / 'beta_classification.png', dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', type=Path, default=ROOT / 'datasets/vietnam-seg-review-100')
    ap.add_argument('--summary', type=Path, default=ROOT / 'results/beta/summary.json')
    ap.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/beta-figures')
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads(args.summary.read_text(encoding='utf-8'))
    vs = list(vehicles(args.dataset))
    uniqueness(summary, args.output_dir)
    hull_panels(vs, args.output_dir)
    classification(summary, args.output_dir)
    print('overlap scene:', overlap_scene(args.dataset, vs, args.output_dir))
    print('Figures:', args.output_dir.resolve())


if __name__ == '__main__':
    main()
