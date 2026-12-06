#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Copyright (C) 2026 nhóm sinh viên trên. Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và README.
"""Hình minh hoạ hai tiêu chí: (a) một xe với ba vùng; (b) một cặp xe gần nhau.

Chạy:  python scripts/make_two_criteria_figure.py  -> results/two-criteria/two_criteria_examples.png
"""
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from two_criteria import DATASET, KINDS, CLASSES, fill, load_polygons, three_regions

COLORS = {'hop': (214, 39, 40), 'bao_loi': (31, 119, 180), 'bao_truc_giao': (44, 160, 44)}   # RGB
LABELS = {'hop': 'Hộp chữ nhật', 'bao_loi': 'Bao lồi thường', 'bao_truc_giao': 'Bao lồi trực giao'}
EXAMPLES = [('val01_00048_jpg.rf.3d20b368962e12ed1b39413afe7039f3.jpg', [7], '(a) Tiêu chí 1: một xe máy'),
            ('train01_00221_jpg.rf.9a2f207aff31bb8a35ae127910610891.jpg', [0, 2], '(b) Tiêu chí 2: ô tô và xe máy')]


def panel(filename, ids):
    image = cv2.cvtColor(cv2.imread(str(DATASET / 'images' / filename)), cv2.COLOR_BGR2RGB)
    label = DATASET / 'labels' / Path(filename).with_suffix('.txt').name
    polys = load_polygons(label, dict(enumerate(CLASSES)), image.shape[:2])
    canvas = image.copy()
    union = np.zeros(image.shape[:2], bool)
    for k in ids:
        M = fill(polys[k]['pixels'], image.shape[:2])
        regions, _ = three_regions(M)
        canvas[M] = (0.55 * canvas[M] + 0.45 * np.array([255, 200, 0])).astype(np.uint8)   # mặt nạ: vàng
        for kind in KINDS:
            contours, _ = cv2.findContours(regions[kind].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(canvas, contours, -1, COLORS[kind], 1)
        union |= regions['hop']
    ys, xs = np.nonzero(union)
    pad = 12
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, image.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, image.shape[1])
    crop = canvas[y0:y1, x0:x1]
    return cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (filename, ids, title) in zip(axes, EXAMPLES):
        ax.imshow(panel(filename, ids))
        ax.set_title(title)
        ax.axis('off')
    handles = [Line2D([], [], color=np.array(COLORS[k]) / 255, lw=2, label=LABELS[k]) for k in KINDS]
    handles.append(Line2D([], [], color=(1, 0.78, 0), lw=6, label='Mặt nạ gốc'))
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    out = ROOT / 'results/two-criteria/two_criteria_examples.png'
    fig.savefig(out, dpi=200)
    print('Đã ghi', out)


if __name__ == '__main__':
    main()
