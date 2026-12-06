#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Copyright (C) 2026 nhóm sinh viên trên. Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và README.
"""Crop every vehicle where YOLO11-l's class differs from the label, to check whether the label or YOLO is wrong.

python scripts/coch_confusion_sheet.py   (reads outputs/coch-classification/features.csv)
"""
import csv
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['car', 'truck', 'bus', 'motorcycle']
VI = {'car': 'ô tô', 'truck': 'xe tải', 'bus': 'xe buýt', 'motorcycle': 'xe máy'}


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'outputs/coch-classification/features.csv'
    out = src.parent / 'yolo_class_errors.jpg'
    rows = [r for r in csv.DictReader(src.open(encoding='utf-8'))
            if CLASSES[int(float(r['yolo_class']))] != r['label']]
    rows.sort(key=lambda r: (r['label'], CLASSES[int(float(r['yolo_class']))]))
    images = {p.name: p for p in (ROOT / 'datasets/vietnam-seg-review-100').rglob('*.jpg')}
    cols = 6
    nrows = (len(rows) + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(cols * 3.2, nrows * 3.0))
    for ax in axes.ravel():
        ax.axis('off')
    with (src.parent / 'yolo_class_errors.csv').open('w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        wr.writerow(['so', 'anh', 'nhan', 'yolo_doan', 'yolo_conf'])
        for k, (ax, r) in enumerate(zip(axes.ravel(), rows), 1):
            img = cv2.cvtColor(cv2.imread(str(images[r['image']])), cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            x1, y1, x2, y2 = (float(r[c]) for c in ('x1', 'y1', 'x2', 'y2'))
            m = 0.15 * max(x2 - x1, y2 - y1)
            crop = img[int(max(0, y1 - m)):int(min(h, y2 + m)), int(max(0, x1 - m)):int(min(w, x2 + m))]
            pred = CLASSES[int(float(r['yolo_class']))]
            ax.imshow(crop)
            ax.set_title(f"#{k} nhãn: {VI[r['label']]}\nYOLO: {VI[pred]} ({float(r['yolo_conf']):.2f})", fontsize=10)
            wr.writerow([k, r['image'], VI[r['label']], VI[pred], round(float(r['yolo_conf']), 3)])
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(len(rows), 'errors ->', out)


if __name__ == '__main__':
    main()
