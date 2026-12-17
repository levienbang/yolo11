# SPDX-License-Identifier: AGPL-3.0-or-later
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Copyright (C) 2026 nhóm sinh viên trên. Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và README.
"""Hình minh hoạ: một xe qua các khung liên tiếp, ID của bộ theo vết bằng vùng với mặt nạ gốc
(hàng trên, mỗi mảnh một màu) và với bao đã gộp (hàng dưới). Dưới mỗi ảnh ghi ID và IoU của vùng
với vùng cùng loại ở khung liền trước (các khung truyền vào phải liên tiếp).

dump.npz do `region_tracking_experiment.py --dump REF_ID:FIRST:LAST` tạo ra. Hình trong báo cáo:

    python scripts/region_tracking_experiment.py --input videos/video1.mp4 \
        --output-dir outputs/region-tracking-dump-924 --dump 924:1191:1199
    python scripts/make_region_tracking_figure.py outputs/region-tracking-dump-924/dump.npz \
        --frames 1194 1195 1196 --output outputs/region_tracking_example_924.png
"""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

PIECES = [(0.12, 0.47, 0.71), (1.0, 0.6, 0.1), (0.6, 0.3, 0.8), (0.9, 0.2, 0.2)]
HULL = (0.2, 0.75, 0.3)
MIN_FRAGMENT = 0.10  # cùng định nghĩa "phân mảnh" với region_tracking_experiment.py


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dump', type=Path)
    p.add_argument('--frames', type=int, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--margin', type=int, default=25)
    args = p.parse_args()
    d = np.load(args.dump)
    fr = args.frames
    union = np.logical_or.reduce([d[f'hull_{f}'] for f in fr])
    ys, xs = np.nonzero(union)
    H, W = union.shape
    y0, y1 = max(0, ys.min() - args.margin), min(H, ys.max() + args.margin)
    x0, x1 = max(0, xs.min() - args.margin), min(W, xs.max() + args.margin)
    sl = (slice(y0, y1), slice(x0, x1))

    fig, axes = plt.subplots(2, len(fr), figsize=(3.4 * len(fr), 7.0 * (y1 - y0) / (x1 - x0) + 1.0),
                             squeeze=False)
    rows = (('mask', 'mặt nạ gốc'), ('hull', 'bao đã gộp'))
    for i, (key, name) in enumerate(rows):
        for j, f in enumerate(fr):
            img = cv2.cvtColor(d[f'image_{f}'], cv2.COLOR_BGR2RGB)[sl] / 255.0
            region = d[f'{key}_{f}'][sl]
            over = img.copy()
            if key == 'mask':
                n, labels = cv2.connectedComponents(region.astype(np.uint8), connectivity=8)
                order = sorted(range(1, n), key=lambda k: -(labels == k).sum())
                for c, k in enumerate(order):
                    over[labels == k] = 0.45 * over[labels == k] + 0.55 * np.array(PIECES[c % len(PIECES)])
                areas = sorted(((labels == k).sum() for k in range(1, n)), reverse=True)
                split = len(areas) >= 2 and areas[1] >= MIN_FRAGMENT * sum(areas)
                pieces = f', bị tách {n - 1} mảnh' if split else ''
            else:
                over[region] = 0.45 * over[region] + 0.55 * np.array(HULL)
                pieces = ''
            ax = axes[i, j]
            ax.imshow(over)
            tid = int(d[f'{key}_id_{f}'])
            ax.set_title(f'khung {f}: {name}{pieces}', fontsize=9.5)
            label = f'ID #{tid}'
            if j > 0:
                a, b = d[f'{key}_{fr[j - 1]}'], d[f'{key}_{f}']
                if tid != int(d[f'{key}_id_{fr[j - 1]}']):
                    label += ' (ID mới)'
                label += f',  IoU = {(a & b).sum() / (a | b).sum():.2f}'.replace('.', ',')
            ax.set_xlabel(label, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, bbox_inches='tight')
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
