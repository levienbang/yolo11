#!/usr/bin/env python3
"""Hình minh hoạ cách trích đặc trưng từ hộp YOLO và bao lồi trực giao (một ô tô, một xe máy).

Cột 1: ảnh cắt theo hộp YOLO, bao O-Quickhull và các đỉnh của bao.
Cột 2: hộp đưa về lưới chuẩn 64x64, chia 4x4; mỗi ô ghi % diện tích bị bao phủ.
Cột 3: hai đường chéo của bao (khoảng cách giữa hai đường tựa nghiêng 45 độ).
"""
import pickle, sys
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]
from vehicle_pipeline.hull_common import compute_hull

CASES = [(1048, 717, 'Ô tô'), (948, 676, 'Xe máy')]
G = 64
OUT = ROOT / 'report/overleaf/figs/hull_features.png'


def main():
    rows = {(r['frame'], r['tid']): r for r in pickle.load(open(ROOT / 'results/video-classification/cache_yolo.pkl', 'rb'))['rows']}
    cap = cv2.VideoCapture(str(ROOT / 'videos/traffic-night.mp4'))
    fig, axes = plt.subplots(len(CASES), 3, figsize=(12, 3.9 * len(CASES)))
    for row, (frame, tid, name) in zip(axes, CASES):
        r = rows[(frame, tid)]
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        img = cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2RGB)
        x1, y1, x2, y2 = r['box']
        bw, bh = x2 - x1, y2 - y1
        hull = compute_hull(np.asarray(r['pts'], np.int32), 'oquickhull').reshape(-1, 2).astype(float)
        ring = hull[:-1] if np.array_equal(hull[0], hull[-1]) else hull
        pad = 0.08 * max(bw, bh)
        # 1. ảnh + hộp + bao + đỉnh
        ax = row[0]
        ax.imshow(img)
        ax.add_patch(plt.Rectangle((x1, y1), bw, bh, fill=False, ec='#e74c3c', lw=1.6))
        ax.fill(hull[:, 0], hull[:, 1], color='#f39c12', alpha=0.25)
        ax.plot(hull[:, 0], hull[:, 1], color='#f39c12', lw=1.4)
        ax.scatter(ring[:, 0], ring[:, 1], s=4, color='white', zorder=3)
        ax.set_xlim(x1 - pad, x2 + pad); ax.set_ylim(y2 + pad, y1 - pad)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f'{name}: hộp YOLO (đỏ), bao (cam),\n{len(ring)} đỉnh (chấm trắng)', fontsize=10)
        # 2. lưới chuẩn 64x64, 4x4
        nh = np.c_[(hull[:, 0] - x1) / bw, (hull[:, 1] - y1) / bh] * G
        canvas = np.zeros((G, G), np.uint8)
        cv2.fillPoly(canvas, [np.rint(nh).astype(np.int32).reshape(-1, 1, 2)], 1)
        grid = canvas.reshape(4, G // 4, 4, G // 4).mean((1, 3))
        ax = row[1]
        ax.imshow(canvas, cmap='Oranges', vmin=0, vmax=1.6, extent=(0, G, G, 0))
        for k in range(1, 4):
            ax.axhline(k * G / 4, color='k', lw=0.8); ax.axvline(k * G / 4, color='k', lw=0.8)
        for i in range(4):
            for j in range(4):
                ax.text((j + 0.5) * G / 4, (i + 0.5) * G / 4, f'{grid[i, j] * 100:.0f}%', ha='center', va='center', fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f'Hộp chuẩn hoá {G}×{G}, lưới 4×4\ntỉ lệ lấp đầy = {canvas.mean() * 100:.0f}%', fontsize=10)
        # 3. đường chéo, vẽ theo pixel thật để đường tựa đúng 45 độ
        ax = row[2]
        ax.imshow(img, alpha=0.35)
        ax.add_patch(plt.Rectangle((x1, y1), bw, bh, fill=False, ec='#e74c3c', lw=1.2))
        ax.fill(hull[:, 0], hull[:, 1], color='#f39c12', alpha=0.3); ax.plot(hull[:, 0], hull[:, 1], color='#f39c12', lw=1.2)
        hx, hy = hull[:, 0], hull[:, 1]
        L = 2 * max(bw, bh); xs = np.array([x1 - L, x2 + L])
        for v in ((hx + hy).min(), (hx + hy).max()):
            ax.plot(xs, v - xs, '--', color='#2980b9', lw=1.3)
        for v in ((hx - hy).min(), (hx - hy).max()):
            ax.plot(xs, xs - v, '--', color='#27ae60', lw=1.3)
        diag = np.hypot(bw, bh)
        d1 = np.ptp(hx + hy) / np.sqrt(2) / diag
        d2 = np.ptp(hx - hy) / np.sqrt(2) / diag
        # mũi tên d1, d2: đoạn vuông góc giữa hai đường tựa, qua tâm hộp
        cx, cy = x1 + bw / 2, y1 + bh / 2
        for vals, u, base, col, lab in [(hx + hy, np.array([1, 1]) / np.sqrt(2), cx + cy, '#2980b9', 'd1'),
                                        (hx - hy, np.array([1, -1]) / np.sqrt(2), cx - cy, '#27ae60', 'd2')]:
            ta, tb = (vals.min() - base) / np.sqrt(2), (vals.max() - base) / np.sqrt(2)
            pa, pb = np.array([cx, cy]) + ta * u, np.array([cx, cy]) + tb * u
            ax.annotate('', xy=pb, xytext=pa, arrowprops=dict(arrowstyle='<->', color=col, lw=2))
            mid = pa + (0.25 if lab == 'd1' else 0.75) * (pb - pa)
            ax.text(*mid, lab, color='white', fontsize=11, fontweight='bold', ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.15', fc=col, ec='none'))
        ax.set_xlim(x1 - pad, x2 + pad); ax.set_ylim(y2 + pad, y1 - pad); ax.set_aspect('equal')
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f'd1 = {d1:.2f} (xanh dương), d2 = {d2:.2f} (xanh lá)\nkhoảng cách giữa hai đường tựa cùng màu', fontsize=10)
    plt.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT, dpi=170)
    print(OUT)


if __name__ == '__main__':
    main()
