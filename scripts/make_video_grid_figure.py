#!/usr/bin/env python3
"""Hình 3x2: sáu khung trong 20% thời lượng cuối của video, mỗi xe ghi lớp + conf của YOLO và
của random forest (xanh = đúng, đỏ = sai). Đọc kết quả của render_test_confidence_video.py."""
import pickle, sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]
from vehicle_pipeline.hull_common import compute_hull

RES = ROOT / 'results/video-classification'
FRAMES = [1448, 1481, 1515, 1532, 1575, 1616]
OUT = ROOT / 'report/overleaf/figs/video_test_grid.jpg'
SHORT = {'car': 'oto', 'truck': 'xe tai', 'bus': 'xe buyt', 'motorcycle': 'xe may'}
GREEN, RED, WHITE = (60, 220, 60), (60, 60, 240), (255, 255, 255)
PW, PH = 960, 600  # kích thước mỗi ô
FS, LH = 0.75, 24


def panel(img, rows, pts, fi):
    font = cv2.FONT_HERSHEY_SIMPLEX
    for _, r in rows.iterrows():
        p = pts.get((fi, r.tid))
        if p is not None:
            h = compute_hull(np.asarray(p, np.int32), 'oquickhull').reshape(-1, 1, 2).astype(np.int32)
            cv2.polylines(img, [h], True, WHITE, 2)
    placed = []  # các ô nhãn đã đặt, tránh đè nhau
    tw = 215
    for _, r in rows.sort_values('y1').iterrows():
        lines = [(f'YOLO {SHORT[r.ycls]} {r.conf:.2f}', GREEN if r.ycls == r.label else RED),
                 (f'RF   {SHORT[r.ml_cls]} {r.ml_conf:.2f}', GREEN if r.ml_cls == r.label else RED)]
        hgt = LH * len(lines) + 4
        x = int(min(max(r.x1, 2), img.shape[1] - tw))
        cands = [r.y1 - hgt - 2, r.y1 + 2, r.y2 + 2] + [r.y1 - hgt - 2 - k * 12 for k in range(1, 15)]
        for y0 in cands:
            y0 = int(max(0, min(y0, img.shape[0] - hgt)))
            box = (x, y0, x + tw, y0 + hgt)
            if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in placed):
                break
        placed.append(box)
        for k, (t, c) in enumerate(lines):
            y = y0 + LH * (k + 1) - 4
            cv2.putText(img, t, (x, y), font, FS, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(img, t, (x, y), font, FS, c, 2, cv2.LINE_AA)
    # cắt quanh các xe, giữ tỉ lệ PW:PH
    H, W = img.shape[:2]
    x1, y1 = rows.x1.min() - 40, rows.y1.min() - 2 * LH - 30
    x2, y2 = rows.x2.max() + 40, rows.y2.max() + 20
    w, h = x2 - x1, y2 - y1
    if w / h < PW / PH:
        w = h * PW / PH
    else:
        h = w * PH / PW
    w, h = min(w, W), min(h, H)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    a = int(np.clip(cx - w / 2, 0, W - w)); b = int(np.clip(cy - h / 2, 0, H - h))
    crop = img[b:b + int(h), a:a + int(w)]
    return cv2.resize(crop, (PW, PH), interpolation=cv2.INTER_AREA)


def main():
    te = pd.read_csv(RES / 'test_last20_confidence.csv')
    det = pd.read_csv(RES / 'per_detection.csv')[['frame', 'tid', 'x1', 'y1', 'x2', 'y2']]
    te = te.merge(det, on=['frame', 'tid'])
    pts = {(r['frame'], r['tid']): r['pts'] for r in pickle.load(open(RES / 'cache_yolo.pkl', 'rb'))['rows']
           if r['frame'] in FRAMES}
    cap = cv2.VideoCapture(str(ROOT / 'videos/traffic-night.mp4'))
    tiles = []
    for fi in FRAMES:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        img = cap.read()[1]
        tiles.append(panel(img, te[te.frame == fi], pts, fi))
    gap = 12
    white = lambda w, h: np.full((h, w, 3), 255, np.uint8)
    rows = [np.hstack([tiles[i], white(gap, PH), tiles[i + 1]]) for i in range(0, 6, 2)]
    out = np.vstack(sum([[r, white(r.shape[1], gap)] for r in rows], [])[:-1])
    cv2.imwrite(str(OUT), out, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(OUT, out.shape)


if __name__ == '__main__':
    main()
