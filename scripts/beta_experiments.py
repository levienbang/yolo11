#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Copyright (C) 2026 nhóm sinh viên trên. Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và README.
"""Experiments with the O_beta-hull on the labeled Vietnamese vehicles (ground-truth masks).

A. Uniqueness: share of vehicles whose connected O_beta-hull is unique, per beta and class.
B. Overlap: in each image, pixels covered by two or more vehicle regions, for the box,
   the hull at pi/2 and pi/4, and the mask itself.
C. Classification: can hull shape features tell car / truck / bus / motorcycle apart better
   than box features alone? Random forest, cross-validation grouped by image
   (needs scikit-learn: pip install scikit-learn).

Hull regions are taken as lattice-point sets: a pixel is in the hull when each of its four closed
beta-quadrants holds a contour pixel (the classical O_beta-hull; equal to the connected hull
when that is unique). For beta in {45, 90, 135} every pixel is a lattice point of the sheared
grid, so the region is exact.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
from prepare_vietnam_segmentation import CLASSES, load_polygons, names_from_yaml
from vehicle_pipeline.hull_common import obeta_polygon

EXACT = {45: 1, 90: 0, 135: -1}          # beta (deg) -> v1 of the direction (v1, 1)
SWEEP = list(range(15, 180, 15))


def lattice_region(points, v1):
    """Classical O_beta-hull as a boolean pixel mask over the points' bounding box (y down).
    Shear: S = x + v1*y, T = -y (y-up, direction (v1, 1)); inverse x = S - v1*y."""
    p = np.unique(points, axis=0)
    S, T = p[:, 0] + v1 * p[:, 1], -p[:, 1]
    s0, t0 = S.min(), T.min()
    g = np.zeros((S.max() - s0 + 1, T.max() - t0 + 1), bool)
    g[S - s0, T - t0] = True
    acc = lambda a: np.logical_or.accumulate(np.logical_or.accumulate(a, 0), 1)
    inside = (acc(g) & acc(g[::-1])[::-1] & acc(g[:, ::-1])[:, ::-1] & acc(g[::-1, ::-1])[::-1, ::-1])
    si, ti = np.nonzero(inside)
    y = -(ti + t0)
    x = (si + s0) - v1 * y
    return x, y


def vehicles(dataset):
    names = names_from_yaml(dataset / 'dataset.yaml')
    with (dataset / 'manifest.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        h, w = cv2.imread(str(dataset / row['image_path'])).shape[:2]
        for k, t in enumerate(load_polygons(dataset / row['label_path'], names, (h, w))):
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, [t['pixels'].reshape(-1, 1, 2)], 1)
            found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            yield dict(image=Path(row['image_path']).name, index=k, cls=CLASSES[t['class_id']],
                       shape=(h, w), mask=mask.astype(bool),
                       contour=np.vstack([c.reshape(-1, 2) for c in found]).astype(np.int64))


def regions(v):
    """Pixel masks of box, hull pi/2, hull pi/4 and the mask, in image coordinates."""
    h, w = v['shape']
    c = v['contour']
    out = {'mask': v['mask']}
    box = np.zeros((h, w), bool)
    x0, y0 = c.min(0); x1, y1 = c.max(0)
    box[y0:y1 + 1, x0:x1 + 1] = True
    out['box'] = box
    for beta in (90, 45):
        x, y = lattice_region(c, EXACT[beta])
        r = np.zeros((h, w), bool)
        ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        r[y[ok], x[ok]] = True
        out[f'hull{beta}'] = r
    return out


def features(v, reg):
    """Shape features of one vehicle; areas in pixels."""
    c = v['contour']
    bw, bh = c.max(0) - c.min(0) + 1
    a_box, a_mask = bw * bh, reg['mask'].sum()
    f = {'box_aspect': bw / bh, 'box_logarea': math.log(a_box)}
    for beta in (90, 45):
        a = reg[f'hull{beta}'].sum()
        ring, res = obeta_polygon(c, beta)
        f[f'h{beta}_solidity'] = a_mask / a            # mask / hull: how much concavity
        f[f'h{beta}_fill'] = a / a_box                  # hull / box
        f[f'h{beta}_extreme'] = len(res['extreme']) / math.sqrt(a_box)
        for name, fr in res['fronts'].items():          # length of each staircase
            f[f'h{beta}_front{name}'] = len(fr) / math.sqrt(a_box)
    f['mask_fill'] = a_mask / a_box
    return f


def overlap(per_image):
    """Pixels covered by >= 2 regions / pixels covered by >= 1, summed over images; and the
    share of vehicle pairs in the same image whose regions intersect."""
    out = {}
    for method in ('box', 'hull90', 'hull45', 'mask'):
        multi = cover = pairs = touching = 0
        for regs in per_image.values():
            stack = np.sum([r[method] for r in regs], axis=0)
            multi += int((stack >= 2).sum()); cover += int((stack >= 1).sum())
            for i in range(len(regs)):
                for j in range(i + 1, len(regs)):
                    pairs += 1
                    touching += bool(np.any(regs[i][method] & regs[j][method]))
        out[method] = dict(overlap_pixel_share=multi / cover, pairs=pairs,
                           intersecting_pairs=touching, intersecting_pair_share=touching / pairs)
    return out


def classify(rows, seed=0):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedGroupKFold
    keys = sorted(rows[0]['features'])
    configs = {
        'box': ['box_aspect', 'box_logarea'],
        'box+hull90': ['box_aspect', 'box_logarea'] + [k for k in keys if k.startswith('h90_')],
        'box+hull90+hull45': ['box_aspect', 'box_logarea'] + [k for k in keys if k.startswith(('h90_', 'h45_'))],
        'box+mask_fill (ref)': ['box_aspect', 'box_logarea', 'mask_fill'],
    }
    y = np.array([r['cls'] for r in rows])
    groups = np.array([r['image'] for r in rows])
    out = {}
    for name, cols in configs.items():
        X = np.array([[r['features'][k] for k in cols] for r in rows])
        acc, f1 = [], []
        for rep in range(5):
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + rep)
            pred = np.empty_like(y)
            for tr, te in cv.split(X, y, groups):
                m = RandomForestClassifier(n_estimators=300, random_state=seed + rep, class_weight='balanced')
                pred[te] = m.fit(X[tr], y[tr]).predict(X[te])
            acc.append(accuracy_score(y, pred)); f1.append(f1_score(y, pred, average='macro'))
            if rep == 0:
                per_class = f1_score(y, pred, average=None, labels=CLASSES)
        out[name] = dict(features=cols, accuracy_mean=float(np.mean(acc)), accuracy_std=float(np.std(acc)),
                         macro_f1_mean=float(np.mean(f1)), macro_f1_std=float(np.std(f1)),
                         f1_per_class_first_repeat=dict(zip(CLASSES, map(float, per_class))))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', type=Path, default=ROOT / 'datasets/vietnam-seg-review-100')
    ap.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/beta-experiments')
    ap.add_argument('--skip-classification', action='store_true')
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows, per_image = [], {}
    for v in vehicles(args.dataset):
        reg = regions(v)
        uniq = {b: bool(obeta_polygon(v['contour'], b)[1]['unique']) for b in SWEEP}
        iou = {m: float((reg[m] & reg['mask']).sum() / (reg[m] | reg['mask']).sum())
               for m in ('box', 'hull90', 'hull45')}
        rows.append(dict(image=v['image'], index=v['index'], cls=v['cls'], unique=uniq, iou=iou,
                         features=features(v, reg)))
        per_image.setdefault(v['image'], []).append(reg)
    print('vehicles:', len(rows), 'images:', len(per_image), flush=True)

    classes = CLASSES + ['all']
    pick = lambda c: [r for r in rows if c == 'all' or r['cls'] == c]
    summary = {
        'vehicles': len(rows), 'images': len(per_image),
        'uniqueness': {str(b): {c: sum(r['unique'][b] for r in pick(c)) / len(pick(c)) for c in classes}
                       for b in SWEEP},
        'counts': {c: len(pick(c)) for c in classes},
        'mean_iou_vs_label_mask': {m: {c: float(np.mean([r['iou'][m] for r in pick(c)])) for c in classes}
                                   for m in ('box', 'hull90', 'hull45')},
        'overlap': overlap(per_image),
    }
    if not args.skip_classification:
        summary['classification'] = classify(rows)

    with (args.output_dir / 'per_vehicle.csv').open('w', newline='', encoding='utf-8') as f:
        fk = sorted(rows[0]['features'])
        wr = csv.writer(f)
        wr.writerow(['image', 'index', 'class'] + [f'unique_{b}' for b in SWEEP]
                    + ['iou_box', 'iou_hull90', 'iou_hull45'] + fk)
        for r in rows:
            wr.writerow([r['image'], r['index'], r['cls']] + [int(r['unique'][b]) for b in SWEEP]
                        + [r['iou'][m] for m in ('box', 'hull90', 'hull45')] + [r['features'][k] for k in fk])
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: summary[k] for k in summary if k != 'uniqueness'}, indent=2, ensure_ascii=False))
    print('uniqueness (all):', {b: round(summary['uniqueness'][str(b)]['all'], 3) for b in SWEEP})
    print('Outputs:', args.output_dir.resolve())


if __name__ == '__main__':
    main()
