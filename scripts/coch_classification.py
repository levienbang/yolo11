#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Copyright (C) 2026 nhóm sinh viên trên. Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và README.
"""Re-classify YOLO11-l detections with features of the connected orthogonal convex hull (COCH).

Suggested by ThS. Trần Anh Dũng: compare "YOLO + bounding box" with "YOLO + COCH" on per-class accuracy,
using hull features such as the hull area over the true region area, the two diagonal lengths of the hull
and the share of hull area in each quadrant.

Protocol
  * YOLO11-l on the 100 labeled Vietnamese images (conf >= 0.20, imgsz 960, retina masks).
  * Each detection is matched to a label regardless of class (mask IoU >= 0.5, one-to-one by confidence);
    the label's class is the target. Unmatched detections are left out: this measures classification
    of vehicles YOLO has found, not detection.
  * Feature sets (all include YOLO's own class and confidence):
      yolo        YOLO's class as is (no extra model)
      yolo+box    + box width/height ratio, box area, box size and vertical position in the image
      yolo+coch   + COCH features at beta = pi/2
      yolo+box+coch, yolo+box+coch+beta45 (adds the same features of the O_beta-hull at pi/4)
  * Random forest, 5-fold cross-validation grouped by image, repeated with 5 seeds.

python scripts/coch_classification.py --output-dir outputs/coch-classification
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
import evaluate_vietnam_segmentation as ev
from evaluation_metrics import region, region_iou
from vehicle_pipeline.device import resolve_device
from vehicle_pipeline.hull_common import compute_hull
from vehicle_pipeline.vehicle_benchmark import CLASSES

WEIGHTS = ROOT / 'weights/yolo-large/yolo11l-seg.pt'
CONF = 0.20
NAMES_VI = {'car': 'ô tô', 'truck': 'xe tải', 'bus': 'xe buýt', 'motorcycle': 'xe máy'}


def polygon_area(p):
    p = np.asarray(p, dtype=np.float64).reshape(-1, 2)
    if len(p) > 1 and np.array_equal(p[0], p[-1]):
        p = p[:-1]
    if len(p) < 3:
        return 0.0
    x, y = p.T
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def hull_features(points, mask, prefix, algorithm, beta=45.0):
    """Features of one hull: area over the mask area, the two diagonals, quadrant shares, fill, vertices."""
    hull = compute_hull(points, algorithm, beta)
    x0, y0 = points.min(0)
    x1, y1 = points.max(0)
    bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
    diag = float(np.hypot(bw, bh))
    h = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(h, [hull.reshape(-1, 1, 2)], 1)
    cv2.polylines(h, [hull.reshape(-1, 1, 2)], True, 1, 1)
    a_hull = max(1, int(h.sum()))
    a_mask = max(1, int(mask.sum()))
    ys, xs = np.nonzero(h)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    quad = [np.mean((xs < cx) & (ys < cy)), np.mean((xs >= cx) & (ys < cy)),
            np.mean((xs < cx) & (ys >= cy)), np.mean((xs >= cx) & (ys >= cy))]
    s, d = hull[:, 0] + hull[:, 1], hull[:, 0] - hull[:, 1]        # extents along the two diagonals
    d1, d2 = (s.max() - s.min()) / np.sqrt(2), (d.max() - d.min()) / np.sqrt(2)
    return {f'{prefix}_area_over_mask': a_hull / a_mask,             # bao / biên thực
            f'{prefix}_fill_box': a_hull / (bw * bh),
            f'{prefix}_diag1': d1 / diag, f'{prefix}_diag2': d2 / diag,
            f'{prefix}_diag_ratio': d1 / max(d2, 1e-6),
            f'{prefix}_q_tl': quad[0], f'{prefix}_q_tr': quad[1], f'{prefix}_q_bl': quad[2], f'{prefix}_q_br': quad[3],
            f'{prefix}_vertices': (len(hull) - 1) / np.sqrt(a_hull)}


def collect(device):
    from ultralytics import YOLO
    model = YOLO(str(WEIGHTS))
    names = {i: n.lower() for i, n in model.names.items()}
    classes = [i for i, n in names.items() if n in CLASSES]
    root = ROOT / 'datasets/vietnam-seg-review-100'
    with (root / 'manifest.csv').open(encoding='utf-8') as f:
        manifest = list(csv.DictReader(f))
    rows, total_gt = [], 0
    for item in manifest:
        image = cv2.imread(str(root / item['image_path']))
        h, w = image.shape[:2]
        targets, _ = ev.load_gt(root / item['label_path'], (h, w))
        total_gt += len(targets)
        res = model.predict(image, classes=classes, conf=CONF, iou=.7, imgsz=960, max_det=300,
                            device=device, retina_masks=True, verbose=False)[0]
        if res.masks is None:
            continue
        data = res.boxes.data.cpu().numpy()
        masks = res.masks.data.cpu().numpy() > .5
        dets = [(row, m, np.asarray(p, np.int32)) for row, m, p in zip(data, masks, res.masks.xy) if len(p) >= 3]
        dets.sort(key=lambda d: -d[0][-2])
        used = set()
        for row, m, pts in dets:
            r = region(m)
            ious = [region_iou(r, t['region']) if j not in used else -1 for j, t in enumerate(targets)]
            if not ious or max(ious) < 0.5:
                continue
            j = int(np.argmax(ious))
            used.add(j)
            x1, y1, x2, y2 = row[:4]
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            f = {'image': Path(item['image_path']).name, 'label': CLASSES[targets[j]['class']],
                 'x1': float(x1), 'y1': float(y1), 'x2': float(x2), 'y2': float(y2), 'gt_index': j,
                 'yolo_class': CLASSES.index(names[int(row[-1])]), 'yolo_conf': float(row[-2]),
                 'box_aspect': bw / bh, 'box_logarea': float(np.log(bw * bh / (w * h))),
                 'box_w': bw / w, 'box_h': bh / h, 'box_cy': (y1 + y2) / 2 / h}
            f.update(hull_features(pts, m, 'coch', 'oquickhull'))
            f.update(hull_features(pts, m, 'b45', 'obeta', 45.0))
            rows.append(f)
    return rows, total_gt


def evaluate(rows, seeds=5):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedGroupKFold
    y = np.array([CLASSES.index(r['label']) for r in rows])
    yolo = np.array([r['yolo_class'] for r in rows])
    groups = np.array([r['image'] for r in rows])
    keys = list(rows[0])
    onehot = np.eye(len(CLASSES))[yolo]
    base = np.c_[onehot, [r['yolo_conf'] for r in rows]]
    pick = lambda pre: np.array([[r[k] for k in keys if k.startswith(pre)] for r in rows], dtype=float)
    box, coch, b45 = pick('box_'), pick('coch_'), pick('b45_')
    configs = {'yolo+box': np.c_[base, box], 'yolo+coch': np.c_[base, coch],
               'yolo+box+coch': np.c_[base, box, coch], 'yolo+box+coch+beta45': np.c_[base, box, coch, b45]}

    def scores(pred):
        out = {'accuracy': float(np.mean(pred == y))}
        for c, name in enumerate(CLASSES):
            sel = y == c
            out[f'acc_{name}'] = float(np.mean(pred[sel] == c)) if sel.any() else None
        out['errors'] = int(np.sum(pred != y))
        out['fixed_vs_yolo'] = int(np.sum((pred == y) & (yolo != y)))
        out['broken_vs_yolo'] = int(np.sum((pred != y) & (yolo == y)))
        return out

    result = {'yolo': {**scores(yolo), 'std_accuracy': 0.0}}
    confusion = {}
    for name, X in configs.items():
        runs = []
        for seed in range(seeds):
            pred = np.empty_like(y)
            for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, groups):
                m = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight='balanced',
                                           random_state=seed).fit(X[tr], y[tr])
                pred[te] = m.predict(X[te])
            runs.append(scores(pred))
            if seed == 0:
                confusion[name] = np.bincount(y * len(CLASSES) + pred, minlength=len(CLASSES) ** 2) \
                    .reshape(len(CLASSES), -1).tolist()
        agg = {k: float(np.mean([r[k] for r in runs if r[k] is not None])) for k in runs[0]}
        agg['std_accuracy'] = float(np.std([r['accuracy'] for r in runs]))
        result[name] = agg
    confusion['yolo'] = np.bincount(y * len(CLASSES) + yolo, minlength=len(CLASSES) ** 2).reshape(len(CLASSES), -1).tolist()
    return result, confusion


def pipeline(rows, seeds=5, thresholds=(0.6, 0.7, 0.8, 0.9)):
    """Pipeline suggested by the supervisor: contour -> orthogonal hull -> features + labels -> classifier
    (random forest, SVM, or a small neural network). Two uses:
      shape_only: the hull classifier alone, compared with YOLO's own class;
      filter:     keep YOLO's class unless YOLO says car or truck and the hull classifier gives the other one
                  of the pair a probability >= t (a refinement filter for the car/truck confusion)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    y = np.array([CLASSES.index(r['label']) for r in rows])
    yolo = np.array([r['yolo_class'] for r in rows])
    groups = np.array([r['image'] for r in rows])
    keys = list(rows[0])
    feats = {'box': [k for k in keys if k.startswith('box_')],
             'coch': [k for k in keys if k.startswith('coch_')],
             'box+coch': [k for k in keys if k.startswith(('box_', 'coch_'))]}
    models = {
        'random_forest': lambda s: RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight='balanced',
                                                          random_state=s),
        'svm': lambda s: make_pipeline(StandardScaler(), SVC(C=3, gamma='scale', class_weight='balanced',
                                                             probability=True, random_state=s)),
        'mlp': lambda s: make_pipeline(StandardScaler(), MLPClassifier((32, 16), max_iter=3000, alpha=1e-3,
                                                                       random_state=s)),
    }
    car, truck = CLASSES.index('car'), CLASSES.index('truck')
    out = {}
    for fname, cols in feats.items():
        X = np.array([[r[k] for k in cols] for r in rows], dtype=float)
        for mname, make in models.items():
            acc, f_acc = [], {t: [] for t in thresholds}
            fixed, broken = {t: [] for t in thresholds}, {t: [] for t in thresholds}
            for seed in range(seeds):
                proba = np.zeros((len(y), len(CLASSES)))
                for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, groups):
                    m = make(seed).fit(X[tr], y[tr])
                    proba[np.ix_(te, m.classes_)] = m.predict_proba(X[te])
                acc.append(np.mean(proba.argmax(1) == y))
                for t in thresholds:
                    pred = yolo.copy()
                    flip_to_truck = (yolo == car) & (proba[:, truck] >= t)
                    flip_to_car = (yolo == truck) & (proba[:, car] >= t)
                    pred[flip_to_truck], pred[flip_to_car] = truck, car
                    f_acc[t].append(np.mean(pred == y))
                    fixed[t].append(np.sum((pred == y) & (yolo != y)))
                    broken[t].append(np.sum((pred != y) & (yolo == y)))
            out[f'{fname}|{mname}'] = {
                'shape_only_accuracy': float(np.mean(acc)), 'shape_only_std': float(np.std(acc)),
                'filter': {str(t): {'accuracy': float(np.mean(f_acc[t])), 'fixed': float(np.mean(fixed[t])),
                                    'broken': float(np.mean(broken[t]))} for t in thresholds}}
    return {'yolo_accuracy': float(np.mean(yolo == y)), 'runs': out}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/coch-classification')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--features', type=Path, help='Reuse a features.csv instead of running YOLO')
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.features:
        with args.features.open(encoding='utf-8') as f:
            rows = [{k: (v if k in ('image', 'label') else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]
        for r in rows:
            r['yolo_class'] = int(r['yolo_class'])
        total_gt = None
    else:
        rows, total_gt = collect(resolve_device(args.device))
        with (args.output_dir / 'features.csv').open('w', newline='', encoding='utf-8') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader(); wr.writerows(rows)
    result, confusion = evaluate(rows)
    pipe = pipeline(rows)
    summary = {'matched_vehicles': len(rows), 'labeled_vehicles': total_gt,
               'per_class_count': {c: sum(r['label'] == c for r in rows) for c in CLASSES},
               'classes': CLASSES, 'results': result, 'confusion_rows_true_cols_pred': confusion,
               'pipeline_contour_hull_features_classifier': pipe}
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ('matched_vehicles', 'labeled_vehicles', 'per_class_count')}, ensure_ascii=False))
    for name, r in result.items():
        print(f"{name:<24} acc {100*r['accuracy']:5.1f} ±{100*r['std_accuracy']:.1f} | "
              + ' '.join(f"{NAMES_VI[c]} {100*r['acc_'+c]:5.1f}" for c in CLASSES)
              + f" | sai {r['errors']:.1f}, sửa đúng {r['fixed_vs_yolo']:.1f}, làm sai thêm {r['broken_vs_yolo']:.1f}")
    print('YOLO confusion (rows true, cols pred):', confusion['yolo'])
    print(f"\nPipeline (YOLO accuracy {100*pipe['yolo_accuracy']:.1f})")
    for name, r in pipe['runs'].items():
        best = max(r['filter'].items(), key=lambda kv: kv[1]['accuracy'])
        print(f"{name:<26} shape-only {100*r['shape_only_accuracy']:5.1f} ±{100*r['shape_only_std']:.1f} | "
              + ' '.join(f"t={t}: {100*v['accuracy']:.1f} (+{v['fixed']:.1f}/-{v['broken']:.1f})" for t, v in r['filter'].items()))


if __name__ == '__main__':
    main()
