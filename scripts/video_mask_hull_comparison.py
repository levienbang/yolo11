#!/usr/bin/env python3
"""Compare raw YOLO masks and orthogonal hulls with the report's random forest.

Run after video_hull_classification.py supplies the cached detections and labels.
The YOLO pass recovers binary masks and pairs them to the saved detections in
each frame. Both models use the same matched samples and temporal split.
"""
import argparse
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import sklearn
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from video_hull_classification import (
    CLASSES, COCO, G, OUT, ROOT, SEED, VIDEO, features, iou_mat, metrics,
    poly_area, resolve_device, vote,
)

RF_SETTINGS = dict(n_estimators=300, max_depth=8, min_samples_leaf=2,
                   class_weight='balanced', random_state=SEED, n_jobs=-1)
MIN_PAIR_IOU = 0.9


def mask_features(mask, detection, hull_values):
    """Measure the original mask with the hull branch's feature definitions."""
    x1, y1, x2, y2 = detection['box']
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    rings = [contour.reshape(-1, 2) for contour in contours]
    parents = hierarchy[0, :, 3]
    area = 0.0
    for i, ring in enumerate(rings):
        sign, parent = 1, parents[i]
        while parent != -1:
            sign, parent = -sign, parents[parent]
        area += sign * poly_area(ring)
    vertices = sum(map(len, rings))
    points = np.vstack(rings).astype(float)
    s, d = points[:, 0] + points[:, 1], points[:, 0] - points[:, 1]
    d1, d2 = (s.max() - s.min()) / np.sqrt(2), (d.max() - d.min()) / np.sqrt(2)
    diag = np.hypot(bw, bh)
    transform = np.array([[G / bw, 0.0, -x1 * G / bw],
                          [0.0, G / bh, -y1 * G / bh]])
    canvas = cv2.warpAffine(mask, transform, (G, G), flags=cv2.INTER_NEAREST)
    grid = canvas.reshape(4, G // 4, 4, G // 4).mean((1, 3)).ravel()
    return {
        'box_aspect': hull_values['box_aspect'],
        'box_logarea': hull_values['box_logarea'],
        'fill_ratio': area / (bw * bh),
        'diag1': d1 / diag,
        'diag2': d2 / diag,
        'diag_ratio': d1 / max(d2, 1e-6),
        'n_vertices': vertices,
        'mask_pts_over_hull': len(detection['pts']) / vertices,
        **{f'grid_{i:02d}': value for i, value in enumerate(grid)},
    }


def contours_match(saved, fresh, classes, masks):
    """Pair detections of the same class by overlap of the saved region and raw mask."""
    if not saved or not fresh:
        return
    old = [row['pts'].astype(np.int32) for row in saved]
    new = [points.astype(np.int32) for points in fresh]
    old_bounds = [[*p.min(axis=0), *(p.max(axis=0) + 1)] for p in old]
    new_bounds = [[*p.min(axis=0), *(p.max(axis=0) + 1)] for p in new]
    bounds_iou = iou_mat(old_bounds, new_bounds)
    scores = np.zeros_like(bounds_iou)
    exact = np.zeros_like(bounds_iou, dtype=bool)
    for i, j in zip(*np.nonzero(bounds_iou >= 0.8)):
        if saved[i]['ycls'] != classes[j]:
            continue
        if np.array_equal(old[i], new[j]):
            exact[i, j] = True
            scores[i, j] = 1
            continue
        x, y = np.minimum(old[i].min(axis=0), new[j].min(axis=0))
        x2, y2 = np.maximum(old[i].max(axis=0), new[j].max(axis=0)) + 1
        shifted = np.array([x, y])
        a = np.zeros((y2 - y, x2 - x), np.uint8)
        cv2.fillPoly(a, [old[i] - shifted], 1)
        b = masks[j, y:y2, x:x2]
        scores[i, j] = np.count_nonzero(a & b) / np.count_nonzero(a | b)
    for i, j in zip(*linear_sum_assignment(-(scores + exact))):
        if scores[i, j] >= MIN_PAIR_IOU:
            yield i, j, scores[i, j], bool(exact[i, j])


def collect(samples, feature_names, output, device):
    from ultralytics import YOLO
    with (OUT / 'cache_yolo.pkl').open('rb') as file:
        cached = pickle.load(file)
    keep = set(zip(samples.frame, samples.tid))
    by_frame = {}
    for row in cached['rows']:
        if (row['frame'], row['tid']) in keep:
            by_frame.setdefault(row['frame'], []).append(row)
    model = YOLO(str(ROOT / 'weights/yolo-large/yolo11l-seg.pt'))
    rows = []
    predictions = model.predict(str(VIDEO), classes=list(COCO), conf=0.25, imgsz=960,
                                retina_masks=True, device=device, stream=True, verbose=False)
    for frame, result in enumerate(predictions):
        saved = by_frame.get(frame, [])
        if saved and result.masks is not None:
            masks = result.masks.data.cpu().numpy().astype(np.uint8)
            classes = [COCO[i] for i in result.boxes.cls.int().cpu().tolist()]
            for i, j, pair_iou, exact in contours_match(saved, result.masks.xy, classes, masks):
                detection = dict(saved[i], pts=result.masks.xy[j])
                hull = features(detection, cached['W'], cached['H'])
                mask = mask_features(masks[j], detection, hull)
                rows.append({
                    'frame': frame, 'tid': detection['tid'], 'pair_iou': pair_iou, 'exact_contour': exact,
                    **{f'{region}_{name}': values[name] for region, values in [('mask', mask), ('hull', hull)]
                       for name in feature_names},
                })
        if (frame + 1) % 100 == 0:
            print(f'{frame + 1}/{cached["nframes"]} frames, {len(rows)} pairs', flush=True)
    pending = output.with_suffix('.tmp')
    pd.DataFrame(rows).to_pickle(pending)
    pending.replace(output)


def compare(samples, pairs, feature_names, cut, output):
    data = samples.merge(pairs, on=['frame', 'tid'], validate='one_to_one')
    train, test = data[data.frame < cut], data[data.frame >= cut]
    summary = {
        'cut_frame': cut, 'features': feature_names, 'random_forest': RF_SETTINGS,
        'reference_labels': 'RT-DETR-x, one pseudo-label per ByteTrack track',
        'scikit_learn': sklearn.__version__, 'confusion_labels': CLASSES,
        'pairing': {'minimum_iou': MIN_PAIR_IOU, 'exact_contours': int(data.exact_contour.sum())},
        'train_candidates': int((samples.frame < cut).sum()), 'train_paired': len(train),
        'test_candidates': int((samples.frame >= cut).sum()), 'test_paired': len(test),
    }
    y = test.label.to_numpy()
    predictions = {'yolo': test.ycls.to_numpy()}
    for region in ('mask', 'hull'):
        columns = [f'{region}_{name}' for name in feature_names]
        model = RandomForestClassifier(**RF_SETTINGS).fit(train[columns], train.label)
        predictions[region] = model.predict(test[columns])
    labels_by_track = test.drop_duplicates('tid').set_index('tid').label
    for region, pred in predictions.items():
        tracks = vote(test.tid, pred)
        summary[region] = {
            'detection': metrics(y, pred),
            'track': metrics(labels_by_track.loc[list(tracks)], list(tracks.values())),
            'confusion': confusion_matrix(y, pred, labels=CLASSES).tolist(),
        }
    mask_ok, hull_ok = predictions['mask'] == y, predictions['hull'] == y
    summary['paired_changes'] = {'hull_only_correct': int((hull_ok & ~mask_ok).sum()),
                                 'mask_only_correct': int((mask_ok & ~hull_ok).sum())}
    summary['hull_minus_mask_accuracy_pp'] = 100 * float(hull_ok.mean() - mask_ok.mean())
    (output / 'mask_hull_comparison.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reference = json.loads((OUT / 'summary.json').read_text())
    names = [f for f in reference['features_hull_only'] if f not in ('concavity', 'iou_hull_box')
             and not f.startswith('quad_')]
    cut = round(0.8 * reference['frames'])
    samples = pd.read_csv(OUT / 'per_detection.csv')
    span = samples.groupby('tid').frame.agg(['min', 'max'])
    crossing = span.index[(span['min'] < cut) & (span['max'] >= cut)]
    samples = samples[~samples.tid.isin(crossing)]
    cache = args.output_dir / 'cache_mask_hull_pairs.pkl'
    if not cache.exists():
        collect(samples, names, cache, resolve_device(args.device))
    compare(samples, pd.read_pickle(cache), names, cut, args.output_dir)


if __name__ == '__main__':
    main()
