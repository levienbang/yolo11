#!/usr/bin/env python3
"""Classify vehicles in one night video from hull-vs-box geometry; pseudo labels from RT-DETR (not YOLO).

python scripts/video_hull_classification.py   (stages cached in results/video-classification/cache_*.pkl)
"""
import json, pickle, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
from vehicle_pipeline.device import resolve_device
from vehicle_pipeline.hull_common import compute_hull

VIDEO = ROOT / 'videos/traffic-night.mp4'
OUT = ROOT / 'results/video-classification'
CLASSES = ['car', 'truck', 'bus', 'motorcycle']
COCO = {2: 'car', 7: 'truck', 5: 'bus', 3: 'motorcycle'}   # coco id -> name (YOLO11 + RT-DETR share COCO ids)
SEED = 0
MIN_MATCH = 3


def stage_yolo(device):
    from ultralytics import YOLO
    model = YOLO(str(ROOT / 'weights/yolo-large/yolo11l-seg.pt'))
    rows = []
    for fi, r in enumerate(model.track(source=str(VIDEO), stream=True, persist=True, tracker='bytetrack.yaml',
                                       classes=list(COCO), conf=0.25, imgsz=960, retina_masks=True,
                                       device=device, verbose=False)):
        if fi == 0:
            H, W = r.orig_shape
        if r.boxes is None or r.boxes.id is None or r.masks is None:
            continue
        ids = r.boxes.id.cpu().numpy().astype(int)
        xyxy = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        for i in range(len(ids)):
            pts = np.asarray(r.masks.xy[i], np.float32)
            if len(pts) < 3:
                continue
            rows.append(dict(frame=fi, tid=int(ids[i]), box=xyxy[i].tolist(), ycls=COCO[int(cls[i])],
                             conf=float(conf[i]), pts=pts))
    return dict(rows=rows, W=W, H=H, nframes=fi + 1)


def stage_teacher(device):
    from ultralytics import RTDETR
    model = RTDETR('rtdetr-x.pt')
    out = {}
    for fi, r in enumerate(model.predict(source=str(VIDEO), stream=True, classes=list(COCO), conf=0.25,
                                         imgsz=640, device=device, verbose=False)):
        b = r.boxes
        out[fi] = (b.xyxy.cpu().numpy(), [COCO[int(c)] for c in b.cls.cpu().numpy()], b.conf.cpu().numpy())
    return out


def iou_mat(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def poly_area(p):
    p = np.asarray(p, float).reshape(-1, 2)
    if len(p) > 1 and np.array_equal(p[0], p[-1]):
        p = p[:-1]
    if len(p) < 3:
        return 0.0
    x, y = p.T
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


G = 64  # raster resolution of box


def features(d, W, H, beta=90):
    """Đặc trưng của bao so với hộp; beta=90 là bao lồi trực giao (O-Quickhull), góc khác là beta hull."""
    x1, y1, x2, y2 = d['box']
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    algorithm = 'oquickhull' if beta == 90 else 'obeta'
    hull = compute_hull(np.asarray(d['pts'], np.int32), algorithm, beta).astype(np.float64)
    hull = hull.reshape(-1, 2)
    nv = len(hull) - 1 if len(hull) > 1 and np.array_equal(hull[0], hull[-1]) else len(hull)
    ha = poly_area(hull)
    # rasterise hull in normalised box coordinates
    nh = np.c_[(hull[:, 0] - x1) / bw, (hull[:, 1] - y1) / bh] * G
    canvas = np.zeros((G, G), np.uint8)
    cv2.fillPoly(canvas, [np.rint(nh).astype(np.int32).reshape(-1, 1, 2)], 1)
    grid = canvas.reshape(4, G // 4, 4, G // 4).mean((1, 3)).ravel()
    quad = canvas.reshape(2, G // 2, 2, G // 2).mean((1, 3)).ravel()
    # hull-vs-box IoU (hull clipped to box coordinates; box fully contains the mask, hull may leak slightly)
    hb = np.array([hull[:, 0].min(), hull[:, 1].min(), hull[:, 0].max(), hull[:, 1].max()])
    inter = canvas.sum() / G / G * bw * bh
    iou_hb = inter / (ha + bw * bh - inter + 1e-9)
    s, dd = hull[:, 0] + hull[:, 1], hull[:, 0] - hull[:, 1]
    d1, d2 = (s.max() - s.min()) / np.sqrt(2), (dd.max() - dd.min()) / np.sqrt(2)
    diag = np.hypot(bw, bh)
    f = {'fill_ratio': ha / (bw * bh), 'iou_hull_box': iou_hb, 'concavity': 1 - ha / (bw * bh),
         'box_aspect': bw / bh, 'box_logarea': np.log(bw * bh / (W * H)),
         'diag1': d1 / diag, 'diag2': d2 / diag, 'diag_ratio': d1 / max(d2, 1e-6), 'n_vertices': nv,
         'mask_pts_over_hull': len(d['pts']) / max(nv, 1)}
    f['mask_pts_over_hull'] = float(f['mask_pts_over_hull'])
    for i, v in enumerate(grid):
        f[f'grid_{i:02d}'] = v
    for i, v in enumerate(quad):
        f[f'quad_{i}'] = v
    return f


def build(Y, T):
    W, H = Y['W'], Y['H']
    rows = Y['rows']
    byframe = defaultdict(list)
    for i, d in enumerate(rows):
        byframe[d['frame']].append(i)
    teach = [None] * len(rows)
    for fi, idx in byframe.items():
        tb, tc, _ = T.get(fi, (np.zeros((0, 4)), [], []))
        if len(tb) == 0:
            continue
        M = iou_mat([rows[i]['box'] for i in idx], tb)
        for k, i in enumerate(idx):
            j = int(M[k].argmax())
            if M[k, j] >= 0.5:
                teach[i] = tc[j]
    for i, d in enumerate(rows):
        d['teacher'] = teach[i]
        d.update(features(d, W, H))
    return rows


def metrics(y, p):
    from sklearn.metrics import f1_score
    y, p = np.asarray(y), np.asarray(p)
    out = {'n': int(len(y)), 'accuracy': float((y == p).mean()), 'macro_f1': float(f1_score(y, p, labels=CLASSES, average='macro', zero_division=0))}
    out['recall'] = {c: (float((p[y == c] == c).mean()) if (y == c).any() else None) for c in CLASSES}
    return out


def vote(tids, preds):
    d = defaultdict(list)
    for t, p in zip(tids, preds):
        d[t].append(p)
    return {t: Counter(v).most_common(1)[0][0] for t, v in d.items()}


def run_split(df, train_t, test_t, feats_hull, feats_full, seed=SEED):
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    tr, te = df[df.tid.isin(train_t)], df[df.tid.isin(test_t)]
    res = {'train_tracks': dict(Counter(tr.drop_duplicates('tid').label)), 'test_tracks': dict(Counter(te.drop_duplicates('tid').label)),
           'train_dets': dict(Counter(tr.label)), 'test_dets': dict(Counter(te.label))}
    tl = te.drop_duplicates('tid').set_index('tid').label
    preds = {'yolo': te.ycls.values}
    models = {'rf': lambda: RandomForestClassifier(300, class_weight='balanced', random_state=seed, n_jobs=-1, min_samples_leaf=2),
              'hgb': lambda: HistGradientBoostingClassifier(class_weight='balanced', random_state=seed, max_iter=150)}
    for mn, mk in models.items():
        for fn, fs in (('hull', feats_hull), ('hull+yolo', feats_full)):
            m = mk().fit(tr[fs].values, tr.label.values)
            preds[f'{mn}_{fn}'] = m.predict(te[fs].values)
    res['detection'], res['track'] = {}, {}
    for k, p in preds.items():
        res['detection'][k] = metrics(te.label.values, p)
        v = vote(te.tid.values, p)
        ts = list(v)
        res['track'][k] = metrics([tl[t] for t in ts], [v[t] for t in ts])
    y = te.label.values; yo = preds['yolo']
    for mn in models:
        c = preds[f'{mn}_hull+yolo']
        res[f'{mn}_hull+yolo_vs_yolo_detection'] = {'errors_fixed': int(((yo != y) & (c == y)).sum()), 'correct_broken': int(((yo == y) & (c != y)).sum())}
        vy, vc = vote(te.tid.values, yo), vote(te.tid.values, c)
        res[f'{mn}_hull+yolo_vs_yolo_track'] = {'errors_fixed': int(sum(vy[t] != tl[t] and vc[t] == tl[t] for t in vy)),
                                               'correct_broken': int(sum(vy[t] == tl[t] and vc[t] != tl[t] for t in vy))}
    ok = yo == y
    res['yolo_conf'] = {'mean_correct': float(te.conf[ok].mean()) if ok.any() else None, 'mean_wrong': float(te.conf[~ok].mean()) if (~ok).any() else None}
    return res, te.assign(**{f'pred_{k}': v for k, v in preds.items() if k != 'yolo'})


def main():
    import pandas as pd
    from sklearn.model_selection import train_test_split
    OUT.mkdir(parents=True, exist_ok=True)
    device = resolve_device('auto')
    timing = {}
    cy, ct = OUT / 'cache_yolo.pkl', OUT / 'cache_teacher.pkl'
    t0 = time.time()
    if cy.exists():
        Y = pickle.load(open(cy, 'rb'))
    else:
        Y = stage_yolo(device); pickle.dump(Y, open(cy, 'wb'))
    timing['yolo_track_s'] = round(time.time() - t0, 1); t0 = time.time()
    if ct.exists():
        T = pickle.load(open(ct, 'rb'))
    else:
        T = stage_teacher(device); pickle.dump(T, open(ct, 'wb'))
    timing['rtdetr_s'] = round(time.time() - t0, 1); t0 = time.time()
    rows = build(Y, T)
    timing['features_s'] = round(time.time() - t0, 1)
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ('pts', 'box')} | dict(zip(['x1', 'y1', 'x2', 'y2'], r['box'])) for r in rows])
    df['teacher'] = df.teacher.astype(object)
    # track-level pseudo labels
    m = df[df.teacher.notna()]
    cnt = m.groupby('tid').size()
    lab = m.groupby('tid').teacher.agg(lambda s: Counter(s).most_common(1)[0][0])
    keep = cnt[cnt >= MIN_MATCH].index
    all_tracks = df.tid.nunique()
    df['label'] = df.tid.map(lab)
    dropped = all_tracks - len(keep)
    df = df[df.tid.isin(keep)].copy()
    ymaj = df.groupby('tid').ycls.agg(lambda s: Counter(s).most_common(1)[0][0])
    tl = df.drop_duplicates('tid').set_index('tid').label
    agree_tr = float((ymaj.reindex(tl.index) == tl).mean())
    agree_det = float((df.ycls == df.label).mean())
    conf_mat = pd.crosstab(tl, ymaj.reindex(tl.index)).to_dict()
    feats_hull = [c for c in df.columns if c.startswith(('grid_', 'quad_')) or c in
                  ('fill_ratio', 'iou_hull_box', 'concavity', 'box_aspect', 'box_logarea', 'diag1', 'diag2', 'diag_ratio', 'n_vertices', 'mask_pts_over_hull')]
    for c in CLASSES:
        df[f'yolo_{c}'] = (df.ycls == c).astype(int)
    feats_full = feats_hull + [f'yolo_{c}' for c in CLASSES] + ['conf']
    summary = {'video': 'videos/traffic-night.mp4', 'frames': Y['nframes'], 'detections_total': len(rows),
               'tracks_total': all_tracks, 'tracks_dropped_lt3_matched': int(dropped), 'tracks_kept': int(len(keep)),
               'detections_kept': int(len(df)), 'tracks_per_class': dict(Counter(tl)), 'detections_per_class': dict(Counter(df.label)),
               'teacher_vs_yolo_agreement': {'track_majority': agree_tr, 'detection': agree_det, 'confusion_teacher_rows_yolo_cols': {str(k): v for k, v in conf_mat.items()}},
               'features_hull_only': feats_hull, 'features_hull_plus_yolo': feats_full[len(feats_hull):]}
    # track split
    tids = tl.index.values; labs = tl.values
    try:
        trt, tet = train_test_split(tids, test_size=0.2, random_state=SEED, stratify=labs)
        summary['track_split_stratified'] = True
    except ValueError:
        trt, tet = train_test_split(tids, test_size=0.2, random_state=SEED)
        summary['track_split_stratified'] = False
    r1, te1 = run_split(df, set(trt), set(tet), feats_hull, feats_full)
    summary['split_by_track'] = r1
    # time split
    cut = int(0.8 * Y['nframes'])
    fr = df.groupby('tid').frame.agg(['min', 'max'])
    tr_t = set(fr.index[fr['max'] < cut]); te_t = set(fr.index[fr['min'] >= cut])
    summary['time_split'] = {'cut_frame': cut, 'tracks_crossing_dropped': int(len(fr) - len(tr_t) - len(te_t))}
    if tr_t and te_t:
        r2, te2 = run_split(df, tr_t, te_t, feats_hull, feats_full)
        summary['time_split'].update(r2)
    summary['runtime'] = timing
    out = df.copy()
    out['split_track'] = np.where(out.tid.isin(set(tet)), 'test', 'train')
    out = out.merge(te1[['frame', 'tid', 'x1'] + [c for c in te1.columns if c.startswith('pred_')]], on=['frame', 'tid', 'x1'], how='left')
    out.drop(columns=[c for c in out.columns if c.startswith('yolo_') and c != 'yolo_conf']).to_csv(OUT / 'per_detection.csv', index=False)
    json.dump(summary, open(OUT / 'summary.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(json.dumps(summary, indent=1, default=str)[:6000])


if __name__ == '__main__':
    main()
