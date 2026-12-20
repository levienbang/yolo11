#!/usr/bin/env python3
"""Thử chia lưới mịn hơn (4x4, 8x8, 16x16) cho đặc trưng phủ của bao, cùng cách chia 80/20 theo thời lượng
và cùng random forest (300 cây, độ sâu 8) như render_test_confidence_video.py."""
import json, pickle, sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]
from vehicle_pipeline.hull_common import compute_hull

RES = ROOT / 'results/video-classification'
G = 64
GRIDS = [4, 8, 16]
CLASSES = ['car', 'truck', 'bus', 'motorcycle']


def canvas_of(r):
    x1, y1, x2, y2 = r['box']
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    hull = compute_hull(np.asarray(r['pts'], np.int32), 'oquickhull').reshape(-1, 2).astype(float)
    nh = np.c_[(hull[:, 0] - x1) / bw, (hull[:, 1] - y1) / bh] * G
    c = np.zeros((G, G), np.uint8)
    cv2.fillPoly(c, [np.rint(nh).astype(np.int32).reshape(-1, 1, 2)], 1)
    return c


def main():
    s = json.load(open(RES / 'summary.json'))
    df = pd.read_csv(RES / 'per_detection.csv')
    base = [f for f in s['features_hull_only'] if f not in ('concavity', 'iou_hull_box')
            and not f.startswith(('quad_', 'grid_'))]
    cut = int(round(s['frames'] * 0.8))
    span = df.groupby('tid').frame.agg(['min', 'max'])
    df = df[~df.tid.isin(span[(span['min'] < cut) & (span['max'] >= cut)].index)].reset_index(drop=True)
    rows = {(r['frame'], r['tid']): r for r in pickle.load(open(RES / 'cache_yolo.pkl', 'rb'))['rows']}
    canv = np.stack([canvas_of(rows[(f, t)]) for f, t in zip(df.frame, df.tid)])
    tr, te = (df.frame < cut).values, (df.frame >= cut).values
    y = df.label.values
    ok_y = df.ycls.values[te] == y[te]
    print(f'train {tr.sum()}, test {te.sum()}; YOLO acc {ok_y.mean():.3f}')
    out = []
    for k in GRIDS:
        g = canv.reshape(len(df), k, G // k, k, G // k).mean((2, 4)).reshape(len(df), -1)
        X = np.c_[df[base].values, g]
        m = RandomForestClassifier(300, max_depth=8, min_samples_leaf=2, class_weight='balanced',
                                   random_state=0, n_jobs=-1).fit(X[tr], y[tr])
        P = m.predict_proba(X[te]); pred = m.classes_[P.argmax(1)]; conf = P.max(1)
        ok = pred == y[te]
        cm = confusion_matrix(y[te], pred, labels=CLASSES)
        print(f'\nlưới {k}x{k}: {X.shape[1]} đặc trưng, acc {ok.mean():.3f}, sai {(~ok).sum()}, '
              f'conf đúng {conf[ok].mean():.2f} sai {conf[~ok].mean():.2f}')
        print(pd.DataFrame(cm, index=CLASSES, columns=CLASSES))
        out.append({'grid': k, 'n_features': X.shape[1], 'acc': ok.mean(), 'n_wrong': int((~ok).sum()),
                    'conf_correct': conf[ok].mean(), 'conf_wrong': conf[~ok].mean(),
                    **{f'cm_{a}_{b}': int(cm[i, j]) for i, a in enumerate(CLASSES) for j, b in enumerate(CLASSES)}})
    pd.DataFrame(out).to_csv(RES / 'grid_resolution.csv', index=False)


if __name__ == '__main__':
    main()
