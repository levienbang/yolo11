#!/usr/bin/env python3
"""Video test 20% cuối: so độ tin cậy YOLO với độ tin cậy ML (đặc trưng bao lồi trực giao).

ML (RandomForest, 24 đặc trưng từ hộp YOLO + bao O-Quickhull) train trên 80% khung đầu,
dự đoán trên 20% khung cuối. Mỗi xe hiển thị: lớp + conf của YOLO và lớp + conf của ML.
Nhãn đáp án (RT-DETR, theo xe) dùng để tô màu đúng/sai. Đầu vào: kết quả đã lưu của
scripts/video_hull_classification.py (cache_yolo.pkl, per_detection.csv, summary.json).
"""
import json, pickle
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import sys
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]
from vehicle_pipeline.hull_common import compute_hull

RES = ROOT / 'results/video-classification'
VIDEO = ROOT / 'videos/traffic-night.mp4'
CUT = 0.8
MAX_DEPTH = 8  # chọn theo đường loss validation (rf_depth_curve.py): loss gần như đi ngang sau độ sâu 8
GREEN, RED, WHITE = (60, 220, 60), (60, 60, 240), (255, 255, 255)
SHORT = {'car': 'oto', 'truck': 'xe tai', 'bus': 'xe buyt', 'motorcycle': 'xe may'}


def main():
    s = json.load(open(RES / 'summary.json'))
    df = pd.read_csv(RES / 'per_detection.csv')
    feats = [f for f in s['features_hull_only'] if f not in ('concavity', 'iou_hull_box') and not f.startswith('quad_')]
    cut = int(round(s['frames'] * CUT))
    span = df.groupby('tid').frame.agg(['min', 'max'])
    cross = span[(span['min'] < cut) & (span['max'] >= cut)].index
    d = df[~df.tid.isin(cross)]
    tr, te = d[d.frame < cut], d[d.frame >= cut].copy()
    m = RandomForestClassifier(300, max_depth=MAX_DEPTH, class_weight='balanced', random_state=0, n_jobs=-1, min_samples_leaf=2)
    m.fit(tr[feats], tr.label)
    P = m.predict_proba(te[feats])
    te['ml_cls'], te['ml_conf'] = m.classes_[P.argmax(1)], P.max(1)
    te[['frame', 'tid', 'label', 'ycls', 'conf', 'ml_cls', 'ml_conf']].to_csv(RES / 'test_last20_confidence.csv', index=False)

    pts = {(r['frame'], r['tid']): r['pts'] for r in pickle.load(open(RES / 'cache_yolo.pkl', 'rb'))['rows'] if r['frame'] >= cut}
    byframe = {f: g for f, g in te.groupby('frame')}
    cap = cv2.VideoCapture(str(VIDEO))
    fps, W, H = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
    cap.set(cv2.CAP_PROP_POS_FRAMES, cut)
    out = cv2.VideoWriter(str(RES / 'test_last20_confidence.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    font = cv2.FONT_HERSHEY_SIMPLEX
    fi = cut
    while True:
        ok, img = cap.read()
        if not ok:
            break
        for _, r in byframe.get(fi, pd.DataFrame()).iterrows():
            p = pts.get((fi, r.tid))
            if p is not None:
                hull = compute_hull(np.asarray(p, np.int32), 'oquickhull').reshape(-1, 1, 2).astype(np.int32)
                cv2.polylines(img, [hull], True, WHITE, 1)
            x1, y1 = int(r.x1), int(r.y1)
            lines = [(f'#{r.tid} dap an: {SHORT[r.label]}', WHITE),
                     (f'YOLO {SHORT[r.ycls]} {r.conf:.2f}', GREEN if r.ycls == r.label else RED),
                     (f'ML   {SHORT[r.ml_cls]} {r.ml_conf:.2f}', GREEN if r.ml_cls == r.label else RED)]
            for k, (t, c) in enumerate(lines):
                y = max(14, y1 - 6 - 15 * (len(lines) - 1 - k))
                cv2.putText(img, t, (x1, y), font, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, t, (x1, y), font, 0.45, c, 1, cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (W, 26), (0, 0, 0), -1)
        cv2.putText(img, f'Test 20% cuoi - khung {fi}/{s["frames"] - 1}   xanh = dung, do = sai (so voi dap an RT-DETR)',
                    (8, 18), font, 0.55, WHITE, 1, cv2.LINE_AA)
        out.write(img)
        fi += 1
    out.release()
    ok_y, ok_m = (te.ycls == te.label), (te.ml_cls == te.label)
    print(f'khung {cut}-{fi - 1}, {len(te)} luot, {te.tid.nunique()} xe')
    print(f'YOLO acc {ok_y.mean():.3f} conf dung {te.conf[ok_y].mean():.2f} sai {te.conf[~ok_y].mean():.2f}')
    print(f'ML   acc {ok_m.mean():.3f} conf dung {te.ml_conf[ok_m].mean():.2f} sai {te.ml_conf[~ok_m].mean():.2f}')


if __name__ == '__main__':
    main()
