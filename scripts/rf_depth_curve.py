#!/usr/bin/env python3
"""Đường loss theo độ sâu cây của random forest (đặc trưng bao, chia 80/20 theo thời lượng video).

Train = 80% thời lượng đầu; validation = kiểm tra chéo 5 phần chia theo xe trong tập train;
test = 20% thời lượng cuối. Log loss trên test bỏ lớp xe buýt (không có trong train, loss vô hạn).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results/video-classification'
s = json.load(open(RES / 'summary.json'))
df = pd.read_csv(RES / 'per_detection.csv')
F = [f for f in s['features_hull_only'] if f not in ('concavity', 'iou_hull_box') and not f.startswith('quad_')]
cut = int(round(s['frames'] * 0.8))
sp = df.groupby('tid').frame.agg(['min', 'max'])
d = df[~df.tid.isin(sp[(sp['min'] < cut) & (sp['max'] >= cut)].index)]
tr, te = d[d.frame < cut], d[d.frame >= cut]
te_nb = te[te.label.isin(tr.label.unique())]          # test without unseen class (bus)
rf = lambda depth: RandomForestClassifier(300, max_depth=depth, min_samples_leaf=2, class_weight='balanced',
                                          random_state=0, n_jobs=-1)


def stats(m, X, y):
    P = m.predict_proba(X); pred = m.classes_[P.argmax(1)]; c = P.max(1); ok = pred == y.values
    return ok.mean(), c[ok].mean(), (c[~ok].mean() if (~ok).any() else np.nan), P


rows = []
for depth in list(range(1, 25)) + [None]:
    vl, va = [], []
    for a, b in GroupKFold(5).split(tr, groups=tr.tid):
        m = rf(depth).fit(tr.iloc[a][F], tr.iloc[a].label)
        P = m.predict_proba(tr.iloc[b][F])
        vl.append(log_loss(tr.iloc[b].label, P, labels=m.classes_))
        va.append((m.classes_[P.argmax(1)] == tr.iloc[b].label.values).mean())
    m = rf(depth).fit(tr[F], tr.label)
    tra, _, _, Ptr = stats(m, tr[F], tr.label)
    tea, tec, tew, _ = stats(m, te[F], te.label)
    Pnb = m.predict_proba(te_nb[F])
    rows.append(dict(depth=depth if depth else 'None', real_depth=max(e.get_depth() for e in m.estimators_),
                     train_loss=log_loss(tr.label, Ptr, labels=m.classes_), val_loss=np.mean(vl),
                     test_loss=log_loss(te_nb.label, Pnb, labels=m.classes_),
                     train_acc=tra, val_acc=np.mean(va), test_acc=tea, conf_correct=tec, conf_wrong=tew))
    print(rows[-1], flush=True)
out = pd.DataFrame(rows)
out.to_csv(RES / 'rf_depth_curve.csv', index=False)
print(out.round(3).to_string(index=False))
