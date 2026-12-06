# SPDX-License-Identifier: AGPL-3.0-or-later
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Copyright (C) 2026 nhóm sinh viên trên. Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và README.
"""Tách/gộp khi bounding box của hai xe đè nhau: box so với O_beta-hull (tiêu chí 1-4).

Phần A (nhãn chuẩn, không dùng YOLO): mỗi polygon nhãn là một xe thật, nên mọi cặp nhãn
là hai xe khác nhau một cách độc lập với box/hull.
  - U(P) ước lượng bằng cách quét beta, kiểm cờ 'unique' (O_beta H(P) liên thông).
  - rho_B  : tỉ lệ cặp xe gần nhau có box đè nhau.
  - rho_H  : tỉ lệ cặp xe gần nhau có O_beta H(P1 u P2) liên thông (hai bao dính nhau).
  - tau_H  : tỉ lệ xe mà O_beta H(P_i) không liên thông (tự tách nhầm một xe).
Phần B (YOLO11-l, tiêu chí 4): ghép dự đoán với nhãn (IoU mặt nạ >= 0.5, một-đối-một);
với mỗi cặp dự đoán gần nhau, quyết định "gộp" của box (box đè nhau) và của hull
(bao gộp liên thông) được so với sự thật (hai nhãn khác nhau -> phải tách); đồng thời
đếm số xe mỗi ảnh sau khi gộp, so với số xe thật.
"""
import argparse
import csv
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
from prepare_vietnam_segmentation import load_polygons, names_from_yaml
from vehicle_pipeline.obeta_graham import graham_hull
from vehicle_pipeline.vehicle_benchmark import CLASSES

EXACT = {90: (0, 1), 45: (1, 1), 135: (-1, 1)}


def beta_arg(deg):
    return EXACT.get(int(deg), math.radians(deg)) if float(deg).is_integer() else math.radians(deg)


def connected(points, deg):
    """O_beta H(P) liên thông? Điểm ảnh (y hướng xuống) được lật sang y hướng lên như hull_common."""
    p = np.unique(np.asarray(points, np.int64).reshape(-1, 2), axis=0) * np.array([1, -1])
    if len(p) < 2:
        return True
    return bool(graham_hull(p, beta_arg(deg))['unique'])


def hull_mask(points, deg, shape):
    """Bao riêng của một xe, tô thành vùng pixel (beta=90 dùng O-Quickhull, khác dùng O_beta)."""
    from vehicle_pipeline.hull_common import compute_hull
    poly = compute_hull(points, 'oquickhull') if deg == 90 else compute_hull(points, 'obeta', deg)
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.asarray(poly, np.int32).reshape(-1, 1, 2)], 1)
    return m


def hulls_overlap(o1, o2, deg):
    key = f'hull{deg}'
    for o in (o1, o2):
        if key not in o:
            o[key] = hull_mask(o['points'], deg, o['mask'].shape)
    return bool((o1[key] & o2[key]).any())


def contour_points(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return np.vstack([c.reshape(-1, 2) for c in cs]) if cs else np.empty((0, 2), int)


def box_of(points):
    x, y, w, h = cv2.boundingRect(points.astype(np.int32))
    return x, y, x + w - 1, y + h - 1


def boxes_overlap(a, b):
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def close_pairs(objs, gap):
    """Cặp xe có khoảng cách mặt nạ <= gap pixel (tiêu chí độc lập với box/hull)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1))
    grown = [cv2.dilate(o['mask'], kernel) for o in objs]
    out = []
    for i, j in combinations(range(len(objs)), 2):
        if boxes_overlap(box_of_pad(objs[i]['box'], gap), objs[j]['box']) and (grown[i] & objs[j]['mask']).any():
            touching = bool((objs[i]['mask'] & objs[j]['mask']).any())
            out.append((i, j, touching))
    return out


def box_of_pad(b, g):
    return b[0] - g, b[1] - g, b[2] + g, b[3] + g


def load_gt(dataset):
    names = names_from_yaml(dataset / 'dataset.yaml')
    manifest = list(csv.DictReader((dataset / 'manifest.csv').open(encoding='utf-8')))
    images = []
    for item in manifest:
        image = cv2.imread(str(dataset / item['image_path']))
        h, w = image.shape[:2]
        objs = []
        for t in load_polygons(dataset / item['label_path'], names, (h, w)):
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, [t['pixels'].reshape(-1, 1, 2)], 1)
            pts = contour_points(mask)
            if len(pts) < 3:
                continue
            objs.append(dict(mask=mask, points=pts, box=box_of(pts), cls=CLASSES[t['class_id']]))
        images.append(dict(item=item, image=image, objs=objs))
    return images


def part_a(images, betas, gap):
    vehicles = [o for im in images for o in im['objs']]
    # U(P_i) trên lưới beta và giao của chúng
    table = np.array([[connected(o['points'], b) for b in betas] for o in vehicles])
    all_ok = table.all(axis=0)
    per_beta_tau = 1 - table.mean(axis=0)
    pairs = [(im, i, j, touch) for im in images for i, j, touch in close_pairs(im['objs'], gap)]
    rho_b = np.mean([boxes_overlap(im['objs'][i]['box'], im['objs'][j]['box']) for im, i, j, _ in pairs])
    result = dict(vehicles=len(vehicles), close_pairs=len(pairs),
                  close_pairs_touching=int(sum(t for *_, t in pairs)),
                  gap_px=gap, rho_B=float(rho_b),
                  beta_grid_deg=list(map(float, betas)),
                  beta_in_all_U=[float(b) for b, ok in zip(betas, all_ok) if ok],
                  per_beta={})
    for k, b in enumerate(betas):
        if b not in (45, 90, 135) and not all_ok[k]:
            continue
        dist = [(im, i, j, t) for im, i, j, t in pairs]
        glued = [connected(np.vstack([im['objs'][i]['points'], im['objs'][j]['points']]), b)
                 for im, i, j, t in dist]
        sep = [(g, t) for g, t in zip(glued, [t for *_, t in dist]) if not t]
        overl = [hulls_overlap(im['objs'][i], im['objs'][j], b) for im, i, j, t in dist]
        result['per_beta'][f'{b:g}'] = dict(
            tau_H=float(per_beta_tau[k]),
            rho_H_pairwise=float(np.mean(overl)),
            rho_H_pairwise_not_touching=float(np.mean([o for o, (*_, t) in zip(overl, dist) if not t])),
            rho_H=float(np.mean(glued)),
            rho_H_not_touching=float(np.mean([g for g, _ in sep])) if sep else None,
            rho_B_not_touching=float(np.mean([boxes_overlap(im['objs'][i]['box'], im['objs'][j]['box'])
                                              for im, i, j, t in dist if not t])) if sep else None)
    return result


def part_b(images, betas, gap, device, conf):
    from ultralytics import YOLO
    from vehicle_pipeline.device import resolve_device
    model = YOLO(str(ROOT / 'weights/yolo-large/yolo11l-seg.pt'))
    names = {i: n.lower() for i, n in model.names.items()}
    classes = [i for i, n in names.items() if n in CLASSES]
    device = resolve_device(device)
    keys = ['yolo_box', 'box'] + [f'{r}_{b:g}' for b in betas for r in ('hull', 'pair')]
    # Sự thật độc lập với hộp/bao, lấy từ nhãn: 'distinct' = hai dự đoán ghép với hai nhãn khác nhau
    # (phải tách); 'same' = dự đoán thừa trùng nhãn đã ghép của dự đoán kia (phải gộp).
    score = {k: {'distinct': [], 'same': [], 'distinct_box_overlap': [], 'distinct_yolo_box_overlap': []} for k in keys}
    counts = {'gt': [], 'yolo': [], **{k: [] for k in keys}}
    for im in images:
        r = model.predict(im['image'], classes=classes, conf=conf, imgsz=960, retina_masks=True,
                          device=device, verbose=False)[0]
        preds = []
        if r.masks is not None:
            xyxy = r.boxes.xyxy.cpu().numpy()
            for m, b in zip((r.masks.data.cpu().numpy() > .5).astype(np.uint8), xyxy):
                pts = contour_points(m)
                if len(pts) >= 3:
                    preds.append(dict(mask=m, points=pts, box=box_of(pts), yolo_box=tuple(b)))
        ious = np.zeros((len(preds), len(im['objs'])))
        for a, p in enumerate(preds):
            for g, t in enumerate(im['objs']):
                inter = int((p['mask'] & t['mask']).sum())
                if inter:
                    ious[a, g] = inter / int((p['mask'] | t['mask']).sum())
        match, used = {}, set()          # ghép một-đối-một theo IoU mặt nạ >= 0.5
        for a, g in sorted(zip(*np.nonzero(ious >= .5)), key=lambda ag: -ious[ag]):
            if a not in match and g not in used:
                match[a] = g; used.add(g)
        best = {a: int(ious[a].argmax()) for a in range(len(preds)) if len(im['objs']) and ious[a].max() >= .5}

        def truth(i, j):
            if i in match and j in match:
                return 'distinct'
            for x, y in ((i, j), (j, i)):
                if x in match and y not in match and best.get(y) == match[x]:
                    return 'same'
            return None

        pairs = close_pairs(preds, gap)
        merge = {k: [] for k in keys}
        for i, j, _ in pairs:
            rule = {'yolo_box': boxes_overlap(preds[i]['yolo_box'], preds[j]['yolo_box']),
                    'box': boxes_overlap(preds[i]['box'], preds[j]['box'])}
            union = np.vstack([preds[i]['points'], preds[j]['points']])
            rule.update({f'hull_{b:g}': connected(union, b) for b in betas})
            rule.update({f'pair_{b:g}': hulls_overlap(preds[i], preds[j], b) for b in betas})
            t = truth(i, j)
            for k, v in rule.items():
                merge[k].append((i, j, v))
                if t == 'distinct':
                    score[k]['distinct'].append(not v)
                    if rule['box']:
                        score[k]['distinct_box_overlap'].append(not v)
                    if rule['yolo_box']:
                        score[k]['distinct_yolo_box_overlap'].append(not v)
                elif t == 'same':
                    score[k]['same'].append(v)
        counts['gt'].append(len(im['objs'])); counts['yolo'].append(len(preds))
        for k, lst in merge.items():
            parent = list(range(len(preds)))
            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]; x = parent[x]
                return x
            for i, j, v in lst:
                if v:
                    parent[find(i)] = find(j)
            counts[k].append(len({find(x) for x in range(len(preds))}))
    gt = np.array(counts['gt'])
    mean = lambda v: float(np.mean(v)) if v else None
    return dict(
        protocol='YOLO11-l, conf>=%.2f, imgsz=960; ghép IoU mặt nạ >= 0.5 một-đối-một; cặp gần nhau: khoảng cách '
                 'mặt nạ <= %d px. Quy tắc "dính": yolo_box = hộp YOLO giao nhau; box = hộp dựng từ contour giao nhau; '
                 'hull_ = O_beta H(P1 u P2) liên thông; pair_ = bao riêng của hai xe giao nhau. '
                 'distinct: phải tách; same: dự đoán thừa trùng một xe, phải gộp.' % (conf, gap),
        pairs={t: len(score['box'][t]) for t in ('distinct', 'same', 'distinct_box_overlap', 'distinct_yolo_box_overlap')},
        correct_rate={k: {t: mean(v) for t, v in d.items()} for k, d in score.items()},
        count_mae={k: float(np.mean(np.abs(np.array(v) - gt))) for k, v in counts.items() if k != 'gt'},
        count_exact_rate={k: float(np.mean(np.array(v) == gt)) for k, v in counts.items() if k != 'gt'})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, default=ROOT / 'datasets/vietnam-seg-review-100')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'results/split-merge')
    p.add_argument('--gap', type=int, default=10, help='Hai xe "gần nhau" khi mặt nạ cách nhau <= gap pixel')
    p.add_argument('--beta-step', type=int, default=5)
    p.add_argument('--device', default='auto')
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--skip-yolo', action='store_true')
    args = p.parse_args()
    betas = sorted(set(range(args.beta_step, 180, args.beta_step)) | {45, 90, 135})
    images = load_gt(args.dataset)
    result = dict(part_a=part_a(images, betas, args.gap))
    print(json.dumps(result['part_a'], indent=1, ensure_ascii=False), flush=True)
    if not args.skip_yolo:
        result['part_b'] = part_b(images, [90, 45], args.gap, args.device, args.conf)
        print(json.dumps(result['part_b'], indent=1, ensure_ascii=False))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'summary.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
