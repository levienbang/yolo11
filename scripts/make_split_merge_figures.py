# SPDX-License-Identifier: AGPL-3.0-or-later
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Copyright (C) 2026 nhóm sinh viên trên. Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và README.
"""Hình cho báo cáo: cặp xe gần nhau (nhãn chuẩn) mà box đè nhau nhưng bao riêng tách rời,
và một xe mà O_beta-hull với beta = 45 độ bị đứt (lỗi tự tách)."""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
from split_merge_experiment import (load_gt, close_pairs, boxes_overlap, hulls_overlap, connected)
from vehicle_pipeline.hull_common import compute_hull

BOX, HULL = (0, 0, 255), (255, 160, 0)


def crop_pair(image, objs, idx, pad=12):
    xs = [objs[k]['box'] for k in idx]
    x0, y0 = max(0, min(b[0] for b in xs) - pad), max(0, min(b[1] for b in xs) - pad)
    x1, y1 = min(image.shape[1], max(b[2] for b in xs) + pad), min(image.shape[0], max(b[3] for b in xs) + pad)
    return x0, y0, x1, y1


def panel(image, objs, idx, mode, deg=90):
    x0, y0, x1, y1 = crop_pair(image, objs, idx)
    out = image[y0:y1, x0:x1].copy()
    for k in idx:
        o = objs[k]
        if mode == 'box':
            b = o['box']
            cv2.rectangle(out, (b[0] - x0, b[1] - y0), (b[2] - x0, b[3] - y0), BOX, 2)
        else:
            poly = compute_hull(o['points'], 'oquickhull') if deg == 90 else compute_hull(o['points'], 'obeta', deg)
            cv2.polylines(out, [(np.asarray(poly, np.int32) - [x0, y0]).reshape(-1, 1, 2)], True, HULL, 2)
    return out


def fit(img, h=260):
    s = h / img.shape[0]
    return cv2.resize(img, (max(1, int(img.shape[1] * s)), h), interpolation=cv2.INTER_AREA)


def label(img, text):
    out = cv2.copyMakeBorder(img, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(out, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=ROOT / 'datasets/vietnam-seg-review-100')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'report/overleaf/figs')
    p.add_argument('--gap', type=int, default=10)
    p.add_argument('--examples', type=int, default=3)
    args = p.parse_args()
    images = load_gt(args.dataset)
    found = []
    for im in images:
        for i, j, touching in close_pairs(im['objs'], args.gap):
            a, b = im['objs'][i], im['objs'][j]
            if touching or not boxes_overlap(a['box'], b['box']) or hulls_overlap(a, b, 90):
                continue
            # ưu tiên cặp mà phần box đè nhau lớn
            ox = min(a['box'][2], b['box'][2]) - max(a['box'][0], b['box'][0])
            oy = min(a['box'][3], b['box'][3]) - max(a['box'][1], b['box'][1])
            found.append((ox * oy, im, (i, j)))
    found.sort(key=lambda t: -t[0])
    rows = []
    for _, im, idx in found[:args.examples]:
        left = label(fit(panel(im['image'], im['objs'], idx, 'box')), 'Bounding box: de nhau')
        right = label(fit(panel(im['image'], im['objs'], idx, 'hull')), 'Bao truc giao: tach roi')
        gap = np.full((left.shape[0], 10, 3), 255, np.uint8)
        rows.append(np.hstack([left, gap, right]))
    width = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 10, 0, width - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output_dir / 'split_merge_examples.png'), np.vstack(rows))

    # Lỗi tự tách: xe lớn nhất có O_beta H(P) không liên thông ở beta = 45 (liên thông ở 90).
    # Tô đúng tập O_beta H(P) theo Mệnh đề 4.2 (staircase_membership) để thấy các mảnh rời.
    from vehicle_pipeline.obeta_graham import graham_hull, beta_coords, staircase_membership
    bad = [(o['box'][2] - o['box'][0]) * (o['box'][3] - o['box'][1]) for im in images for o in im['objs']
           if not connected(o['points'], 45)]
    target = max(bad)
    for im in images:
        for o in im['objs']:
            if (o['box'][2] - o['box'][0]) * (o['box'][3] - o['box'][1]) == target and not connected(o['points'], 45):
                x0, y0, x1, y1 = o['box']
                ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
                tiles = []
                for deg, beta, title in ((90, (0, 1), 'beta = 90: 1 manh'), (45, (1, 1), 'beta = 45: dut thanh nhieu manh')):
                    pts = np.unique(o['points'], axis=0) * np.array([1, -1])
                    res = graham_hull(pts, beta)
                    grid = beta_coords(np.stack([xs.ravel(), -ys.ravel()], 1).astype(np.int64), beta)
                    inside = staircase_membership(res, grid[:, 0], grid[:, 1]).reshape(xs.shape)
                    crop = im['image'][y0:y1 + 1, x0:x1 + 1].copy()
                    crop[inside] = (0.45 * crop[inside] + 0.55 * np.array(HULL)).astype(np.uint8)
                    n = cv2.connectedComponents(inside.astype(np.uint8), connectivity=4)[0] - 1
                    tiles.append(label(fit(crop), f'{title} ({n} manh)'))
                gap = np.full((tiles[0].shape[0], 10, 3), 255, np.uint8)
                cv2.imwrite(str(args.output_dir / 'self_split_example.png'), np.hstack([tiles[0], gap, tiles[1]]))
                print('Hình:', args.output_dir / 'split_merge_examples.png', args.output_dir / 'self_split_example.png')
                return


if __name__ == '__main__':
    main()
