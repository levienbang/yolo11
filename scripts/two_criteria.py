#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Copyright (C) 2026 nhóm sinh viên trên. Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và README.
"""Hai tiêu chí so sánh hộp chữ nhật, bao lồi thường và bao lồi trực giao.

Với mỗi xe có nhãn polygon trong 100 ảnh:
  1. Tô polygon để được mặt nạ gốc M.
  2. Lấy tập điểm biên P của M (đường viền ngoài).
  3. Từ CÙNG tập P dựng ba vùng: hộp chữ nhật, bao lồi thường, bao lồi trực giao (O-Quickhull).

Tiêu chí 1 (từng xe):  nền thừa = (số điểm ảnh trong vùng nhưng ngoài M) / (số điểm ảnh của vùng).
Tiêu chí 2 (từng cặp): xét các cặp xe gần nhau (khoảng cách hai mặt nạ <= g điểm ảnh) mà hai
mặt nạ gốc không chung điểm ảnh nào; đếm số cặp có hai vùng giao nhau.
Chồng lấn trong toàn ảnh (mọi cặp xe cùng ảnh): tỉ lệ điểm ảnh bị >= 2 vùng phủ trên số điểm ảnh
bị >= 1 vùng phủ (cộng dồn 100 ảnh), và số cặp xe có hai vùng giao nhau; mặt nạ gốc làm mốc.

Chạy:  python scripts/two_criteria.py
Kết quả: results/two-criteria/per_vehicle.csv, pairs.csv, summary.json (không ghi đè: nếu thư mục
đã có, ghi sang two-criteria_2, _3, ...).
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
from prepare_vietnam_segmentation import load_polygons          # đọc nhãn polygon
from vehicle_pipeline.hull_common import compute_hull           # O-Quickhull
from vehicle_pipeline.vehicle_benchmark import CLASSES

DATASET = ROOT / 'datasets/vietnam-seg-review-100'
GAPS = [5, 10, 20]               # ngưỡng "gần nhau" (điểm ảnh); 10 là ngưỡng chính
KINDS = ['hop', 'bao_loi', 'bao_truc_giao']
CLASS_VN = {'car': 'Ô tô', 'truck': 'Xe tải', 'bus': 'Xe buýt', 'motorcycle': 'Xe máy'}


def fill(polygon, shape):
    """Tô đa giác lên lưới điểm ảnh, tính cả các điểm nằm trên biên."""
    canvas = np.zeros(shape, np.uint8)
    pts = np.asarray(polygon, np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(canvas, [pts], 1)
    cv2.polylines(canvas, [pts], True, 1, 1)
    return canvas.astype(bool)


def three_regions(mask):
    """Từ mặt nạ M: lấy tập điểm biên P rồi dựng ba vùng từ cùng P."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    P = np.vstack([c.reshape(-1, 2) for c in contours])
    x0, y0 = P.min(axis=0)
    x1, y1 = P.max(axis=0)
    box = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    convex = cv2.convexHull(P).reshape(-1, 2)
    orthogonal = compute_hull(P, 'oquickhull')
    return {'hop': fill(box, mask.shape),
            'bao_loi': fill(convex, mask.shape),
            'bao_truc_giao': fill(orthogonal, mask.shape)}, len(P)


def distance(mask_a, mask_b):
    """Khoảng cách Euclid nhỏ nhất (điểm ảnh) từ một điểm của A tới một điểm của B."""
    to_a = cv2.distanceTransform((~mask_a).astype(np.uint8), cv2.DIST_L2, 5)
    return float(to_a[mask_b].min())


def median(values):
    return round(float(np.median(values)), 2) if len(values) else None


def output_dir():
    base = ROOT / 'results/two-criteria'
    out, k = base, 2
    while out.exists():
        out, k = base.with_name(f'two-criteria_{k}'), k + 1
    out.mkdir(parents=True)
    return out


def main():
    rows = list(csv.DictReader((DATASET / 'manifest.csv').open(encoding='utf-8')))
    names = dict(enumerate(CLASSES))
    vehicles, pairs, overlap = [], [], {}
    for r in rows:
        image = cv2.imread(str(DATASET / r['image_path']))
        shape = image.shape[:2]
        cars = []
        for k, poly in enumerate(load_polygons(DATASET / r['label_path'], names, shape)):
            M = fill(poly['pixels'], shape)
            regions, n_points = three_regions(M)
            assert all((M <= regions[kind]).all() for kind in KINDS)        # mặt nạ nằm trong cả ba vùng
            row = {'image': r['filename'], 'id': k, 'class': CLASSES[poly['class_id']],
                   'mask_px': int(M.sum()), 'boundary_points': n_points}
            for kind in KINDS:                                               # TIÊU CHÍ 1
                area = int(regions[kind].sum())
                row[f'{kind}_px'] = area
                row[f'{kind}_nen_thua_pct'] = round(100 * (area - row['mask_px']) / area, 2)
            vehicles.append(row)
            cars.append((row, M, regions))
        for i in range(len(cars)):                                           # TIÊU CHÍ 2
            for j in range(i + 1, len(cars)):
                (a, Ma, Ra), (b, Mb, Rb) = cars[i], cars[j]
                d = distance(Ma, Mb)
                if d > max(GAPS):
                    continue
                pair = {'image': r['filename'], 'a': a['id'], 'b': b['id'],
                        'class_a': a['class'], 'class_b': b['class'], 'distance': round(d, 2),
                        'masks_touch': bool((Ma & Mb).any())}
                for kind in KINDS:
                    pair[f'{kind}_giao'] = bool((Ra[kind] & Rb[kind]).any())
                pairs.append(pair)
        # CHỒNG LẤN TRONG TOÀN ẢNH: mọi cặp xe cùng ảnh (không lọc khoảng cách)
        for kind in ['mat_na'] + KINDS:
            areas = [M if kind == 'mat_na' else R[kind] for _, M, R in cars]
            if not areas:
                continue
            count = np.sum(areas, axis=0)                                    # số vùng phủ mỗi điểm ảnh
            ov = overlap.setdefault(kind, {'phu_2': 0, 'phu_1': 0, 'cap': 0, 'cap_giao': 0})
            ov['phu_2'] += int((count >= 2).sum())
            ov['phu_1'] += int((count >= 1).sum())
            for i in range(len(areas)):
                for j in range(i + 1, len(areas)):
                    ov['cap'] += 1
                    ov['cap_giao'] += bool((areas[i] & areas[j]).any())

    summary = {'vehicles': len(vehicles), 'criterion1_median_pct': {}, 'criterion1_mean_pct': {},
               'criterion1_hull_less_than_convex': {}, 'criterion2': {}}
    for cls in CLASSES + ['all']:
        sel = [v for v in vehicles if cls in ('all', v['class'])]
        key = CLASS_VN.get(cls, 'Tất cả')
        summary['criterion1_median_pct'][key] = {'n': len(sel), **{
            kind: median([v[f'{kind}_nen_thua_pct'] for v in sel]) for kind in KINDS}}
        summary['criterion1_mean_pct'][key] = {kind: round(float(np.mean([v[f'{kind}_nen_thua_pct'] for v in sel])), 2)
                                               for kind in KINDS}
        summary['criterion1_hull_less_than_convex'][key] = {
            'it_hon': sum(v['bao_truc_giao_px'] < v['bao_loi_px'] for v in sel),
            'bang': sum(v['bao_truc_giao_px'] == v['bao_loi_px'] for v in sel),
            'nhieu_hon': sum(v['bao_truc_giao_px'] > v['bao_loi_px'] for v in sel)}
    for g in GAPS:
        near = [p for p in pairs if p['distance'] <= g]
        apart = [p for p in near if not p['masks_touch']]
        summary['criterion2'][f'g={g}'] = {
            'cap_gan_nhau': len(near), 'cap_mat_na_khong_giao': len(apart),
            **{kind: sum(p[f'{kind}_giao'] for p in apart) for kind in KINDS}}
    summary['overlap_all_pairs'] = {kind: {**v, 'ti_le_diem_anh_chong_lan_pct': round(100 * v['phu_2'] / v['phu_1'], 2),
                                           'ti_le_cap_giao_pct': round(100 * v['cap_giao'] / v['cap'], 1)}
                                    for kind, v in overlap.items()}

    out = output_dir()
    for name, data in (('per_vehicle.csv', vehicles), ('pairs.csv', pairs)):
        with (out / name).open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('Đã ghi vào', out)


if __name__ == '__main__':
    main()
