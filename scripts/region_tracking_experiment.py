# SPDX-License-Identifier: AGPL-3.0-or-later
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Copyright (C) 2026 nhóm sinh viên trên. Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và README.
"""Gộp mảnh có làm giảm số lần đổi ID khi theo vết bằng IoU của vùng không? (Bảng số lần đổi ID)

1. YOLO11-l-seg + ByteTrack chạy trên video. ByteTrack ghép xe theo hộp nên ID của nó không phụ
   thuộc vào mặt nạ hay bao; ID này là MỐC cho biết các phát hiện nào là cùng một xe (xe mốc).
2. Từ mỗi mặt nạ dựng hai vùng: mặt nạ gốc (mọi mảnh) và bao lồi trực giao (O-Quickhull) dựng từ
   điểm biên ngoài của mọi mảnh.
3. Một bộ theo vết đơn giản chạy riêng cho mỗi loại vùng: ở mỗi khung, ghép vùng mới với các vết
   đang theo bằng thuật toán Hungary trên IoU; IoU >= ngưỡng (0,3) thì giữ ID, không thì cấp ID mới.
4. Đổi ID: một xe mốc nhận hai ID khác nhau ở hai lần xuất hiện liên tiếp. Đếm riêng cho xe có mặt
   nạ phân mảnh ở ít nhất một khung (mảnh lớn thứ hai >= 10% diện tích) và xe không phân mảnh.

    python scripts/region_tracking_experiment.py --input videos/video1.mp4 --output-dir outputs/region-tracking

--dump REF:FIRST:LAST lưu ảnh, hai vùng và ID của xe mốc REF ở các khung FIRST..LAST vào dump.npz
(dùng cho make_region_tracking_figure.py) rồi dừng.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vehicle_pipeline.device import resolve_device  # noqa: E402
from vehicle_pipeline.hull_common import compute_hull  # noqa: E402

VEHICLES = {'car', 'truck', 'bus', 'motorcycle'}
REGIONS = ('mask', 'hull')


def hull_of(mask):
    """Bao lồi trực giao dựng từ điểm biên ngoài của mọi mảnh, chứa cả mặt nạ."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = np.vstack([c.reshape(-1, 2) for c in contours])
    hull = np.zeros(mask.shape, np.uint8)
    if len(np.unique(points, axis=0)) >= 3:
        cv2.fillPoly(hull, [compute_hull(points, 'oquickhull').reshape(-1, 1, 2).astype(np.int32)], 1)
    return hull.astype(bool) | mask


def is_fragmented(mask, min_fragment):
    """Mặt nạ phân mảnh: mảnh lớn thứ hai (lân cận 8) chiếm ít nhất min_fragment diện tích."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    areas = sorted(stats[1:, cv2.CC_STAT_AREA], reverse=True)
    return len(areas) >= 2 and areas[1] >= min_fragment * sum(areas)


def box_of(region):
    ys, xs = np.nonzero(region)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def iou(a, box_a, b, box_b):
    """IoU của hai vùng (ảnh bool cùng kích thước), chỉ tính trong hộp hợp của hai vùng."""
    if box_a[0] >= box_b[2] or box_b[0] >= box_a[2] or box_a[1] >= box_b[3] or box_b[1] >= box_a[3]:
        return 0.0
    x0, y0 = min(box_a[0], box_b[0]), min(box_a[1], box_b[1])
    x1, y1 = max(box_a[2], box_b[2]), max(box_a[3], box_b[3])
    a, b = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
    return float((a & b).sum() / (a | b).sum())


class RegionTracker:
    """Ghép vùng mới với vết đang theo bằng Hungary trên IoU; IoU < ngưỡng thì cấp ID mới."""

    def __init__(self, threshold, max_age):
        self.threshold, self.max_age = threshold, max_age
        self.tracks = {}  # id -> (vùng, hộp, khung cuối cùng thấy)
        self.next_id = 1

    def update(self, frame, regions):
        live = [t for t, v in self.tracks.items() if frame - v[2] <= self.max_age]
        boxes = [box_of(r) for r in regions]
        score = np.array([[iou(self.tracks[t][0], self.tracks[t][1], r, b) for r, b in zip(regions, boxes)]
                          for t in live]).reshape(len(live), len(regions))
        ids = [None] * len(regions)
        if live and regions:
            for i, j in zip(*linear_sum_assignment(-score)):
                if score[i, j] >= self.threshold:
                    ids[j] = live[i]
        for j, r in enumerate(regions):
            if ids[j] is None:
                ids[j] = self.next_id
                self.next_id += 1
            self.tracks[ids[j]] = (r, boxes[j], frame)
        return ids


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input', type=Path, default=ROOT / 'videos' / 'video1.mp4')
    p.add_argument('--model', type=Path, default=ROOT / 'weights' / 'yolo-large' / 'yolo11l-seg.pt')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'outputs' / 'region-tracking')
    p.add_argument('--device', default='auto')
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--imgsz', type=int, default=960)
    p.add_argument('--threshold', type=float, default=0.3, help='Ngưỡng IoU để giữ ID')
    p.add_argument('--max-age', type=int, default=30, help='Số khung giữ vết khi mất (như ByteTrack)')
    p.add_argument('--min-fragment', type=float, default=0.10)
    p.add_argument('--dump', default='', help='REF:FIRST:LAST lưu dữ liệu vẽ hình của một xe mốc rồi dừng')
    args = p.parse_args()
    dump_ref, dump_first, dump_last = map(int, args.dump.split(':')) if args.dump else (None, -1, -1)
    dump = {}

    from ultralytics import YOLO
    model = YOLO(str(args.model))
    classes = [i for i, n in model.names.items() if n in VEHICLES]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trackers = {k: RegionTracker(args.threshold, args.max_age) for k in REGIONS}
    history = defaultdict(list)  # xe mốc -> [(phân mảnh?, {loại vùng: ID}), ...] theo thứ tự khung

    results = model.track(source=str(args.input), classes=classes, conf=args.conf, imgsz=args.imgsz,
                          device=resolve_device(args.device), tracker='bytetrack.yaml', stream=True,
                          retina_masks=True, verbose=False)
    try:
        for frame, r in enumerate(results):
            dets = []  # (xe mốc, phân mảnh?, {loại vùng: vùng})
            if r.boxes is not None and r.boxes.is_track and r.masks is not None:
                for ref, mask in zip(r.boxes.id.int().cpu().tolist(), r.masks.data.cpu().numpy() > 0.5):
                    if mask.any():
                        dets.append((ref, is_fragmented(mask, args.min_fragment),
                                     {'mask': mask, 'hull': hull_of(mask)}))
            ids = {k: trackers[k].update(frame, [d[2][k] for d in dets]) for k in REGIONS}
            for j, (ref, fragmented, reg) in enumerate(dets):
                history[ref].append((fragmented, {k: ids[k][j] for k in REGIONS}))
                if ref == dump_ref and dump_first <= frame <= dump_last:
                    dump[f'image_{frame}'] = r.orig_img
                    for k in REGIONS:
                        dump[f'{k}_{frame}'], dump[f'{k}_id_{frame}'] = reg[k], ids[k][j]
            if dump_ref is not None and frame >= dump_last:
                np.savez_compressed(args.output_dir / 'dump.npz', ref=dump_ref, **dump)
                print(f'Saved {args.output_dir / "dump.npz"}')
                return
            if frame % 100 == 0:
                print(f'frame {frame}: {len(history)} xe mốc', flush=True)
    finally:
        results.close()

    # Bảng: theo nhóm xe, số xe, số lần đổi ID và số xe bị đổi ID ít nhất một lần.
    table = {}
    for group in ('fragmented', 'not_fragmented'):
        refs = [h for h in history.values() if any(f for f, _ in h) == (group == 'fragmented')]
        row = {'vehicles': len(refs)}
        for k in REGIONS:
            switches = [sum(a[k] != b[k] for (_, a), (_, b) in zip(h, h[1:])) for h in refs]
            row[k] = {'id_switches': int(sum(switches)), 'vehicles_with_switch': sum(s > 0 for s in switches)}
        table[group] = row
    out = {'video': args.input.name, 'model': args.model.name,
           'settings': {'conf': args.conf, 'imgsz': args.imgsz, 'threshold': args.threshold,
                        'max_age': args.max_age, 'min_fragment': args.min_fragment},
           'reference_vehicles': len(history), 'table': table}
    (args.output_dir / 'summary.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'{"Nhóm xe":16s} {"Số xe":>6s} {"Mặt nạ gốc":>12s} {"Bao đã gộp":>12s}')
    for group, row in table.items():
        cells = [f'{row[k]["id_switches"]} / {row[k]["vehicles_with_switch"]}' for k in REGIONS]
        print(f'{group:16s} {row["vehicles"]:6d} {cells[0]:>12s} {cells[1]:>12s}')


if __name__ == '__main__':
    main()
