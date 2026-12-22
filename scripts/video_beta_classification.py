# SPDX-License-Identifier: AGPL-3.0-or-later
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Copyright (C) 2026 nhóm sinh viên trên. Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và README.
"""Phân loại xe bằng đặc trưng của beta hull nghiêng 10-15 độ về hai phía của 90 độ.

Giữ nguyên thí nghiệm của bao lồi trực giao (24 đặc trưng, nhãn RT-DETR-x, 80% thời lượng đầu để
huấn luyện, 20% cuối để kiểm tra, random forest 300 cây sâu tối đa 8), chỉ đổi góc của bao:
  - từng góc riêng: 75, 80, 90, 100, 105 độ;
  - trung bình vector đặc trưng của ba góc: (80, 90, 100) và (75, 90, 105).
Góc đo trên màn hình, ngược chiều kim đồng hồ từ trục ngang: 75, 80 nghiêng phải; 100, 105 nghiêng trái.

Hộp, ID và nhãn lấy từ results/video-classification/per_detection.csv. YOLO + ByteTrack chạy lại trên video để
lấy điểm biên, rồi ghép với từng lượt đã lưu theo IoU của hộp (>= 0,5). Nếu có
results/video-classification/cache_yolo.pkl (do video_hull_classification.py tạo, không có trên Git), script
dùng thẳng điểm biên trong đó để ra cùng dữ liệu với các bảng đã có. Kết quả random forest còn phụ thuộc
phiên bản scikit-learn; báo cáo dùng 1.8.0. Đặc trưng 90 độ tính lại được so với
giá trị đã lưu để kiểm tra việc ghép.

    python scripts/video_beta_classification.py --video videos/video1.mp4
"""
import argparse
import csv
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from video_hull_classification import CLASSES, COCO, OUT, ROOT, SEED, features, iou_mat, resolve_device
from vehicle_pipeline.hull_common import obeta_polygon

ANGLES = (75, 80, 90, 100, 105)
CASES = [(a,) for a in ANGLES] + [(80, 90, 100), (75, 90, 105)]
NAMES = ['fill_ratio', 'box_aspect', 'box_logarea', 'diag1', 'diag2', 'diag_ratio', 'n_vertices',
         'mask_pts_over_hull'] + [f'grid_{i:02d}' for i in range(16)]
W, H, FRAMES = 1280, 720, 1647
CUT = round(0.8 * FRAMES)
RF = dict(n_estimators=300, max_depth=8, min_samples_leaf=2, class_weight='balanced', n_jobs=-1)
MIN_BOX_IOU = 0.5


def load_samples():
    """Các lượt phát hiện đã lưu, bỏ những xe xuất hiện ở cả hai đoạn huấn luyện và kiểm tra."""
    with (OUT / 'per_detection.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    span = {}
    for r in rows:
        r['frame'], r['tid'] = int(r['frame']), int(r['tid'])
        r['box'] = [float(r[k]) for k in ('x1', 'y1', 'x2', 'y2')]
        lo, hi = span.get(r['tid'], (r['frame'], r['frame']))
        span[r['tid']] = min(lo, r['frame']), max(hi, r['frame'])
    return [r for r in rows if not span[r['tid']][0] < CUT <= span[r['tid']][1]]


def collect_points(samples, video, device):
    """Chạy YOLO, trả về {(khung, ID): điểm biên}."""
    from scipy.optimize import linear_sum_assignment
    from ultralytics import YOLO
    by_frame = {}
    for r in samples:
        by_frame.setdefault(r['frame'], []).append(r)
    model = YOLO(str(ROOT / 'weights/yolo-large/yolo11l-seg.pt'))
    points, n = {}, 0
    # Hộp đã lưu là hộp sau ByteTrack nên phải chạy lại đúng cấu hình theo vết ban đầu.
    for frame, res in enumerate(model.track(source=str(video), classes=list(COCO), conf=0.25, imgsz=960,
                                            tracker='bytetrack.yaml', persist=True, retina_masks=True,
                                            device=device, stream=True, verbose=False)):
        n += 1
        saved = by_frame.get(frame, [])
        if saved and res.masks is not None:
            iou = iou_mat([r['box'] for r in saved], res.boxes.xyxy.cpu().numpy())
            cls = np.array([COCO[c] for c in res.boxes.cls.int().cpu().tolist()])
            same = np.array([r['ycls'] for r in saved])[:, None] == cls[None]  # ưu tiên cùng lớp YOLO
            for i, j in zip(*linear_sum_assignment(-(iou + 0.1 * same) * (iou >= MIN_BOX_IOU))):
                if iou[i, j] >= MIN_BOX_IOU and len(res.masks.xy[j]) >= 3:
                    points[frame, saved[i]['tid']] = np.asarray(res.masks.xy[j], np.float32)
        if n % 200 == 0:
            print(f'{n} khung, {len(points)} lượt ghép được', flush=True)
    if n != FRAMES:
        raise SystemExit(f'Video có {n} khung, cần đúng video {FRAMES} khung của báo cáo')
    return points


def measure(item):
    """Đặc trưng của một lượt phát hiện ở mọi góc và cờ bao duy nhất."""
    box, pts = item
    vec, unique = [], []
    for a in ANGLES:
        f = features({'box': box, 'pts': pts}, W, H, beta=a)
        vec.append([float(f[n]) for n in NAMES])
        unique.append(bool(obeta_polygon(pts.astype(np.int32), a)[1]['unique']))
    return vec, unique


def main():
    from sklearn.ensemble import RandomForestClassifier
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--video', type=Path, default=ROOT / 'videos/video1.mp4')
    p.add_argument('--device', default='auto')
    p.add_argument('--output', type=Path, default=OUT / 'beta_comparison.json')
    p.add_argument('--seeds', type=int, default=10, help='Số hạt giống để đo dao động của random forest')
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = p.parse_args()

    samples = load_samples()
    cache = OUT / 'cache_beta_points.pkl'
    if (OUT / 'cache_yolo.pkl').exists():
        # Điểm biên gốc của video_hull_classification.py: cùng dữ liệu với các bảng đã có trong báo cáo.
        rows = pickle.loads((OUT / 'cache_yolo.pkl').read_bytes())['rows']
        cache.write_bytes(pickle.dumps({(r['frame'], r['tid']): r['pts'] for r in rows}))
        print('Dùng điểm biên từ cache_yolo.pkl')
    elif not cache.exists():
        pts = collect_points(samples, args.video, resolve_device(args.device))
        cache.write_bytes(pickle.dumps(pts))
    points = pickle.loads(cache.read_bytes())
    total = len(samples)
    samples = [r for r in samples if (r['frame'], r['tid']) in points]
    with ProcessPoolExecutor(args.workers) as ex:
        out = list(ex.map(measure, [(r['box'], points[r['frame'], r['tid']]) for r in samples], chunksize=64))
    X = np.array([o[0] for o in out])            # (lượt, góc, đặc trưng)
    unique = np.array([o[1] for o in out])
    y = np.array([r['label'] for r in samples])
    yolo = np.array([r['ycls'] for r in samples])
    test = np.array([r['frame'] for r in samples]) >= CUT

    saved = np.array([[float(r[n]) for n in NAMES] for r in samples])
    diff = np.abs(X[:, ANGLES.index(90)] - saved)
    check = {'same_rows': int((diff.max(1) < 1e-3).sum()), 'rows': len(samples),
             'fill_ratio_abs_diff_max': float(diff[:, 0].max()), 'fill_ratio_abs_diff_mean': float(diff[:, 0].mean())}

    def fit(data, seed):
        return RandomForestClassifier(**RF, random_state=seed).fit(data[~test], y[~test]).predict(data[test])

    yt = y[test]
    base, cases = None, []
    feats = {c: X[:, [ANGLES.index(a) for a in c]].mean(1) for c in CASES}
    base = fit(feats[(90,)], SEED)
    for c in CASES:
        pred = fit(feats[c], SEED)
        errs = [int((fit(feats[c], s) != yt).sum()) for s in range(args.seeds)]
        cases.append({
            'angles': list(c), 'accuracy': float((pred == yt).mean()), 'errors': int((pred != yt).sum()),
            'recall': {k: float((pred[yt == k] == k).mean()) for k in CLASSES if (yt == k).any()},
            'confusion': [[int(((yt == a) & (pred == b)).sum()) for b in CLASSES] for a in CLASSES],
            'fixed_vs_90': int(((base != yt) & (pred == yt)).sum()),
            'broken_vs_90': int(((base == yt) & (pred != yt)).sum()),
            'errors_by_seed': errs, 'errors_mean': float(np.mean(errs)), 'errors_std': float(np.std(errs, ddof=1))})
        print(c, cases[-1]['errors'], f"{cases[-1]['accuracy']:.4f}", errs, flush=True)
    summary = {
        'video_frames': FRAMES, 'cut_frame': CUT, 'features': NAMES, 'random_forest': {**RF, 'random_state': SEED},
        'samples': {'candidates': total, 'paired': len(samples), 'train': int((~test).sum()), 'test': int(test.sum())},
        'check_90_against_saved': check,
        'unique_share': {str(a): {'all': float(unique[:, i].mean()), 'test': float(unique[test, i].mean())}
                         for i, a in enumerate(ANGLES)},
        'yolo_errors': int((yolo[test] != yt).sum()), 'classes': CLASSES, 'cases': cases}
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ('samples', 'check_90_against_saved', 'unique_share', 'yolo_errors')}, indent=2))


if __name__ == '__main__':
    main()
