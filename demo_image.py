# SPDX-License-Identifier: AGPL-3.0-or-later
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Copyright (C) 2026 nhóm sinh viên trên. Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và README.
"""Chạy thử trên ảnh: YOLO11-seg nhận dạng xe, vẽ bao lồi trực giao lên ảnh.

Ví dụ:
    python demo_image.py                                  # 5 ảnh đầu của bộ dữ liệu Việt Nam
    python demo_image.py --input duong/dan/anh.jpg        # một ảnh bất kỳ
    python demo_image.py --input thu_muc_anh --limit 0    # cả thư mục
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from vehicle_pipeline.device import resolve_device
from vehicle_pipeline.hull_common import compute_hull

MODELS = {'large': ROOT / 'weights/yolo-large/yolo11l-seg.pt',
          'nano': ROOT / 'weights/yolo-nano/yolo11n-seg.pt'}
COLORS = {'car': (255, 255, 0), 'truck': (0, 255, 255), 'bus': (0, 0, 255),
          'motorcycle': (255, 255, 255)}
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')  # console Windows (cp1252) không in được chữ có dấu
    p = argparse.ArgumentParser(description='Draw YOLO11-seg vehicles with their connected orthogonal hull (O-Quickhull) or O_beta hull.')
    p.add_argument('--input', type=Path, default=ROOT / 'datasets/vietnam-seg-review-100/images',
                   help='One image or a folder of images')
    p.add_argument('--model', choices=MODELS, default='large')
    p.add_argument('--algorithm', choices=['oquickhull', 'obeta'], default='oquickhull')
    p.add_argument('--beta', type=float, default=45.0, help='beta in degrees for obeta')
    p.add_argument('--limit', type=int, default=5, help='Max number of images; 0 = all')
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--device', default='auto', help='auto, cpu, mps or a CUDA index')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/demo-images')
    args = p.parse_args()
    tag = f'obeta{args.beta:g}' if args.algorithm == 'obeta' else args.algorithm

    import cv2
    import numpy as np
    from ultralytics import YOLO

    if args.input.is_dir():
        images = sorted(f for f in args.input.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
    elif args.input.is_file():
        images = [args.input]
    else:
        p.error(f'Không tìm thấy ảnh: {args.input}')
    if args.limit > 0:
        images = images[:args.limit]

    weights = MODELS[args.model]
    weights.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))  # Tự tải trọng số COCO lần đầu nếu chưa có
    names = {i: n.lower() for i, n in model.names.items()}
    classes = [i for i, n in names.items() if n in COLORS]
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for path in images:
        # imdecode/imencode thay cho imread/imwrite để đọc được đường dẫn có dấu trên Windows
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            print(f'Bỏ qua (không đọc được): {path}')
            continue
        result = model.predict(image, classes=classes, conf=args.conf, imgsz=960,
                               retina_masks=True, device=device, verbose=False)[0]
        counts = {n: 0 for n in COLORS}
        if result.masks is not None:
            for polygon, cls, score in zip(result.masks.xy, result.boxes.cls.tolist(),
                                           result.boxes.conf.tolist()):
                points = np.asarray(polygon, dtype=np.int32)
                if len(points) < 3:
                    continue
                name = names[int(cls)]
                counts[name] += 1
                hull = compute_hull(points, args.algorithm, args.beta)
                cv2.polylines(image, [hull.reshape(-1, 1, 2)], True, COLORS[name], 2)
                x, y = hull[:, 0].min(), hull[:, 1].min()
                cv2.putText(image, f'{name} {score:.2f}', (int(x), max(15, int(y) - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[name], 1, cv2.LINE_AA)
        summary = '  '.join(f'{n}:{c}' for n, c in counts.items())
        cv2.putText(image, f'{tag}  {summary}', (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        out = args.output_dir / f'{path.stem}_{tag}.jpg'
        cv2.imencode('.jpg', image)[1].tofile(str(out))
        print(f'{path.name}: {summary}')
    print(f'Ảnh kết quả: {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
