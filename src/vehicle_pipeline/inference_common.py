# SPDX-License-Identifier: AGPL-3.0-or-later
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Copyright (C) 2026 nhóm sinh viên trên. Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và README.
"""Desktop YOLO segmentation with Ultralytics ByteTrack for hull comparison."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

from .device import resolve_device
from .hull_common import compute_hull, extract_vector_features

ROOT = Path(__file__).resolve().parents[2]
COLORS = {'car': (255, 255, 0), 'motorcycle': (255, 255, 255),
          'motorbike': (255, 255, 255), 'bus': (0, 0, 255), 'truck': (0, 255, 255)}


def parse_args(default_algorithm, default_model=None, default_output=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT / 'videos' / 'traffic-night.mp4')
    p.add_argument('--model', type=Path, default=default_model or ROOT / 'weights' / 'yolo-nano' / 'yolo11n-seg.pt',
                   help='Segmentation checkpoint; default YOLO11n-seg pretrained COCO.')
    p.add_argument('--algorithm', choices=['oquickhull', 'obeta', 'oquickhull-obeta'],
                   default=default_algorithm,
                   help='oquickhull = COCH by O-Quickhull; obeta = O_beta-hull; oquickhull-obeta = both videos')
    p.add_argument('--beta', type=float, default=45.0,
                   help='beta in degrees, 0 < beta < 180, counterclockwise from the x-axis as seen on screen')
    p.add_argument('--output-dir', type=Path, default=default_output or ROOT / 'outputs' / 'traffic-night-nano')
    p.add_argument('--device', default='auto', help='auto, cpu, mps or a CUDA index')
    p.add_argument('--conf', type=float, default=0.05)
    p.add_argument('--imgsz', type=int, default=960)
    p.add_argument('--max-det', type=int, default=300)
    p.add_argument('--max-frames', type=int, default=0)
    p.add_argument('--show', action='store_true')
    p.add_argument('--overwrite', action='store_true',
                   help='Replace earlier outputs; without it a new run is saved as _2, _3, ...')
    args = p.parse_args()
    if args.max_frames < 0 or not 0 < args.conf <= 1 or args.imgsz < 32 or args.max_det < 1:
        p.error('max-frames >= 0, 0 < conf <= 1, imgsz >= 32, max-det >= 1 required')
    if not 0 < args.beta < 180:
        p.error('0 < beta < 180 required')
    return args


def run(args):
    import cv2
    import numpy as np
    from ultralytics import YOLO, __version__ as ultralytics_version
    from ultralytics.utils.torch_utils import select_device

    if not args.model.is_file() or not args.input.is_file():
        raise FileNotFoundError(f'Check model/video paths: {args.model}, {args.input}')
    requested_device = args.device
    args.device = resolve_device(args.device)
    try:
        select_device(args.device, verbose=False)
    except (ValueError, RuntimeError, AssertionError) as error:
        if args.device.lower() == 'cpu':
            raise
        print(f'Device {args.device} unavailable: {error}; using CPU.', flush=True)
        args.device = 'cpu'
    model = YOLO(str(args.model))
    if model.task != 'segment':
        raise ValueError('Use a segmentation checkpoint: both methods must receive the same YOLO masks.')
    names = model.names
    classes = [i for i, name in names.items() if name.lower() in COLORS]
    if not classes:
        raise ValueError(f'No vehicle classes in checkpoint: {names}')
    cap = cv2.VideoCapture(str(args.input))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {args.input}')
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if width <= 0 or height <= 0:
        raise ValueError('Invalid video dimensions')
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0
    algorithms = {'oquickhull-obeta': ['oquickhull', 'obeta']}.get(args.algorithm, [args.algorithm])
    tags = {a: f'obeta{args.beta:g}' if a == 'obeta' else a for a in algorithms}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.algorithm + (f'{args.beta:g}' if 'obeta' in algorithms else '')

    def output_paths(suffix):
        videos = {a: args.output_dir / f'output_{args.input.stem}_{tags[a]}{suffix}.mp4' for a in algorithms}
        table = args.output_dir / f'comparison_{args.input.stem}_{run_name}{suffix}.csv'
        return videos, table, table.with_suffix('.json')

    # Never replace earlier results unless --overwrite: pick the first free _2, _3, ... name.
    run_index = 1
    paths, csv_path, json_path = output_paths('')
    while not args.overwrite and any(p.exists() for p in [*paths.values(), csv_path, json_path]):
        run_index += 1
        paths, csv_path, json_path = output_paths(f'_{run_index}')
    if run_index > 1:
        print(f'Earlier outputs kept; this run is saved with suffix _{run_index}', flush=True)
    for path in [*paths.values(), csv_path, json_path]:
        if path.resolve() in (args.input.resolve(), args.model.resolve()):
            raise ValueError(f'Output must not replace input: {path}')
    writers, csv_file, results = {}, None, None
    stats = {a: {'hull_ms': 0.0, 'hull_calls': 0, 'postprocess_ms': 0.0} for a in algorithms}
    frame_count, missing_masks, objects, tracked_objects = 0, 0, 0, 0
    pair_ious = []
    model_stage_ms = {'preprocess': 0.0, 'inference': 0.0, 'postprocess': 0.0}
    track_ids_seen = set()
    # Warm inference and NMS before measuring the video run.
    # This avoids counting cold MPS operator initialization as hull/inference time.
    warmup_start = perf_counter()
    warmup_cap = cv2.VideoCapture(str(args.input))
    ok, warmup_frame = warmup_cap.read()
    warmup_cap.release()
    if not ok:
        raise RuntimeError('Cannot decode first frame')
    model.predict(source=warmup_frame, classes=classes, conf=args.conf,
                  imgsz=args.imgsz, max_det=args.max_det, device=args.device,
                  verbose=False)
    warmup_seconds = perf_counter() - warmup_start
    started = perf_counter()
    print(f'Model: {args.model.name}, scale={model.model.yaml.get("scale")}, device={args.device}; video {width}x{height}, {source_frames} frames', flush=True)
    try:
        for a, path in paths.items():
            writers[a] = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
            if not writers[a].isOpened():
                raise RuntimeError(f'Cannot create video: {path}')
        if args.show:
            # Resizable windows (drag the border), opened at half the video size.
            for a in algorithms:
                cv2.namedWindow(tags[a], cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                cv2.resizeWindow(tags[a], max(320, width // 2), max(180, height // 2))
        csv_file = csv_path.open('w', newline='', encoding='utf-8')
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(['frame', 'object', 'track_id', 'class_id', 'class_name', 'confidence',
                             'algorithm', 'input_points', 'hull_ms', 'area', 'perimeter',
                             'bbox_fill_ratio', 'vertices', 'pair_mask_iou'])
        results = model.track(source=str(args.input), classes=classes, conf=args.conf,
                              imgsz=args.imgsz, max_det=args.max_det, device=args.device,
                              stream=True, tracker='bytetrack.yaml',
                              verbose=False)
        for result in results:
            frame_count += 1
            for stage in model_stage_ms:
                model_stage_ms[stage] += result.speed.get(stage, 0.0) or 0.0
            frames = {a: result.orig_img.copy() for a in algorithms}
            counts = {i: 0 for i in classes}
            # Ultralytics returns tracking IDs and reorders masks with their boxes.
            # Box columns are xyxy, [track_id], confidence, class.
            box_data = result.boxes.data.cpu().numpy() if result.boxes is not None else np.empty((0, 6))
            coordinates = box_data[:, :4].astype(np.int32)
            detections = [(bbox.tolist(), int(row[-1]), float(row[-2]))
                          for bbox, row in zip(coordinates, box_data)]
            detection_ids = {}
            if result.boxes is not None and result.boxes.is_track:
                detection_ids = dict(enumerate(result.boxes.id.int().cpu().tolist()))
            track_ids_seen.update(detection_ids.values())
            tracked_objects += len(detection_ids)
            objects += len(detections)
            polygons = {}
            if result.masks is not None:
                mask_indices = sorted(i for i in detection_ids if i < len(result.masks))
                if mask_indices:
                    polygons = dict(zip(mask_indices, result.masks[mask_indices].xy))
            for index, (bbox, cls, score) in enumerate(detections):
                if index not in detection_ids:
                    continue
                counts[cls] += 1
                name = names[cls]
                color = COLORS[name.lower()]
                track_id = detection_ids.get(index, '')
                points = np.asarray(polygons[index], dtype=np.int32) if index in polygons else None
                hulls, rows = {}, {}
                if points is None or len(points) < 3:
                    missing_masks += 1
                else:
                    # Alternate method order to reduce first-method timing bias.
                    order = algorithms if (frame_count + index) % 2 else algorithms[::-1]
                    for a in order:
                        t0 = perf_counter()
                        hulls[a] = compute_hull(points, a, args.beta)
                        elapsed = (perf_counter() - t0) * 1000
                        stats[a]['hull_ms'] += elapsed
                        stats[a]['hull_calls'] += 1
                        features = extract_vector_features(hulls[a], bbox)
                        stats[a]['postprocess_ms'] += (perf_counter() - t0) * 1000
                        rows[a] = [frame_count, index, track_id, cls, name, score, tags[a],
                                   len(points), elapsed, *features]
                    pair_iou = ''
                    if len(hulls) == 2:
                        # Raster comparison excluded from both method timers.
                        x1, y1 = points.min(axis=0)
                        x2, y2 = points.max(axis=0)
                        masks = []
                        for a in algorithms:
                            mask = np.zeros((y2-y1+1, x2-x1+1), dtype=np.uint8)
                            cv2.fillPoly(mask, [(hulls[a] - [x1, y1]).reshape(-1, 1, 2)], 1)
                            masks.append(mask.astype(bool))
                        union = np.logical_or(*masks).sum()
                        pair_iou = float(np.logical_and(*masks).sum() / union) if union else 1.0
                        pair_ious.append(pair_iou)
                    for a in algorithms:
                        csv_writer.writerow(rows[a] + [pair_iou])
                label = f'{name} {score:.2f}'
                if track_id != '':
                    label = f'#{track_id} {label}'
                for a, frame in frames.items():
                    if a in hulls:
                        cv2.polylines(frame, [hulls[a].reshape(-1, 1, 2)], True, color, 2)
                        top_y = int(hulls[a][:, 1].min())
                    else:
                        cv2.rectangle(frame, tuple(bbox[:2]), tuple(bbox[2:]), color, 2)
                        top_y = bbox[1]
                    cv2.putText(frame, label, (max(0, bbox[0]), max(15, top_y-5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            for a, frame in frames.items():
                summary = '  '.join(f'{names[i]}:{counts[i]}' for i in classes)
                cv2.putText(frame, f'{tags[a]}  {summary}', (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 0), 2, cv2.LINE_AA)
                writers[a].write(frame)
                if args.show:
                    cv2.imshow(tags[a], frame)
            if frame_count == 1 or frame_count % 30 == 0:
                print(f'frame {frame_count}/{source_frames}; {objects} detections; elapsed {perf_counter()-started:.1f}s', flush=True)
            if args.show and cv2.waitKey(1) & 0xFF == ord('q'):
                break
            if args.max_frames and frame_count >= args.max_frames:
                break
    finally:
        if results is not None:
            results.close()
        for writer in writers.values():
            writer.release()
        if csv_file:
            csv_file.close()
        if args.show:
            cv2.destroyAllWindows()
    if frame_count == 0:
        raise RuntimeError('No frames processed')
    for s in stats.values():
        s['mean_hull_ms'] = s['hull_ms'] / max(1, s['hull_calls'])
    metadata = {'model': str(args.model.resolve()),
                'ultralytics_version': ultralytics_version,
                'model_sha256': hashlib.sha256(args.model.read_bytes()).hexdigest(),
                'task': model.task, 'scale': model.model.yaml.get('scale'), 'names': names,
                'source': str(args.input.resolve()), 'frames': frame_count, 'source_frames': source_frames,
                'missing_masks': missing_masks, 'detections': objects,
                'tracked_detections': tracked_objects, 'algorithms': stats,
                'pair_mask_iou_mean': float(np.mean(pair_ious)) if pair_ious else None,
                'pair_mask_iou_min': min(pair_ious) if pair_ious else None,
                'model_stage_ms': model_stage_ms, 'wall_seconds': perf_counter()-started,
                'tracker': {'type': 'ultralytics_bytetrack', 'config': 'bytetrack.yaml',
                            'unique_ids_observed': len(track_ids_seen)},
                'warmup_seconds': warmup_seconds,
                'settings': {'conf': args.conf, 'imgsz': args.imgsz, 'device': args.device,
                             'beta_deg': args.beta if 'obeta' in algorithms else None,
                             'requested_device': requested_device, 'max_det': args.max_det},
                'note': 'Hull timers include shared normalization, exclude drawing/CSV/raster IoU/shared YOLO/ByteTrack. Detection counts refer to boxes returned by model.track, which may already be filtered by tracking. Tracker time is not measured separately. Pair IoU is algorithm agreement, not ground-truth accuracy.'}
    json_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: metadata[k] for k in ('frames', 'algorithms', 'pair_mask_iou_mean', 'wall_seconds')}, indent=2), flush=True)
    print(f'Outputs: {args.output_dir.resolve()}', flush=True)


def main(default_algorithm='oquickhull', default_model=None, default_output=None):
    run(parse_args(default_algorithm, default_model, default_output))
