#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Đề tài: Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao
# Đồ án cơ sở trong Khoa học dữ liệu - Lớp UD24KDL1
# Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh
# GVHD: GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
# Sinh viên: Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
# Liên hệ: bang.le18@hcmut.edu.vn
# Copyright (C) 2026 nhóm sinh viên trên. Dùng Ultralytics YOLO11 (AGPL-3.0); xem LICENSE và README.
# Tái lập số liệu báo cáo vào outputs/<TAG>/.
# PY=python DEVICE=auto VIDEO=/path/video.mp4 TAG=lan-moi ./run_experiments.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
DEVICE=${DEVICE:-auto}
VIDEO=${VIDEO:-videos/traffic-night.mp4}
TAG=${TAG:-rerun-$(date +%Y%m%d-%H%M%S)}
OUT=outputs/$TAG
NANO=weights/yolo-nano/yolo11n-seg.pt
LARGE=weights/yolo-large/yolo11l-seg.pt
mkdir -p "$OUT"

echo "1/4 Kiểm thử"
"$PY" -m unittest discover -s tests -v

echo "2/4 So sánh hình dạng bằng O-Quickhull"
"$PY" scripts/compare_shape_vertices.py --output-dir "$OUT/shape"

echo "3/4 Đánh giá 100 ảnh Việt Nam và tạo hình"
"$PY" scripts/evaluate_vietnam_segmentation.py --model "$NANO" --device "$DEVICE" --output-dir "$OUT/evaluation/vietnam-seg-100-nano"
"$PY" scripts/evaluate_vietnam_segmentation.py --model "$LARGE" --device "$DEVICE" --output-dir "$OUT/evaluation/vietnam-seg-100-large"
"$PY" scripts/split_merge_experiment.py --device "$DEVICE" --output-dir "$OUT/split-merge"
"$PY" scripts/make_split_merge_figures.py --output-dir "$OUT/figures"

echo "4/4 Video demo với ByteTrack"
if [ -f "$VIDEO" ]; then
  "$PY" run_yolo11l_seg.py --input "$VIDEO" --algorithm oquickhull --device "$DEVICE" --output-dir "$OUT/video-large"
else
  echo "Bỏ qua video: đặt VIDEO=/duong/dan/video.mp4 để chạy."
fi

echo "Xong: $OUT"
