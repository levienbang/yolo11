# Nhận dạng các loại xe trên đường phố bằng YOLO kết hợp bao lồi trực giao

Đồ án cơ sở trong Khoa học dữ liệu, lớp **UD24KDL1**, Khoa Khoa học Ứng dụng, Trường Đại học Bách Khoa TP. Hồ Chí Minh.

- **Giảng viên hướng dẫn:** GS. Phan Thành An, TS. Phong Thị Thu Huyền, ThS. Trần Anh Dũng
- **Sinh viên:** Lê Viễn Bằng (2410323), Nguyễn Thành Long (2411931), Đinh Hữu Phúc (2412701)
- **Liên hệ:** bang.le18@hcmut.edu.vn

YOLO11-seg nhận dạng ô tô, xe tải, xe buýt, xe máy (lớp COCO `car`, `truck`, `bus`, `motorcycle`); từ mặt nạ mỗi xe, chương trình dựng bao lồi trực giao liên thông bằng thuật toán O-Quickhull (Nguyen Kieu Linh, Phan Thanh An, Tran Van Hoai, *Applied Mathematics and Computation* 429 (2022) 127183), cài đặt theo giả mã của bài báo trong `src/vehicle_pipeline/o_quickhull.py`. Tuỳ chọn `--algorithm obeta --beta 45` dựng bao $O_\beta$ bằng mã do nhóm hướng dẫn cung cấp.

## Báo cáo hiện hành

- [PDF báo cáo (38 trang)](report/bao-cao-2026-12-07-final.pdf).
- [Nguồn LaTeX tương ứng (ZIP)](report/bao-cao-2026-12-07-final-latex.zip).
- Tệp chính để biên dịch: [report/overleaf/main.tex](report/overleaf/main.tex), dùng pdfLaTeX.

Các thư mục `bao-cao-prism*` là bản lưu cũ. Xem [hướng dẫn báo cáo](report/README.md).

## Cài đặt

Cần Python 3.11 (Windows hoặc macOS).

```bash
git clone https://github.com/levienbang/yolo11.git
cd yolo11

# macOS
python3.11 -m venv .venv
source .venv/bin/activate

# Windows (Command Prompt)
py -3.11 -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

Trọng số YOLO11 tự tải về ở lần chạy đầu.

## Chạy

```bash
# Ảnh: mặc định chạy 5 ảnh trong bộ dữ liệu có sẵn, kết quả ở outputs/demo-images/
python demo_image.py
python demo_image.py --input duong/dan/anh.jpg

# Video
python run_yolo11l_seg.py --input duong/dan/video.mp4 --algorithm oquickhull --output-dir outputs/video-1
# Góc khác: 135 cho cạnh "\", 60 cho cạnh nghiêng 60°
python run_yolo11l_seg.py --input duong/dan/video.mp4 --algorithm obeta --beta 135 --output-dir outputs/video-2

# Bao π/2 và bao β song song (ra 2 video + IoU giữa hai bao trong CSV)
python run_yolo11l_seg.py --input duong/dan/video.mp4 --algorithm oquickhull-obeta --beta 45 --output-dir outputs/video-3

# Thêm GPU và cửa sổ xem trực tiếp
python run_yolo11l_seg.py --input duong/dan/video.mp4 --algorithm obeta --beta 45 --device 0 --show --output-dir outputs/video-4

# Đánh giá trên 100 ảnh Việt Nam có nhãn
python evaluate_yolo11l_seg.py

# Thí nghiệm chính: tách/gộp khi hộp của hai xe đè nhau (hộp so với bao)
python scripts/split_merge_experiment.py

# Thí nghiệm bao beta: tính duy nhất, chồng lấn giữa các xe, phân loại loại xe (cần scikit-learn)
pip install scikit-learn
python scripts/beta_experiments.py
python scripts/make_beta_figures.py

# So sánh hộp chữ nhật, bao lồi thường và bao lồi trực giao dựng từ cùng tập điểm biên của mỗi xe:
# tiêu chí 1 = tỉ lệ nền thừa (trong vùng nhưng ngoài mặt nạ); tiêu chí 2 = số cặp xe gần nhau
# (mặt nạ không giao) có hai vùng giao nhau, với ngưỡng khoảng cách 5, 10, 20 điểm ảnh
python scripts/two_criteria.py
python scripts/make_two_criteria_figure.py

# Gộp mặt nạ phân mảnh và theo vết: IoU giữa hai khung liên tiếp của cùng một ID ByteTrack,
# so mảnh lớn nhất, mặt nạ gốc và bao lồi trực giao gộp mọi mảnh (video không có nhãn ID chuẩn)
python scripts/tracking_fragments_experiment.py --input videos/video1.mp4 --output-dir outputs/tracking-fragments

# Theo vết bằng vùng: số lần đổi ID khi ghép theo IoU của mặt nạ gốc và của bao đã gộp
# (ID ByteTrack theo hộp làm mốc), ra đúng bảng số lần đổi ID trong báo cáo
python scripts/region_tracking_experiment.py --input videos/video1.mp4 --output-dir outputs/region-tracking
# Hình minh hoạ đổi ID trong báo cáo (xe mốc #924, khung 1194-1196)
python scripts/region_tracking_experiment.py --input videos/video1.mp4 --output-dir outputs/region-tracking-dump-924 --dump 924:1191:1199
python scripts/make_region_tracking_figure.py outputs/region-tracking-dump-924/dump.npz --frames 1194 1195 1196 --output outputs/region_tracking_example_924.png

# Phân loại lại xe YOLO đã tìm thấy bằng đặc trưng hộp/bao (rừng ngẫu nhiên, cần scikit-learn)
python scripts/coch_classification.py --output-dir outputs/coch-classification

# Phân loại bằng đặc trưng của beta hull 75, 80, 90, 100, 105 độ và trung bình vector đặc trưng
# (cần video 1 647 khung của báo cáo; nhãn lấy từ results/video-classification/per_detection.csv)
python scripts/video_beta_classification.py --video videos/video1.mp4

# Kiểm thử phần dựng bao (O-Quickhull, bao O_beta)
python -m unittest discover -s tests
```

Số liệu tham chiếu nằm trong `results/` (xem [`results/README.md`](results/README.md)):
- `results/beta/`: thí nghiệm bao beta (`summary.json` và `per_vehicle.csv` cho từng xe);
- `results/two-criteria/`: hai tiêu chí so sánh ba loại vùng (`per_vehicle.csv`, `pairs.csv`, `summary.json`, hình minh hoạ);
- `results/two-criteria_2/`: lần chạy sau của cùng script, thêm chồng lấn trong toàn ảnh (`overlap_all_pairs` trong `summary.json`); các số còn lại giống hệt `two-criteria/`;
- `results/coch-classification/`: phân loại bằng đặc trưng hộp và bao;
- `results/tracking-fragments/`: độ ổn định của vùng xe qua các khung video khi gộp mặt nạ phân mảnh;
- `results/region-tracking/`: số lần đổi ID khi theo vết bằng vùng, mặt nạ gốc so với bao đã gộp.

`two_criteria.py` không ghi đè kết quả cũ: nếu `results/two-criteria/` đã có, kết quả mới được ghi sang `results/two-criteria_2/`, `_3`, ... Các script khác nên chạy với `--output-dir` trong `outputs/` để không ghi đè số liệu tham chiếu.

Dữ liệu: `datasets/vietnam-seg-review-100/` gồm 100 ảnh với 540 xe có nhãn polygon, lấy từ Roboflow, giấy phép CC BY 4.0.

## Thư viện chính và giấy phép

| Thư viện | Giấy phép |
|---|---|
| Ultralytics 8.4.37 (YOLO11, ByteTrack) | AGPL-3.0 |
| PyTorch 2.10, torchvision 0.25 | BSD-3-Clause |
| OpenCV 4.13 | Apache-2.0 |
| NumPy 2.4 | BSD-3-Clause |
| Matplotlib 3.10 | PSF (kiểu BSD) |
| PyYAML 6.0, lap 0.5 | MIT, BSD-2-Clause |

Mã nguồn phát hành theo **GNU AGPL-3.0-or-later** (xem [`LICENSE`](LICENSE)), vì chương trình dùng Ultralytics vốn theo AGPL-3.0. Đầu mỗi tệp mã nguồn đều ghi `SPDX-License-Identifier: AGPL-3.0-or-later`.
