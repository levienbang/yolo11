# Số liệu dùng trong báo cáo

| Thư mục | Nội dung |
|---|---|
| `evaluation/vietnam-seg-100-large/` | Chất lượng YOLO11-l: JSON tổng hợp, CSV theo lớp, ảnh và ngưỡng độ tin cậy |
| `evaluation/vietnam-seg-100-nano/` | Kết quả YOLO11-n dùng để chọn mô hình |
| `shape/` | IoU và số đỉnh của ba loại bao trên 540 xe, gồm CSV từng xe để kiểm tra lại |
| `beta/` | Thí nghiệm bao β: tỉ lệ bao duy nhất theo β, chồng lấn giữa các xe, phân loại loại xe; `per_vehicle.csv` cho từng xe |
| `two-criteria/` | Hộp chữ nhật, bao lồi thường và bao lồi trực giao (O-Quickhull) dựng từ cùng tập điểm biên của 540 mặt nạ nhãn. `per_vehicle.csv`: diện tích và tỉ lệ nền thừa của ba vùng trên từng xe; `pairs.csv`: các cặp xe cách nhau ≤ 20 điểm ảnh, khoảng cách, mặt nạ có chạm không, ba vùng có giao không; `summary.json`: trung vị, trung bình theo loại xe và số cặp giao với g = 5, 10, 20; `two_criteria_examples.png`: hình minh hoạ. Tạo bởi `scripts/two_criteria.py` và `scripts/make_two_criteria_figure.py` |
| `two-criteria_2/` | Lần chạy sau của `scripts/two_criteria.py`, thêm chồng lấn trong toàn ảnh cho mặt nạ, hình chữ nhật, bao lồi thường và bao lồi trực giao (`overlap_all_pairs` trong `summary.json`: điểm ảnh bị ≥ 2 vùng phủ trên điểm ảnh bị ≥ 1 vùng phủ, số cặp giao trên 2 010 cặp). Các số liệu khác giống hệt `two-criteria/`. Bảng chồng lấn trong báo cáo lấy từ đây |
| `coch-classification/` | Phân loại lại 409 xe YOLO11-l đã định vị đúng bằng nhãn YOLO kèm đặc trưng hộp/bao (rừng ngẫu nhiên, kiểm định chéo theo ảnh); `features.csv`, `summary.json`, danh sách lỗi phân loại. Tạo bởi `scripts/coch_classification.py` |
| `tracking-fragments/` | Gộp mặt nạ phân mảnh và theo vết trên `videos/video1.mp4` (1 647 khung, YOLO11-l-seg + ByteTrack, độ tin cậy 0,25, `imgsz=960`, mặt nạ ở độ phân giải gốc). Mặt nạ là phân mảnh khi mảnh lớn thứ hai (lân cận 8) chiếm ≥ 10% diện tích. Với mỗi cặp khung liên tiếp của cùng một ID ByteTrack: IoU của mảnh lớn nhất, mặt nạ gốc và bao lồi trực giao gộp mọi mảnh. `summary.json`: số lượt, số cặp, IoU trung bình/trung vị và tỉ lệ cặp có IoU < 0,3 theo nhóm cặp phân mảnh và cặp bình thường; `pairs.csv`, `detections.csv` theo từng cặp/lượt. Không có nhãn ID chuẩn: đo độ ổn định của vùng, không đo độ chính xác theo vết. Tạo bởi `scripts/tracking_fragments_experiment.py` |
| `region-tracking/` | Theo vết bằng vùng trên `videos/video1.mp4` (1 647 khung, YOLO11-l-seg + ByteTrack, độ tin cậy 0,25, `imgsz=960`). ID ByteTrack (ghép theo hộp) làm mốc cho biết các lượt phát hiện nào là cùng một xe; không phải nhãn chuẩn. Một bộ theo vết đơn giản ghép theo IoU vùng (Hungarian, ngưỡng 0,3, giữ vết 30 khung) chạy riêng với mặt nạ gốc và với bao lồi trực giao gộp mọi mảnh. `summary.json`: đúng bảng số lần đổi ID trong báo cáo (số xe, số lần đổi ID / số xe bị đổi ID), tách xe có mặt nạ phân mảnh (mảnh thứ hai ≥ 10%) và xe không phân mảnh. Ngưỡng khác chạy lại với `--threshold`. Tạo bởi `scripts/region_tracking_experiment.py`. Hình minh hoạ trong báo cáo (xe #924, khung 1194–1196) vẽ bằng `scripts/make_region_tracking_figure.py` từ `--dump 924:1191:1199` |
| `split-merge/` | Thí nghiệm tách/gộp khi hộp của hai xe đè nhau: hộp so với bao (tiêu chí ρ_B, ρ_H, τ_H, độ chính xác tách); `gap5/`, `gap20/` là kiểm tra theo ngưỡng "gần nhau". Lần chạy cũ, khi bao còn dựng bằng bản Graham |
| `split-merge_2/` | Chạy lại `scripts/split_merge_experiment.py` sau khi bao lồi trực giao dựng bằng O-Quickhull theo bài báo (cùng `gap5/`, `gap20/`). Phần nhãn chuẩn giống hệt `split-merge/`; phần dự đoán YOLO11-l đổi nhẹ (161 cặp hai xe khác nhau, 25 cặp trùng; bao tách 49/127 cặp có hộp YOLO giao). Mục tách/gộp trong báo cáo lấy số từ đây |
| `evaluation_2/` | Chạy lại `scripts/evaluate_vietnam_segmentation.py` (YOLO11-l và YOLO11-n) với O-Quickhull theo bài báo, trên GPU CUDA (bản `evaluation/` chạy trên Apple MPS). Recall của mặt nạ YOLO giống hệt bản cũ; YOLO11-l có ít hơn 2 dự đoán sai nên precision mặt nạ là 75,1% thay vì 74,9%, F1 73,4% thay vì 73,2%; recall vùng bao lồi trực giao của YOLO11-l là 69,3% thay vì 69,1% (số này không có trong báo cáo). Báo cáo vẫn dùng `evaluation/` |
| `shape_2/` | Chạy lại `scripts/compare_shape_vertices.py` với O-Quickhull: `summary.json` giống hệt `shape/` |
| `beta_2/` | Chạy lại `scripts/beta_experiments.py --skip-classification` và `scripts/compare_beta45_90_iou.py` với O-Quickhull: tính duy nhất và IoU 45°/90° giống hệt `beta/` (không chạy lại phần phân loại đã bỏ khỏi báo cáo) |

Các hình đã dùng chỉ giữ một bản trong `report/overleaf/figs/`. Không giữ ảnh kết quả lặp lại hay đầu ra chạy thử cũ.

Chạy lại đánh giá bằng `evaluate_yolo11l_seg.py`, `evaluate_yolo11n_seg.py`; đầu ra mới được ghi vào `outputs/`. Tạo hình từ số liệu tham chiếu:

```bash
python scripts/make_report_figures.py --output-dir outputs/report-figures
```

Số liệu chính dùng trọng số huấn luyện sẵn và Ultralytics 8.4.37. Khoá `quickhull`/`ograham` trong các JSON đánh giá là tên của bản cài đặt trước khi chuyển sang O-Quickhull theo bài báo; vùng bao trùng khớp với O-Quickhull trên toàn bộ 540 nhãn và 7 887 mặt nạ YOLO11-l dự đoán, nên số liệu không đổi. Đường dẫn tuyệt đối trong JSON là thông tin tại thời điểm chạy.
