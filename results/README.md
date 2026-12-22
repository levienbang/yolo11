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
