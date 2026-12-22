# Phân loại xe bằng đặc trưng bao lồi trực giao - video đêm (traffic-night.mp4)

Thử nghiệm trên một video (1647 khung, 30 fps, 1280x720). YOLO11-l-seg + ByteTrack (conf 0.25, imgsz 960);
bao lồi trực giao O-Quickhull từ biên mặt nạ; so sánh với hộp YOLO. Chạy: `scripts/video_hull_classification.py`.

## Nhãn giả (pseudo label)
Nhãn lấy từ RT-DETR-x (họ mô hình khác YOLO), khớp hộp IoU >= 0.5, mỗi track một nhãn theo đa số.
Đây KHÔNG phải nhãn người gán.

- 9883 phát hiện, 285 track; bỏ 67 track có < 3 khung khớp; còn 218 track / 9632 phát hiện.
- Track theo lớp: ô tô 84, xe máy 127, xe tải 4, xe buýt 3. Phát hiện: 3923 / 5661 / 23 / 25.
- Đồng thuận YOLO (đa số theo track) với RT-DETR: 95.9% (mức phát hiện: 96.6%).

## Đặc trưng
Hull-only: tỉ lệ diện tích bao/hộp, IoU bao-hộp, độ lõm, tỉ lệ khung hộp, log diện tích hộp, 2 đường chéo + tỉ số,
lưới 4x4 (16), 4 góc phần tư, số đỉnh bao. Bộ 2 = bộ 1 + one-hot lớp YOLO + conf. RandomForest (balanced), có thêm HistGB.

## Kết quả (RandomForest; HistGB gần như tương đương, xem summary.json)
Chia 80/20 theo track (seed 0, phân tầng). Test: 44 track / 2040 phát hiện (xe máy 26, ô tô 17, xe tải 1, xe buýt 0).

| Mô hình | Acc phát hiện | Acc track | Recall ô tô | Recall xe máy |
|---|---|---|---|---|
| (a) Lớp YOLO | 0.898 | 0.955 | 0.79 | 0.98 |
| (b) Hull-only | 0.957 | 0.977 | 0.95 | 0.97 |
| (c) Hull + YOLO + conf | 0.972 | 0.977 | 0.97 | 0.98 |

(c) so với YOLO (mức phát hiện): sửa 165 lỗi, làm hỏng 15 đúng; mức track: sửa 1, hỏng 0.
Conf YOLO trung bình: đúng 0.70, sai 0.66 (conf gần như không phân biệt được đúng/sai).

Biến thể chia theo thời gian (80% khung đầu / 20% cuối, bỏ 5 track cắt ngang ranh giới): train 167 track, test 46 track.
Acc phát hiện: YOLO 0.864, hull-only 0.929, hull+YOLO 0.976. Acc track: 0.891 / 0.870 / 0.891 (hull-only thấp hơn YOLO ở mức track).

## Beta hull quanh 90 độ (`beta_comparison.json`)
Chạy: `scripts/video_beta_classification.py --video videos/video1.mp4`. Cùng 24 đặc trưng, nhãn, cách chia theo thời gian
và random forest của `mask_hull_comparison.json`, chỉ đổi góc của bao. Ghép lại được 9021/9109 lượt (kiểm tra 1500/1512);
bao 90 độ được huấn luyện lại trên cùng tập này. YOLO sai 201/1500 lượt.

| Góc | Số lượt sai (hạt giống 0) | Trung bình ± độ lệch chuẩn, 10 hạt giống |
|---|---|---|
| 75 | 116 | 110,9 ± 4,5 |
| 80 | 99 | 102,0 ± 3,7 |
| 90 | 96 | 94,2 ± 2,6 |
| 100 | 108 | 101,1 ± 8,2 |
| 105 | 101 | 110,0 ± 6,6 |
| trung bình 80, 90, 100 | 99 | 95,6 ± 3,8 |
| trung bình 75, 90, 105 | 96 | 98,5 ± 3,2 |

## Hạn chế
- Chỉ một video đêm; xe tải (4 track) và xe buýt (3 track) quá ít: mô hình ML gần như không đoán xe tải/buýt
  (recall 0), macro-F1 thấp (~0.47-0.49), kết luận chỉ đáng tin cho ô tô và xe máy.
- Tập test theo track có 1 track xe tải và không có xe buýt; chỉ 44 track nên chênh lệch mức track (1 track) không có ý nghĩa thống kê.
- Nhãn giả từ RT-DETR có thể sai; hiệu ứng "hull + YOLO tốt hơn" một phần là học lại lỗi ô tô/xe máy theo hình dạng
  của cùng video (các phát hiện cùng track tương quan mạnh).
- Cải thiện mức phát hiện chủ yếu là ô tô bị YOLO gán nhầm; cần nhiều video và nhãn người gán để kết luận.

Tệp: `summary.json`, `per_detection.csv` (cache_*.pkl là bộ nhớ đệm trung gian).
