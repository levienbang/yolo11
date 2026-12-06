# So sánh IoU của bao 45° và 90°

Chạy từ thư mục gốc của dự án:

```bash
python scripts/compare_beta45_90_iou.py
```

Script dùng 100 ảnh và 540 xe có nhãn trong `datasets/vietnam-seg-review-100/`. Với mỗi xe, hai bao được dựng từ **cùng đường biên mặt nạ nhãn chuẩn**: bản Graham ở 90° và `obeta` ở 45°. Mỗi bao được tô thành vùng điểm ảnh, rồi tính `IoU = |bao ∩ mặt nạ nhãn| / |bao ∪ mặt nạ nhãn|`.

- `compare_beta45_90_iou.csv`: IoU và số điểm ảnh nhãn không được bao phủ cho từng xe.
- `compare_beta45_90_iou.json`: trung vị IoU theo lớp và số xe có IoU cao hơn ở mỗi góc.

Đây là phép so sánh độ khớp hình học với **nhãn chuẩn**, không phải đánh giá trên mặt nạ YOLO dự đoán hay chất lượng đếm xe.
