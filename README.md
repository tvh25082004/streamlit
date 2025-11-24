# 🌿 Hệ Thống Phát Hiện Bệnh Cây Trồng Trên Streamlit

> Ứng dụng Streamlit nhận ảnh lá cây, tiền xử lý theo chuẩn huấn luyện, suy luận bằng mô hình PyTorch (MobileViT), hiển thị Grad-CAM/heatmap, biểu đồ xác suất và gợi ý xử lý bệnh ngay trên trình duyệt.

## Mục lục
- [Tổng quan giải pháp](#tổng-quan-giải-pháp)
- [Sơ đồ kiến trúc & luồng dữ liệu](#sơ-đồ-kiến-trúc--luồng-dữ-liệu)
- [Thành phần chính trong mã nguồn](#thành-phần-chính-trong-mã-nguồn)
- [Quy trình suy luận chi tiết](#quy-trình-suy-luận-chi-tiết)
- [Triển khai & vận hành](#triển-khai--vận-hành)
- [Quản lý mô hình và dữ liệu](#quản-lý-mô-hình-và-dữ-liệu)
- [Theo dõi kết quả & logging](#theo-dõi-kết-quả--logging)

## Tổng quan giải pháp
- **Đầu vào:** Ảnh lá cây (.jpg/.jpeg/.png/.bmp) từ người dùng hoặc thư viện mẫu `assets/sample_images`.
- **Xử lý:** `utils/image_processor.py` đảm bảo chuẩn hóa (224x224, ImageNet mean/std), hỗ trợ preview augmentation để kiểm tra độ ổn định.
- **Suy luận:** `utils/model_loader_pytorch.py` tải trọng số `models/last_checkpoint.pth`, `utils/predictor.py` trả về top-k dự đoán cùng độ tin cậy.
- **Diễn giải:** `utils/visualization.py` dựng Grad-CAM, heatmap highlight vùng bệnh và thống kê theo màu cảnh báo khai báo trong `config.COLORS`.
- **Hiển thị:** `app.py` dựng dashboard Streamlit giàu tương tác (sidebar cấu hình, lịch sử dự đoán, xuất CSV) – phù hợp demo, giám sát hiện trường hoặc tích hợp kiosk nông nghiệp.

## Sơ đồ kiến trúc & luồng dữ liệu

```mermaid
flowchart LR
    A[Người dùng upload ảnh] --> B[ImageProcessor\nTiền xử lý + chuẩn hóa]
    B --> C[ModelLoader\nTải MobileViT + class_names]
    C --> D[DiseasePredictor\nSuy luận + top-k]
    D --> E[Visualizer\nGrad-CAM + overlay]
    E --> F[Streamlit UI\nKết quả + khuyến nghị]
    F --> G[Lưu lịch sử\noutputs/predictions]
```

## Thành phần chính trong mã nguồn
| Thành phần | Mô tả | File |
| --- | --- | --- |
| `ImageProcessor` | Load ảnh đa định dạng, augmentation, chuẩn hóa theo cấu hình | `utils/image_processor.py` |
| `ModelLoader` | Kiểm tra thiết bị, load trọng số, thống kê kiến trúc | `utils/model_loader_pytorch.py` |
| `DiseasePredictor` | Tính top-k xác suất, ngưỡng confidence động | `utils/predictor.py` |
| `Visualizer` | Grad-CAM, heatmap, overlay vùng bệnh, palette tùy chỉnh | `utils/visualization.py` |
| `config.py` | Tham số mô hình/UI, đường dẫn lưu trữ, khuyến nghị bệnh | `config.py` |
| `app.py` | Toàn bộ layout Streamlit, sidebar, lịch sử, export CSV | `app.py` |

## Quy trình suy luận chi tiết
1. **Khởi tạo phiên:** `init_session_state()` và `@st.cache_resource` bảo đảm chỉ load model một lần/phiên.
2. **Tải ảnh:** Người dùng upload hoặc chọn sample; ảnh hiển thị ngay để xác minh.
3. **Tiền xử lý:** Resize, chuẩn hóa, tùy chọn xem preview augmentation để hiểu dữ liệu huấn luyện.
4. **Suy luận:** `DiseasePredictor.predict()` trả về lớp dự đoán, xác suất, vector logits đầy đủ.
5. **Diễn giải:** `Visualizer` tạo heatmap Grad-CAM, mặt nạ vùng bệnh, biểu đồ Plotly thể hiện xác suất từng lớp.
6. **Gợi ý & logging:** Thông tin bệnh map tới `config.DISEASE_INFO`, lịch sử lưu vào `outputs/predictions` và cho phép export CSV ngay trên sidebar.

## Triển khai & vận hành

### 1. Chuẩn bị môi trường
```bash
python -m venv .venv
source .venv/bin/activate  # hoặc .venv\\Scripts\\activate trên Windows
pip install -r requirements.txt
```

### 2. Chạy cục bộ
```bash
streamlit run app.py
```
- Model sẽ được tự động tải từ `models/last_checkpoint.pth`.
- Output (ảnh overlay, CSV, log) nằm trong `outputs/`.

### 3. Triển khai lên Streamlit Cloud
1. Push mã nguồn lên GitHub (`tvh25082004/streamlit`).
2. Tại https://share.streamlit.io, kết nối repo, chọn branch `main`, file chạy `app.py`.
3. Cấu hình **Secrets** nếu cần (ví dụ khóa dịch vụ, endpoint lưu trữ).
4. Bật **Always rerun** để kiểm tra mô hình sau mỗi commit; dùng tab Logs để xem lỗi runtime.

### 4. Gợi ý CI/CD nhẹ
- Thiết lập workflow GitHub Actions `streamlit-app.yaml` (không tạo trong repo theo yêu cầu người dùng) để lint + deploy tự động.
- Có thể dùng badge trạng thái trong README (thêm sau khi workflow sẵn sàng).

## Quản lý mô hình và dữ liệu
- `models/`: chứa checkpoint PyTorch và `class_names.json`. Khi cập nhật mô hình cần đồng bộ cả hai.
- `assets/`: ảnh demo, icon, tài nguyên giao diện.
- `outputs/predictions`: kết quả dự đoán dạng CSV/JSON; `outputs/heatmaps`: ảnh Grad-CAM cache phục vụ tải xuống.
- `config.py`: nơi duy nhất cấu hình kích thước ảnh, palette màu, ngưỡng confidence, tham số heatmap – đảm bảo đồng nhất giữa training & inference.

## Theo dõi kết quả & logging
- Sidebar cung cấp nút **📥 Xuất lịch sử dự đoán** → file CSV chứa tên ảnh, lớp dự đoán, xác suất, timestamp (`datetime.now()` tại lúc suy luận).
- Sử dụng thư mục `outputs/` để làm nguồn dữ liệu dashboard phụ (ví dụ Superset/Metabase) khi cần phân tích hàng loạt.
- Lưu ý dọn dẹp thư mục này định kỳ hoặc thêm cron job xoá file cũ để tiết kiệm dung lượng.
