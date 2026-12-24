# PCB-IND v4 — Hệ thống AI Phát hiện & So sánh 4 Mô hình Lỗi Bo mạch PCB

Dự án xây dựng hoàn chỉnh **2 ứng dụng web AI thực tế** cho bài toán kiểm tra quang học tự động (AOI) 8 loại lỗi bo mạch PCB trên tập dữ liệu **PCB-IND v4** (`3,833` train / `478` val / `478` test), tích hợp **4 mô hình huấn luyện Opt V2** (`YOLO26n`, `YOLOv8n`, `YOLOv8s`, `D-FINE-n`) và thuật toán hợp nhất **Ensemble WBF (Weighted Boxes Fusion)**.

---

## 1. Hai ứng dụng Web hoàn chỉnh

| Ứng dụng | Thư mục | Cổng local | Chức năng chính |
| :--- | :--- | :---: | :--- |
| **PCB-IND AI Compare Lab** | [`web_compare/`](web_compare/) | `8000` | So sánh trực tiếp 4 mô hình song song trên cùng ảnh PCB, bảng Unified COCO Benchmark, biểu đồ Learning Curves & 8 lớp lỗi, lịch sử SQLite, xuất PDF/CSV/MD/JSON. |
| **PCB AOI Defect Inspector** | [`web_pcb_app/`](web_pcb_app/) | `8001` | Ứng dụng kiểm định công nghiệp 6 engine (`Ensemble WBF`, `Ensemble+TTA`, 4 mô hình đơn), kiểm tra 1 ảnh & theo lô (Batch), phán quyết `PASS / WARNING / FAIL`, cẩm nang 8 lỗi PCB, thống kê QA, xuất PDF/CSV. |

---

## 2. Kết quả Benchmark Hợp nhất (Unified COCO Eval — Tập TEST 478 ảnh)

Đánh giá thống nhất bằng `faster-coco-eval` (`640×640`, `max_det=100`, `conf>=0.001`) trên **NVIDIA GeForce RTX 5060**:

| Mô hình / Engine | mAP@50 (TEST) | mAP@50:95 (TEST) | Best F1 (TEST) | mAP@50 (VAL) | Tốc độ (FPS) | Trọng lượng |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ensemble WBF (4 mô hình)** | **77.48%** | **58.10%** | **77.02%** | **87.94%** | ~17 FPS | 4 weights (91 MB) |
| **D-FINE-n Opt V2** (Transformer) | **74.94%** | **54.45%** | 73.70% | 83.50% | 50.1 FPS | 58.04 MB (3.74M) |
| **YOLOv8n Opt V2** (CNN Nano) | 72.87% | 53.02% | **75.79%** | 81.90% | 104.2 FPS | 6.23 MB (3.14M) |
| **YOLOv8s Opt V2** (CNN Small) | 69.01% | 49.50% | 72.98% | 82.31% | **114.8 FPS** | 21.51 MB (11.14M) |
| **YOLO26n Opt V2** (NMS-free) | 68.32% | 48.50% | 74.61% | 81.40% | 88.0 FPS | **5.24 MB** (2.54M) |

---

## 3. Khởi chạy nhanh

### Cách A — Chạy Local (Windows GPU / CPU)
```powershell
.\setup_env.ps1      # Tạo .venv & build 2 frontend
.\start_all.ps1      # Chạy đồng thời cổng 8000 & 8001
```

### Cách B — Mở 2 link HTTPS công khai dùng GPU máy tính (Cloudflare Tunnel)
```powershell
.\publish_tunnel.ps1
```

### Cách C — Chạy bằng Docker Compose (Đa người dùng)
```bash
docker compose up --build -d
```

### Cách D — Deploy Cloud 24/7 Miễn phí (Hugging Face Spaces — 16 GB RAM)
Xem hướng dẫn chi tiết từng bước tại **[`DEPLOY_GUIDE.md`](DEPLOY_GUIDE.md)** (hỗ trợ trực tiếp `Dockerfile.compare` và `Dockerfile.pcb_app`).

---

## 4. Cấu trúc Repository
- `web_compare/` — Backend FastAPI + Frontend React/Vite (Web so sánh 4 mô hình AI).
- `web_pcb_app/` — Backend FastAPI + Frontend React/Vite (Ứng dụng kiểm định PCB AOI).
- `external/DFINE/` — Mã nguồn & cấu hình kiến trúc D-FINE-n.
- `results/*/pcb_*_opt_v2/` — 4 file trọng số Opt V2 (`best.pt`, `best_stg1.pth`), logs và biểu đồ huấn luyện.
- `results/comparison/unified_benchmark.json` — Kết quả đánh giá COCO hợp nhất của 4 mô hình + Ensemble WBF.
- `demo_samples/` — Bộ 52 ảnh mẫu PCB (34 test + 18 val) phủ đủ 8 lớp lỗi để trải nghiệm ngay trên Cloud.
- `src/` & `configs/` — Mã nguồn tiền xử lý, tối ưu dữ liệu Opt V2 và đánh giá mô hình.
