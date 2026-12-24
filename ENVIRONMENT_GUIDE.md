# Hướng dẫn Môi trường & Khởi chạy — PCB-IND v4

Dự án sử dụng **1 môi trường Python ảo thống nhất** (`.venv` tại thư mục gốc, kế thừa PyTorch CUDA GPU sẵn có) cùng **2 ứng dụng web độc lập**:

| Ứng dụng | Cổng | Địa chỉ | Thư mục |
| :--- | :---: | :--- | :--- |
| **Web So sánh 3 mô hình AI** (`YOLO26n` · `YOLOv8n` · `D-FINE-n`) | `8000` | http://127.0.0.1:8000 | `web_compare/` |
| **Web Ứng dụng phân biệt lỗi PCB (AOI Inspector)** | `8001` | http://127.0.0.1:8001 | `web_pcb_app/` |

## 1. Xây dựng lại toàn bộ môi trường (1 lệnh)
```powershell
.\setup_env.ps1
```
Để cài lại sạch cả `node_modules` của 2 frontend:
```powershell
.\setup_env.ps1 -CleanFrontend
```

## 2. Kiểm tra sức khỏe môi trường
```powershell
.\.venv\Scripts\python.exe .\check_env.py
```

## 3. Khởi chạy / Dừng ứng dụng
- **Chạy đồng thời cả 2 web:**
  ```powershell
  .\start_all.ps1
  ```
- **Dừng cả 2 web:**
  ```powershell
  .\stop_all.ps1
  ```
- **Chạy riêng từng web (chế độ xem log trực tiếp):**
  ```powershell
  .\web_compare\start.ps1
  .\web_pcb_app\start.ps1
  ```

## 4. Chạy lại Benchmark hợp nhất 3 mô hình (tùy chọn)
```powershell
.\.venv\Scripts\python.exe -m web_compare.backend.benchmark
```
Kết quả lưu tại `results/comparison/unified_benchmark.json`.
