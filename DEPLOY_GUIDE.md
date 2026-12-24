# Hướng dẫn Đưa 2 Trang Web PCB-IND Lên Mạng & Đẩy Lên GitHub

Tài liệu này hướng dẫn đầy đủ **3 phương thức** giúp nhiều người cùng truy cập 2 trang web (**PCB-IND AI Compare** và **PCB AOI Inspector**) và đẩy toàn bộ mã nguồn + 4 mô hình Opt V2 lên GitHub sạch gọn.

---

## Phần 1: Đẩy dự án lên GitHub

Repository đã được tối ưu `.gitignore` sẵn (loại bỏ toàn bộ dataset gốc hàng GB, `.venv`, `node_modules`, checkpoint cũ), chỉ giữ lại mã nguồn, giao diện, bộ ảnh `demo_samples/` và **4 file trọng số Opt V2** (~91 MB, file lớn nhất `58 MB` — hoàn toàn dưới giới hạn `100 MB/file` của GitHub).

1. Đăng nhập GitHub tại `https://github.com/new` (tài khoản `luuvutuantu3012`).
2. Tạo một Repository trống (ví dụ: `pcb-ind-ai-platform`), **không tick** README / `.gitignore`.
3. Mở PowerShell tại thư mục dự án và chạy 2 lệnh:
```powershell
git remote add origin https://github.com/luuvutuantu3012/pcb-ind-ai-platform.git
git push -u origin main
```
*(Nếu dùng tên repo khác, chỉ cần thay `pcb-ind-ai-platform` bằng tên repo bạn vừa tạo).*

---

## Phần 2: Chia sẻ ngay bằng GPU RTX 5060 (Cloudflare Tunnel — Miễn phí)

Phù hợp cho **bảo vệ đồ án, demo trực tiếp trên lớp, hoặc gửi link cho nhóm test** với tốc độ GPU RTX 5060 (~10–58 ms/ảnh) mà không cần mở port modem:

```powershell
.\publish_tunnel.ps1
```
Script sẽ tự động:
1. Khởi chạy 2 backend FastAPI (`8000` & `8001`) nếu chưa chạy.
2. Mở 2 đường hầm HTTPS bảo mật `https://xxxx.trycloudflare.com` cho 2 trang web.
3. Hiển thị trực tiếp 2 link công khai để bạn gửi cho bất kỳ ai truy cập từ điện thoại/laptop.

> **Lưu ý:** Backend đã bật chế độ **SQLite WAL** (tránh khóa database) và **Inference Thread Lock** (xếp hàng an toàn khi nhiều người bấm phân tích cùng lúc).

---

## Phần 3: Deploy Cloud 24/7 Miễn phí (Hugging Face Spaces — 16 GB RAM)

Vì cả 2 trang web đều chạy **PyTorch + YOLO + D-FINE thật**, các nền tảng tĩnh (GitHub Pages/Vercel) hoặc RAM thấp (Render Free 512 MB) sẽ không đủ bộ nhớ. **Hugging Face Spaces (Docker SDK — Free CPU Basic: 2 vCPU, 16 GB RAM)** là lựa chọn miễn phí tốt nhất để web hoạt động 24/7 ngay cả khi bạn tắt máy tính.

### Bước 1: Tạo Space 1 — Web So sánh 4 Mô hình (`pcb-ai-compare`)
1. Vào `https://huggingface.co/new-space`.
2. Đặt tên: `pcb-ai-compare`, chọn **SDK = Docker (Blank)**, **Hardware = CPU basic (Free — 16 GB RAM)** → **Create Space**.
3. Clone Space đó hoặc đẩy từ máy bằng Git:
```powershell
# Cách đơn giản nhất: tạo nhánh deploy có file Dockerfile từ Dockerfile.compare
Copy-Item Dockerfile.compare Dockerfile
```
Hoặc trong thư mục dự án, đẩy nhánh `hf-compare` lên Space (chỉ cần đổi tên `Dockerfile.compare` → `Dockerfile` ở root của Space).
4. Trong tab **Settings → Variables and secrets** của Space 1, thêm biến môi trường (sau khi có link Space 2):
   - `PCB_APP_URL` = `https://<username>-pcb-aoi-inspector.hf.space`

### Bước 2: Tạo Space 2 — Ứng dụng Kiểm tra PCB AOI (`pcb-aoi-inspector`)
1. Vào `https://huggingface.co/new-space`.
2. Đặt tên: `pcb-aoi-inspector`, chọn **SDK = Docker (Blank)**, **Hardware = CPU basic (Free — 16 GB RAM)** → **Create Space**.
3. Dùng `Dockerfile.pcb_app` làm `Dockerfile` ở root của Space 2.
4. Trong **Settings → Variables and secrets** của Space 2, thêm biến môi trường:
   - `COMPARE_APP_URL` = `https://<username>-pcb-ai-compare.hf.space`

Sau khi build xong (~4–6 phút lần đầu), bạn sẽ có **2 tên miền HTTPS vĩnh viễn hoạt động 24/7**:
- `https://<username>-pcb-ai-compare.hf.space`
- `https://<username>-pcb-aoi-inspector.hf.space`

---

## Phần 4: Tự host trên VPS / Docker Desktop

Nếu có VPS Linux hoặc muốn chạy thử container cục bộ:
```bash
docker compose up --build -d
```
- Web So sánh AI: `http://localhost:8000`
- Ứng dụng AOI: `http://localhost:8001`
