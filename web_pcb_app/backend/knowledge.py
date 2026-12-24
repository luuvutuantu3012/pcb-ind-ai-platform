from __future__ import annotations

from typing import Any

# Industrial PCB defect knowledge base (Vietnamese + English standard AOI terminology)
DEFECT_KB: list[dict[str, Any]] = [
    {
        "id": 0,
        "name": "mouse_bite",
        "label_vi": "Gặm chuột (Khuyết mép đồng)",
        "severity": "major",
        "severity_vi": "Trung bình - Nặng",
        "color": "#e11d48",
        "description": "Các vết lõm, khuyết nhỏ dạng cung tròn hoặc răng cưa ăn vào mép đường mạch đồng.",
        "visual_signs": [
            "Đường viền đồng bị ăn khuyết hình bán nguyệt ở cạnh.",
            "Chiều rộng đường mạch tại vị trí lỗi bị thu hẹp rõ rệt.",
            "Thường xuất hiện dọc biên đường dẫn mảnh.",
        ],
        "distinguish_from": "Khác với `open` (hở mạch hoàn toàn — `mouse_bite` chỉ khuyết một phần mép, chưa đứt hẳn). Khác với `missing_copper` thường ở mảng đồng lớn hoặc mất hẳn một vùng rộng.",
        "root_causes": [
            "Bám bọt khí hoặc lỗi phim/photoresist trong quá trình ăn mòn (etching).",
            "Ăn mòn quá mức (over-etching) cục bộ.",
            "Xước cơ học làm bong lớp mặt nạ bảo vệ trước khi ăn mòn.",
        ],
        "action": "Đo lại độ rộng đường mạch còn lại; nếu giảm > 20–30% độ rộng danh định hoặc nằm trên đường nguồn/tốc độ cao thì loại bỏ (NG).",
    },
    {
        "id": 1,
        "name": "missing_copper",
        "label_vi": "Thiếu đồng",
        "severity": "major",
        "severity_vi": "Trung bình - Nặng",
        "color": "#ea580c",
        "description": "Một vùng diện tích đồng bị thiếu hoặc mất trên pad, mảng đồng (pour) hoặc đường mạch so với thiết kế.",
        "visual_signs": [
            "Lộ nền sợi thủy tinh/nhựa FR4 sáng màu ở nơi đáng ra có đồng.",
            "Hình dạng khuyết lớn hơn vết `mouse_bite`, có thể ở giữa vùng đồng (lỗ trống/void).",
        ],
        "distinguish_from": "Khác với `mouse_bite` (vết lõm nhỏ ăn từ mép) và khác với `stain` (bẩn trên bề mặt nhưng lớp đồng bên dưới vẫn còn nguyên).",
        "root_causes": [
            "Bụi bẩn, bọt khí trên bản phim quang khắc (mask/film).",
            "Lớp mạ đồng không đều hoặc bong tróc khi gia công.",
            "Hóa chất ăn mòn đọng cục bộ.",
        ],
        "action": "Kiểm tra ảnh hưởng tới tiết diện dẫn điện và khả năng hàn pad; đánh dấu NG nếu ảnh hưởng vùng tiếp xúc linh kiện hoặc trở kháng.",
    },
    {
        "id": 2,
        "name": "scratch",
        "label_vi": "Trầy xước bề mặt",
        "severity": "minor",
        "severity_vi": "Nhẹ - Cần theo dõi",
        "color": "#ca8a04",
        "description": "Đường vạch mảnh dài do ma sát cơ học quẹt qua bề mặt đồng hoặc lớp phủ bảo vệ.",
        "visual_signs": [
            "Vết hằn thẳng hoặc cong nhẹ, mảnh, chạy chéo qua nhiều vùng.",
            "Độ tương phản khác rõ so với màu nền đồng xung quanh.",
        ],
        "distinguish_from": "Khác với `open` (vết xước mảnh có thể chỉ nằm trên mặt đồng, chưa cắt đứt mạch điện). Khác với `stain` (vết loang không có hướng kéo dài cơ học).",
        "root_causes": [
            "Va chạm giữa các bo mạch khi xếp chồng hoặc vận chuyển.",
            "Đầu dò, kẹp giữ hoặc băng tải AOI bị mài mòn/có ba via.",
            "Thao tác cầm nắm thủ công không dùng khay ESD.",
        ],
        "action": "Quan sát độ sâu vết xước; nếu chạm tới nền FR4 hoặc cắt ngang đường mạch mảnh cần chuyển kiểm tra thông mạch (electrical test).",
    },
    {
        "id": 3,
        "name": "spurious_copper",
        "label_vi": "Thừa đồng (Đốm đồng dư)",
        "severity": "major",
        "severity_vi": "Trung bình - Nặng",
        "color": "#16a34a",
        "description": "Các mảnh hoặc đốm đồng nhỏ còn sót lại ngoài thiết kế trên vùng cách điện giữa các đường mạch.",
        "visual_signs": [
            "Đốm đồng rời rạc nằm trên nền tối/FR4 giữa hai đường dẫn.",
            "Không phải một phần hợp lệ của pad hay đường mạch.",
        ],
        "distinguish_from": "Khác với `short` (`spurious_copper` chưa bắc cầu chạm hẳn vào hai mạch riêng biệt). Khác với `copper_burr` (`copper_burr` thường nhô ra gắn liền vào cạnh đường mạch).",
        "root_causes": [
            "Ăn mòn chưa đủ (under-etching).",
            "Lớp cảm quang (dry film) bị sót hoặc dính tạp chất cản hóa chất ăn mòn.",
        ],
        "action": "Đánh giá khoảng cách cách điện (clearance) tới đường mạch gần nhất; nếu có nguy cơ phóng điện hoặc chạm chập khi hàn thì xử lý/loại bỏ.",
    },
    {
        "id": 4,
        "name": "copper_burr",
        "label_vi": "Ba via đồng (Gai đồng nhô mép)",
        "severity": "minor",
        "severity_vi": "Nhẹ - Cần theo dõi",
        "color": "#0891b2",
        "description": "Phần đồng dư nhỏ nhọn hoặc lồi ra dọc theo biên đường mạch hoặc mép lỗ khoan.",
        "visual_signs": [
            "Mấu nhỏ dính liền với cạnh đường mạch đồng.",
            "Mép đường mạch không thẳng, có gai nhô ra ngoài.",
        ],
        "distinguish_from": "Khác với `spurious_copper` (đốm đồng tách rời trên nền). Khác với `short` (gai đồng chưa nối sang đường mạch kế cận).",
        "root_causes": [
            "Mũi khoan/dao phay cùn khi cắt tách bo (routing/drilling).",
            "Lỗi lộ sáng mép đường mạch khiến ăn mòn không sạch.",
        ],
        "action": "Kiểm tra khoảng cách an toàn điện tới đường kề cạnh; thường có thể cạo sửa cơ học nhẹ hoặc giữ nếu vẫn đạt tiêu chuẩn clearance IPC.",
    },
    {
        "id": 5,
        "name": "stain",
        "label_vi": "Vết bẩn / Ố bề mặt",
        "severity": "minor",
        "severity_vi": "Nhẹ (Thẩm mỹ / Bám dính)",
        "color": "#4f46e5",
        "description": "Vết ố màu, cặn hóa chất, dầu mỡ hoặc oxy hóa loang lổ trên bề mặt đồng hoặc nền mạch.",
        "visual_signs": [
            "Vùng đổi màu mờ, viền không sắc nét như lỗi đồng.",
            "Có thể bao phủ cả vùng đồng lẫn nền FR4 nhưng cấu trúc đồng vẫn liên tục.",
        ],
        "distinguish_from": "Khác với `missing_copper` (lớp đồng thực tế vẫn còn dưới vết bẩn). Khác với `scratch` (không có vệt kéo mảnh sắc cạnh).",
        "root_causes": [
            "Rửa bo (cleaning/rinsing) không sạch sau công đoạn mạ hoặc ăn mòn.",
            "Dấu vân tay, dầu máy hoặc độ ẩm bảo quản gây oxy hóa.",
        ],
        "action": "Làm sạch bằng cồn isopropyl (IPA) và kiểm tra lại dưới AOI. Nếu vết bẩn trên pad hàn gây kém thấm thiếc thì cần xử lý trước khi SMT.",
    },
    {
        "id": 6,
        "name": "short",
        "label_vi": "Chập mạch (Short Circuit)",
        "severity": "critical",
        "severity_vi": "NGHIÊM TRỌNG (NG)",
        "color": "#c026d3",
        "description": "Cầu đồng hoặc dải đồng dư nối liền hai đường mạch/pad lẽ ra phải cách điện với nhau.",
        "visual_signs": [
            "Có cầu nối đồng bắc ngang qua khe hở cách điện giữa 2 đường dẫn.",
            "Phá vỡ tính tách biệt của 2 net mạch kế cận.",
        ],
        "distinguish_from": "Khác với `spurious_copper` (đốm dư chưa nối chạm 2 mạch) và `copper_burr` (chỉ nhô từ 1 bên, chưa chạm bên kia).",
        "root_causes": [
            "Ăn mòn kém nghiêm trọng (severe under-etching).",
            "Bản phim quang khắc bị trầy/bụi gây lộ đồng sai vị trí.",
            "Rò hóa chất mạ hoặc mảnh vụn kim loại bám dính.",
        ],
        "action": "LOẠI BỎ NGAY (NG) hoặc chuyển trạm sửa mạch chuyên dụng (cut trace) và bắt buộc kiểm tra điện thông mạch/cách điện (E-Test).",
    },
    {
        "id": 7,
        "name": "open",
        "label_vi": "Hở mạch (Open Circuit)",
        "severity": "critical",
        "severity_vi": "NGHIÊM TRỌNG (NG)",
        "color": "#dc2626",
        "description": "Đường mạch đồng bị đứt gãy hoàn toàn tạo khe hở mất kết nối điện.",
        "visual_signs": [
            "Một đường dẫn liên tục bị cắt ngang, lộ nền FR4 tách đôi hai đầu.",
            "Khoảng đứt cắt qua toàn bộ bề rộng đường mạch.",
        ],
        "distinguish_from": "Khác với `mouse_bite` (mới ăn khuyết một phần mép, vẫn còn đồng nối qua) và `scratch` (xước trên bề mặt chưa chắc đứt hoàn toàn).",
        "root_causes": [
            "Ăn mòn quá mức làm đứt đường mạch siêu mảnh.",
            "Bụi/xước nặng trên phim quang khắc gây mất đoạn đồng.",
            "Vết nứt hoặc gãy cơ học trong quá trình ép/gia công.",
        ],
        "action": "LOẠI BỎ NGAY (NG) — lỗi chức năng nghiêm trọng khiến mạch ngừng hoạt động. Bắt buộc xác nhận bằng kiểm tra điện (E-Test).",
    },
]

DEFECT_BY_NAME: dict[str, dict[str, Any]] = {d["name"]: d for d in DEFECT_KB}
DEFECT_BY_ID: dict[int, dict[str, Any]] = {d["id"]: d for d in DEFECT_KB}

SEVERITY_SCORE = {"critical": 3, "major": 2, "minor": 1}


def evaluate_verdict(detections: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute industrial AOI Pass / Warning / Fail verdict based on defect severity."""
    if not detections:
        return {
            "verdict": "PASS",
            "verdict_vi": "ĐẠT CHUẨN (PASS)",
            "max_severity": "none",
            "severity_counts": {"critical": 0, "major": 0, "minor": 0},
            "reason": "Không phát hiện khuyết tật nào ở ngưỡng độ tin cậy đã chọn.",
            "recommendation": "Cho phép chuyển sang công đoạn tiếp theo.",
        }

    sev_counts = {"critical": 0, "major": 0, "minor": 0}
    critical_classes: set[str] = set()
    major_classes: set[str] = set()

    for d in detections:
        kb = DEFECT_BY_NAME.get(d["class_name"])
        sev = kb["severity"] if kb else "minor"
        sev_counts[sev] += 1
        if sev == "critical":
            critical_classes.add(d["class_name"])
        elif sev == "major":
            major_classes.add(d["class_name"])

    if sev_counts["critical"] > 0:
        return {
            "verdict": "FAIL",
            "verdict_vi": "LOẠI BỎ / NG (FAIL)",
            "max_severity": "critical",
            "severity_counts": sev_counts,
            "reason": f"Phát hiện {sev_counts['critical']} lỗi NGHIÊM TRỌNG ({', '.join(sorted(critical_classes))}).",
            "recommendation": "Chặn bo mạch khỏi dây chuyền ngay và chuyển kiểm tra điện (E-Test) / sửa chữa.",
        }
    if sev_counts["major"] > 0:
        return {
            "verdict": "FAIL",
            "verdict_vi": "KHÔNG ĐẠT (NG)",
            "max_severity": "major",
            "severity_counts": sev_counts,
            "reason": f"Phát hiện {sev_counts['major']} lỗi mức Trung bình–Nặng ({', '.join(sorted(major_classes))}).",
            "recommendation": "Đánh giá kỹ độ rộng đường mạch/khoảng cách cách điện bằng kính hiển vi hoặc loại bỏ.",
        }
    return {
        "verdict": "WARNING",
        "verdict_vi": "CẢNH BÁO (KIỂM TRA LẠI)",
        "max_severity": "minor",
        "severity_counts": sev_counts,
        "reason": f"Phát hiện {sev_counts['minor']} lỗi mức nhẹ (trầy xước / ba via / vết bẩn).",
        "recommendation": "Chuyển kỹ thuật viên AOI xem xét lại hoặc vệ sinh bề mặt (IPA) rồi quét lại.",
    }
