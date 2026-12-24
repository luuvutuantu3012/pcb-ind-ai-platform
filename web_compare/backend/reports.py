from __future__ import annotations

import csv
import io
import json
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .config import COMPARISON_REPORTS_DIR, MODEL_ORDER

DARK = colors.HexColor("#0f172a")
CYAN = colors.HexColor("#06b6d4")
VIOLET = colors.HexColor("#8b5cf6")
AMBER = colors.HexColor("#f59e0b")
GREY = colors.HexColor("#64748b")
BORDER = colors.HexColor("#cbd5e1")
LIGHT_BG = colors.HexColor("#f8fafc")


def _register_fonts() -> tuple[str, str]:
    candidates = [
        (Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")),
        (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")),
        (Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"), Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")),
    ]
    for normal, bold in candidates:
        if normal.is_file() and bold.is_file():
            if "VNFont" not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont("VNFont", str(normal)))
            if "VNFontBold" not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont("VNFontBold", str(bold)))
            return "VNFont", "VNFontBold"
    return "Helvetica", "Helvetica-Bold"


FONT, FONT_BOLD = _register_fonts()


def export_csv(records: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "id",
        "created_at",
        "source_name",
        "mode",
        "split_name",
        "conf",
        "iou",
        "fastest_model",
        "avg_agreement",
        "gt_count",
        "YOLO26n_dets",
        "YOLO26n_latency_ms",
        "YOLO26n_avg_conf",
        "YOLOv8n_dets",
        "YOLOv8n_latency_ms",
        "YOLOv8n_avg_conf",
        "YOLOv8s_dets",
        "YOLOv8s_latency_ms",
        "YOLOv8s_avg_conf",
        "D-FINE-n_dets",
        "D-FINE-n_latency_ms",
        "D-FINE-n_avg_conf",
    ])
    for r in records:
        models = r.get("models", {})
        row = [
            r.get("id", ""),
            r.get("created_at", ""),
            r.get("source_name", ""),
            r.get("mode", ""),
            r.get("split_name", ""),
            r.get("conf_threshold", ""),
            r.get("iou_threshold", ""),
            r.get("fastest_model", ""),
            r.get("avg_agreement", ""),
            r.get("gt_count", ""),
        ]
        for mid in MODEL_ORDER:
            m = models.get(mid, {})
            s = m.get("summary", {})
            row.extend([
                s.get("total_detections", ""),
                m.get("latency_ms", ""),
                s.get("avg_confidence", ""),
            ])
        writer.writerow(row)
    return buf.getvalue()


def export_markdown(record: dict[str, Any]) -> str:
    lines = [
        f"# Báo cáo so sánh 4 mô hình AI — `{record.get('source_name', '')}`",
        "",
        f"- **Mã phiên:** `{record.get('id', '')}`",
        f"- **Thời gian:** {record.get('created_at', '')}",
        f"- **Chế độ:** `{record.get('mode', '')}` | **Conf:** {record.get('conf_threshold')} | **IoU:** {record.get('iou_threshold')} | **ImgSz:** {record.get('imgsz')}",
        f"- **Kích thước ảnh:** {record.get('image_width')} × {record.get('image_height')} px",
        f"- **Nhanh nhất:** **{record.get('fastest_model', 'N/A')}** | **Độ đồng thuận TB:** {(record.get('avg_agreement') or 0) * 100:.1f}%",
        "",
        "## Kết quả so sánh song song",
        "",
        "| Mô hình | Số lỗi phát hiện | Loại lỗi | Conf TB | Độ trễ (ms) | FPS | Thiết bị |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    models = record.get("models", {})
    for mid in MODEL_ORDER:
        m = models.get(mid)
        if not m:
            continue
        s = m.get("summary", {})
        lines.append(
            f"| **{mid}** | {s.get('total_detections', 0)} | {s.get('defect_types', 0)} | "
            f"{s.get('avg_confidence', 0) * 100:.1f}% | {m.get('latency_ms', 0):.2f} | "
            f"{m.get('fps', 0):.1f} | {m.get('device', '')} |"
        )

    gt_eval = (record.get("summary") or {}).get("gt_eval")
    if gt_eval:
        lines.extend([
            "",
            "## Đánh giá với nhãn gốc (Ground Truth)",
            "",
            "| Mô hình | TP | FP | FN | Precision | Recall | F1 | IoU TB |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for mid in MODEL_ORDER:
            g = gt_eval.get(mid)
            if not g:
                continue
            p = f"{g['precision']*100:.1f}%" if g.get("precision") is not None else "N/A"
            rc = f"{g['recall']*100:.1f}%" if g.get("recall") is not None else "N/A"
            f1 = f"{g['f1']*100:.1f}%" if g.get("f1") is not None else "N/A"
            iou_s = f"{g['avg_iou']*100:.1f}%" if g.get("avg_iou") is not None else "N/A"
            lines.append(f"| **{mid}** | {g['tp']} | {g['fp']} | {g['fn']} | {p} | {rc} | {f1} | {iou_s} |")

    lines.extend([
        "",
        "## Chi tiết hộp giới hạn (Bounding Boxes)",
        "",
    ])
    for mid in MODEL_ORDER:
        m = models.get(mid)
        if not m:
            continue
        lines.append(f"### {mid}")
        dets = m.get("detections", [])
        if not dets:
            lines.append("_Không phát hiện lỗi ở ngưỡng confidence hiện tại._")
        else:
            lines.append("| # | Loại lỗi | Confidence | BBox (x1, y1, x2, y2) |")
            lines.append("| :---: | :--- | :---: | :--- |")
            for idx, d in enumerate(dets, 1):
                bb = ", ".join(str(x) for x in d["bbox"])
                lines.append(f"| {idx} | `{d['class_name']}` | {d['confidence']*100:.1f}% | [{bb}] |")
        lines.append("")

    return "\n".join(lines)


def create_comparison_pdf(record: dict[str, Any]) -> Path:
    COMPARISON_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = COMPARISON_REPORTS_DIR / f"comparison_{record['id']}.pdf"

    base = getSampleStyleSheet()
    title_st = ParagraphStyle("T", parent=base["Title"], fontName=FONT_BOLD, fontSize=18, textColor=DARK, spaceAfter=4)
    sub_st = ParagraphStyle("S", parent=base["Normal"], fontName=FONT, fontSize=9, textColor=GREY, spaceAfter=12)
    h_st = ParagraphStyle("H", parent=base["Heading2"], fontName=FONT_BOLD, fontSize=11, textColor=DARK, spaceBefore=10, spaceAfter=6)
    cell = ParagraphStyle("C", parent=base["Normal"], fontName=FONT, fontSize=8, textColor=DARK)
    cell_h = ParagraphStyle("CH", parent=base["Normal"], fontName=FONT_BOLD, fontSize=8, textColor=colors.white)

    story: list[Any] = [
        Paragraph("BÁO CÁO SO SÁNH 4 MÔ HÌNH AI — PCB-IND v4", title_st),
        Paragraph(f"YOLO26n  •  YOLOv8n  •  YOLOv8s  •  D-FINE-n   |   Xuất lúc: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", sub_st),
    ]

    meta = [
        [Paragraph("Mã phiên", cell), Paragraph(escape(str(record.get("id", ""))), cell)],
        [Paragraph("Ảnh nguồn", cell), Paragraph(escape(str(record.get("source_name", ""))), cell)],
        [Paragraph("Thời gian", cell), Paragraph(escape(str(record.get("created_at", ""))), cell)],
        [
            Paragraph("Cấu hình suy luận", cell),
            Paragraph(
                f"Mode={escape(str(record.get('mode','')))} | Conf={record.get('conf_threshold')} | "
                f"IoU={record.get('iou_threshold')} | ImgSz={record.get('imgsz')}",
                cell,
            ),
        ],
        [Paragraph("Mô hình nhanh nhất", cell), Paragraph(escape(str(record.get("fastest_model", "N/A"))), cell)],
        [
            Paragraph("Độ đồng thuận TB", cell),
            Paragraph(f"{(record.get('avg_agreement') or 0) * 100:.1f}%", cell),
        ],
    ]
    t_meta = Table(meta, colWidths=[45 * mm, 130 * mm])
    t_meta.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t_meta)

    story.append(Paragraph("01 / BẢNG SO SÁNH TỔNG QUAN", h_st))
    rows = [[
        Paragraph("Mô hình", cell_h),
        Paragraph("Số lỗi", cell_h),
        Paragraph("Loại lỗi", cell_h),
        Paragraph("Conf TB", cell_h),
        Paragraph("Độ trễ (ms)", cell_h),
        Paragraph("FPS", cell_h),
    ]]
    models = record.get("models", {})
    for mid in MODEL_ORDER:
        m = models.get(mid)
        if not m:
            continue
        s = m.get("summary", {})
        rows.append([
            Paragraph(escape(mid), cell),
            Paragraph(str(s.get("total_detections", 0)), cell),
            Paragraph(str(s.get("defect_types", 0)), cell),
            Paragraph(f"{s.get('avg_confidence', 0) * 100:.1f}%", cell),
            Paragraph(f"{m.get('latency_ms', 0):.2f}", cell),
            Paragraph(f"{m.get('fps', 0):.1f}", cell),
        ])
    t = Table(rows, colWidths=[35 * mm, 25 * mm, 25 * mm, 30 * mm, 35 * mm, 25 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), DARK),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t)

    gt_eval = (record.get("summary") or {}).get("gt_eval")
    if gt_eval:
        story.append(Paragraph("02 / SO SÁNH VỚI GROUND TRUTH", h_st))
        grows = [[
            Paragraph("Mô hình", cell_h),
            Paragraph("TP", cell_h),
            Paragraph("FP", cell_h),
            Paragraph("FN", cell_h),
            Paragraph("Precision", cell_h),
            Paragraph("Recall", cell_h),
            Paragraph("F1", cell_h),
            Paragraph("IoU TB", cell_h),
        ]]
        for mid in MODEL_ORDER:
            g = gt_eval.get(mid)
            if not g:
                continue
            grows.append([
                Paragraph(escape(mid), cell),
                Paragraph(str(g["tp"]), cell),
                Paragraph(str(g["fp"]), cell),
                Paragraph(str(g["fn"]), cell),
                Paragraph(f"{g['precision']*100:.1f}%" if g.get("precision") is not None else "N/A", cell),
                Paragraph(f"{g['recall']*100:.1f}%" if g.get("recall") is not None else "N/A", cell),
                Paragraph(f"{g['f1']*100:.1f}%" if g.get("f1") is not None else "N/A", cell),
                Paragraph(f"{g['avg_iou']*100:.1f}%" if g.get("avg_iou") is not None else "N/A", cell),
            ])
        tg = Table(grows, colWidths=[30 * mm, 16 * mm, 16 * mm, 16 * mm, 24 * mm, 24 * mm, 24 * mm, 25 * mm])
        tg.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), DARK),
            ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(tg)

    story.append(Spacer(1, 6 * mm))
    story.append(Paragraph("Lưu ý: Báo cáo được tạo tự động từ hệ thống AI Comparison Lab (PCB-IND v4).", sub_st))

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=17 * mm,
        rightMargin=17 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=f"AI Comparison Report - {record.get('id', '')}",
    )
    doc.build(story)
    return out_path


def create_benchmark_markdown(bench: dict[str, Any]) -> str:
    lines = [
        "# Báo cáo Benchmark Hợp nhất — 4 Mô hình AI (PCB-IND v4)",
        "",
        f"- **Thời gian tạo:** {bench.get('generated_at', '')}",
        f"- **Giao thức:** {bench.get('protocol', '')}",
        f"- **Phần cứng:** {bench.get('gpu_name', '')} | PyTorch {bench.get('torch_version', '')}",
        "",
    ]
    for split, sdata in (bench.get("splits") or {}).items():
        lines.extend([
            f"## Tập `{split.upper()}`",
            "",
            "| Mô hình | mAP@50 | mAP@50:95 | mAP@75 | AR@100 | F1@0.25 | Best F1 | Latency (ms) | FPS | Params | Size (MB) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for mid in MODEL_ORDER:
            m = sdata.get(mid)
            if not m:
                continue
            lines.append(
                f"| **{mid}** | {m['map50']*100:.2f}% | {m['map50_95']*100:.2f}% | {m['map75']*100:.2f}% | "
                f"{m['ar100']*100:.2f}% | {m['metrics_conf_025']['f1']*100:.2f}% | {m['metrics_best_f1']['f1']*100:.2f}% | "
                f"{m['latency_ms_mean']:.2f} | {m['fps']:.1f} | {m['n_parameters']/1e6:.2f}M | {m['weights_size_mb']:.2f} |"
            )
        ens = (bench.get("ensemble_wbf") or {}).get(split)
        if ens:
            lines.append(
                f"| **Ensemble WBF (3 models)** | **{ens['map50']*100:.2f}%** | **{ens['map50_95']*100:.2f}%** | **{ens['map75']*100:.2f}%** | "
                f"{ens['ar100']*100:.2f}% | {ens['metrics_conf_025']['f1']*100:.2f}% | **{ens['metrics_best_f1']['f1']*100:.2f}%** | "
                f"{ens['latency_ms_mean']:.2f} | {ens['fps']:.1f} | {ens['n_parameters']/1e6:.2f}M | {ens['weights_size_mb']:.2f} |"
            )
        lines.append("")
    return "\n".join(lines)
