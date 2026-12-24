from __future__ import annotations

import csv
import io
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image as ReportImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .db import REPORTS_DIR, ROOT
from .knowledge import DEFECT_BY_NAME

DARK = colors.HexColor("#0f172a")
TEAL = colors.HexColor("#0d9488")
RED = colors.HexColor("#dc2626")
AMBER = colors.HexColor("#d97706")
GREEN = colors.HexColor("#059669")
GREY = colors.HexColor("#64748b")
BORDER = colors.HexColor("#cbd5e1")
LIGHT = colors.HexColor("#f8fafc")


def _fonts() -> tuple[str, str]:
    candidates = [
        (Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")),
        (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")),
        (Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"), Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")),
    ]
    for n, b in candidates:
        if n.is_file() and b.is_file():
            if "AOIFont" not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont("AOIFont", str(n)))
            if "AOIFontB" not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont("AOIFontB", str(b)))
            return "AOIFont", "AOIFontB"
    return "Helvetica", "Helvetica-Bold"


FONT, FONT_B = _fonts()


def _img(path: Path, max_w: float, max_h: float):
    if not path.is_file():
        return None
    try:
        with PILImage.open(path) as im:
            w, h = im.size
        s = min(max_w / w, max_h / h, 1.0)
        return ReportImage(str(path), width=w * s, height=h * s)
    except Exception:
        return None


def _verdict_color(v: str):
    if v == "PASS":
        return GREEN
    if v == "WARNING":
        return AMBER
    return RED


def export_csv(records: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow([
        "id",
        "created_at",
        "source_name",
        "engine",
        "mode",
        "verdict",
        "max_severity",
        "total_defects",
        "defect_types",
        "avg_confidence",
        "latency_ms",
        "mouse_bite",
        "missing_copper",
        "scratch",
        "spurious_copper",
        "copper_burr",
        "stain",
        "short",
        "open",
    ])
    for r in records:
        c = r.get("counts", {})
        w.writerow([
            r.get("id", ""),
            r.get("created_at", ""),
            r.get("source_name", ""),
            r.get("engine", ""),
            r.get("mode", ""),
            r.get("verdict", ""),
            r.get("max_severity", ""),
            r.get("total_defects", 0),
            r.get("defect_types", 0),
            r.get("avg_confidence", 0),
            r.get("latency_ms", 0),
            c.get("mouse_bite", 0),
            c.get("missing_copper", 0),
            c.get("scratch", 0),
            c.get("spurious_copper", 0),
            c.get("copper_burr", 0),
            c.get("stain", 0),
            c.get("short", 0),
            c.get("open", 0),
        ])
    return buf.getvalue()


def create_single_pdf(record: dict[str, Any]) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / f"pcb_aoi_{record['id']}.pdf"
    base = getSampleStyleSheet()
    title_s = ParagraphStyle("T", parent=base["Title"], fontName=FONT_B, fontSize=18, textColor=DARK, spaceAfter=4)
    sub_s = ParagraphStyle("S", parent=base["Normal"], fontName=FONT, fontSize=9, textColor=GREY, spaceAfter=10)
    h_s = ParagraphStyle("H", parent=base["Heading2"], fontName=FONT_B, fontSize=10.5, textColor=TEAL, spaceBefore=10, spaceAfter=5)
    c_s = ParagraphStyle("C", parent=base["Normal"], fontName=FONT, fontSize=8, textColor=DARK)
    ch_s = ParagraphStyle("CH", parent=base["Normal"], fontName=FONT_B, fontSize=8, textColor=colors.white)

    vi = record.get("verdict_info", {})
    verdict = record.get("verdict", "PASS")
    vc = _verdict_color(verdict)

    story: list[Any] = [
        Paragraph("PHIẾU KIỂM TRA & PHÂN BIỆT LỖI PCB (AOI)", title_s),
        Paragraph(f"Mã phiếu: {record.get('id','')}  |  Ngày xuất: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", sub_s),
    ]

    verdict_tbl = Table(
        [[Paragraph(f"<b>KẾT LUẬN: {escape(vi.get('verdict_vi', verdict))}</b><br/>{escape(vi.get('reason',''))}", ParagraphStyle("V", fontName=FONT, fontSize=9.5, textColor=colors.white, leading=13))]],
        colWidths=[175 * mm],
    )
    verdict_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), vc),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(verdict_tbl)
    story.append(Spacer(1, 4 * mm))

    meta = [
        [Paragraph("Tên ảnh PCB", c_s), Paragraph(escape(str(record.get("source_name", ""))), c_s)],
        [Paragraph("Thời gian kiểm tra", c_s), Paragraph(escape(str(record.get("created_at", ""))), c_s)],
        [Paragraph("Mô hình AI", c_s), Paragraph(f"{escape(str(record.get('engine','')))} ({escape(str(record.get('mode','')))})", c_s)],
        [Paragraph("Tổng lỗi / Conf TB / Độ trễ", c_s), Paragraph(f"{record.get('total_defects',0)} lỗi  |  {record.get('avg_confidence',0)*100:.1f}%  |  {record.get('latency_ms',0):.2f} ms", c_s)],
        [Paragraph("Khuyến nghị xử lý", c_s), Paragraph(escape(str(vi.get("recommendation", ""))), c_s)],
    ]
    mt = Table(meta, colWidths=[48 * mm, 127 * mm])
    mt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(mt)

    story.append(Paragraph("01 / ẢNH GỐC VÀ ẢNH PHÁT HIỆN LỖI", h_s))
    orig_p = ROOT / record["original_path"] if record.get("original_path") else Path("")
    ann_p = ROOT / record["annotated_path"] if record.get("annotated_path") else Path("")
    img_row = [
        [Paragraph("Ảnh PCB gốc", c_s), Paragraph("Kết quả phân biệt lỗi AI", c_s)],
        [_img(orig_p, 82 * mm, 66 * mm) or Paragraph("Không có ảnh", c_s), _img(ann_p, 82 * mm, 66 * mm) or Paragraph("Không có ảnh", c_s)],
    ]
    it = Table(img_row, colWidths=[87.5 * mm, 87.5 * mm])
    it.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("ALIGN", (0, 1), (-1, 1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(it)

    story.append(Paragraph("02 / CHI TIẾT TỪNG KHUYẾT TẬT PHÁT HIỆN", h_s))
    rows = [[
        Paragraph("#", ch_s),
        Paragraph("Loại lỗi", ch_s),
        Paragraph("Mức độ", ch_s),
        Paragraph("Độ tin cậy", ch_s),
        Paragraph("Tọa độ BBox", ch_s),
    ]]
    dets = record.get("detections", [])
    if not dets:
        rows.append([Paragraph("-", c_s), Paragraph("Không phát hiện lỗi", c_s), Paragraph("-", c_s), Paragraph("-", c_s), Paragraph("-", c_s)])
    else:
        for i, d in enumerate(dets, 1):
            kb = DEFECT_BY_NAME.get(d["class_name"], {})
            bb = ", ".join(f"{x:.1f}" for x in d.get("bbox", []))
            rows.append([
                Paragraph(str(i), c_s),
                Paragraph(f"{escape(d['class_name'])}<br/><font size='6.5' color='#64748b'>{escape(kb.get('label_vi',''))}</font>", c_s),
                Paragraph(escape(kb.get("severity_vi", "—")), c_s),
                Paragraph(f"{d['confidence']*100:.1f}%", c_s),
                Paragraph(f"[{bb}]", c_s),
            ])
    dt = Table(rows, colWidths=[10 * mm, 56 * mm, 35 * mm, 24 * mm, 50 * mm])
    dt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), DARK),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(dt)

    doc = SimpleDocTemplate(
        str(out),
        pagesize=A4,
        leftMargin=17 * mm,
        rightMargin=17 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )
    doc.build(story)
    return out
