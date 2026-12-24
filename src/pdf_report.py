
from __future__ import annotations

import json
import re
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as ReportImage,
    PageBreak,
    KeepTogether,
)


ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "results" / "reports"

DARK = colors.HexColor("#151a23")
RED = colors.HexColor("#e53946")
LIGHT = colors.HexColor("#edf0f5")
GREY = colors.HexColor("#687386")
BORDER = colors.HexColor("#dce1e8")


# ============================================================
# FONT REGISTRATION
# ============================================================

def register_fonts() -> tuple[str, str]:

    normal_path = Path("C:/Windows/Fonts/arial.ttf")
    bold_path = Path("C:/Windows/Fonts/arialbd.ttf")

    if normal_path.exists() and bold_path.exists():

        if "PCBArial" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(
                TTFont("PCBArial", str(normal_path))
            )

        if "PCBArialBold" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(
                TTFont("PCBArialBold", str(bold_path))
            )

        return "PCBArial", "PCBArialBold"

    return "Helvetica", "Helvetica-Bold"


FONT, FONT_BOLD = register_fonts()


# ============================================================
# STYLES
# ============================================================

def get_styles():

    base = getSampleStyleSheet()

    return {
        "title": ParagraphStyle(
            "PCBTitle",
            parent=base["Title"],
            fontName=FONT_BOLD,
            fontSize=20,
            leading=25,
            textColor=DARK,
            alignment=TA_LEFT,
            spaceAfter=5,
        ),

        "subtitle": ParagraphStyle(
            "PCBSubtitle",
            parent=base["Normal"],
            fontName=FONT,
            fontSize=9,
            leading=13,
            textColor=GREY,
            spaceAfter=14,
        ),

        "heading": ParagraphStyle(
            "PCBHeading",
            parent=base["Heading2"],
            fontName=FONT_BOLD,
            fontSize=11,
            leading=15,
            textColor=RED,
            spaceBefore=12,
            spaceAfter=7,
        ),

        "body": ParagraphStyle(
            "PCBBody",
            parent=base["Normal"],
            fontName=FONT,
            fontSize=8.5,
            leading=12,
            textColor=DARK,
        ),

        "small": ParagraphStyle(
            "PCBSmall",
            parent=base["Normal"],
            fontName=FONT,
            fontSize=7.5,
            leading=10,
            textColor=GREY,
        ),

        "cell": ParagraphStyle(
            "PCBCell",
            parent=base["Normal"],
            fontName=FONT,
            fontSize=7.5,
            leading=10,
        ),

        "cell_header": ParagraphStyle(
            "PCBCellHeader",
            parent=base["Normal"],
            fontName=FONT_BOLD,
            fontSize=7.5,
            leading=10,
            textColor=colors.white,
        ),
    }


# ============================================================
# HELPERS
# ============================================================

def safe_text(value: Any) -> str:
    return escape(str(value if value is not None else ""))


def parse_json(value: Any, default: Any):

    if isinstance(value, (dict, list)):
        return value

    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def record_image_paths(
    record: dict,
    root: Path = ROOT,
):
    annotated = root / record.get("annotated_path", "")
    original = annotated.with_name("original.jpg")

    return original, annotated


def scaled_image(
    image_path: Path,
    max_width: float,
    max_height: float,
):

    if not image_path.is_file():
        return None

    try:
        from PIL import Image as PILImage

        with PILImage.open(image_path) as image:
            width, height = image.size

        if width <= 0 or height <= 0:
            return None

        scale = min(
            max_width / width,
            max_height / height,
            1.0,
        )

        return ReportImage(
            str(image_path),
            width=width * scale,
            height=height * scale,
        )

    except Exception:
        return None


def make_table(
    data,
    widths=None,
    header=True,
):

    table = Table(
        data,
        colWidths=widths,
        repeatRows=1 if header else 0,
        hAlign="LEFT",
    )

    commands = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]

    if header:
        commands.extend([
            ("BACKGROUND", (0, 0), (-1, 0), DARK),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ])

    else:
        commands.append(
            ("BACKGROUND", (0, 0), (-1, -1), colors.whitesmoke)
        )

    table.setStyle(TableStyle(commands))

    return table


# ============================================================
# PDF HEADER AND FOOTER
# ============================================================

def page_decor(canvas, doc):

    canvas.saveState()

    page_width, page_height = A4

    canvas.setFillColor(RED)
    canvas.rect(
        0,
        page_height - 5,
        page_width,
        5,
        fill=1,
        stroke=0,
    )

    canvas.setFont(FONT_BOLD, 8)
    canvas.setFillColor(DARK)
    canvas.drawString(
        18 * mm,
        page_height - 14 * mm,
        "PCB-IND | INTELLIGENT PCB INSPECTION",
    )

    canvas.setStrokeColor(BORDER)
    canvas.line(
        18 * mm,
        14 * mm,
        page_width - 18 * mm,
        14 * mm,
    )

    canvas.setFont(FONT, 7)
    canvas.setFillColor(GREY)

    canvas.drawString(
        18 * mm,
        9 * mm,
        "AI-assisted visual inspection",
    )

    canvas.drawRightString(
        page_width - 18 * mm,
        9 * mm,
        f"Page {doc.page}",
    )

    canvas.restoreState()


def build_document(output_path: str | Path, story):

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    document = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=23 * mm,
        bottomMargin=21 * mm,
        title="PCB-IND Inspection Report",
        author="PCB-IND Research Project",
    )

    document.build(
        story,
        onFirstPage=page_decor,
        onLaterPages=page_decor,
    )

    return output_path


# ============================================================
# INSPECTION REPORT CONTENT
# ============================================================

def append_record_content(
    story: list,
    record: dict,
    styles: dict,
    root: Path = ROOT,
    show_title: bool = True,
):

    counts = parse_json(
        record.get("counts_json"),
        {},
    )

    detections = parse_json(
        record.get("detections_json"),
        [],
    )

    if show_title:

        story.append(Paragraph(
            "PCB INSPECTION REPORT",
            styles["title"],
        ))

        story.append(Paragraph(
            "AI-powered Printed Circuit Board defect detection",
            styles["subtitle"],
        ))

    # Metadata
    story.append(Paragraph(
        "01 / INSPECTION INFORMATION",
        styles["heading"],
    ))

    metadata = [
        ["Inspection ID", safe_text(record.get("id", ""))],
        ["Source image", safe_text(record.get("source_name", ""))],
        ["Date and time", safe_text(record.get("created_at", ""))],
        ["Detection model", safe_text(record.get("model_name", ""))],
        ["Image resolution",
         f'{record.get("image_width", "")} x '
         f'{record.get("image_height", "")}'],
    ]

    story.append(make_table(
        metadata,
        widths=[42 * mm, 132 * mm],
        header=False,
    ))

    story.append(Spacer(1, 5 * mm))

    # Summary
    total = int(record.get("total_detections", 0))
    defect_types = int(record.get("defect_types", 0))

    story.append(Paragraph(
        "02 / INSPECTION SUMMARY",
        styles["heading"],
    ))

    summary_data = [
        ["Total defects", "Defect types", "Model"],
        [
            str(total),
            str(defect_types),
            safe_text(record.get("model_name", "")),
        ],
    ]

    story.append(make_table(
        summary_data,
        widths=[58 * mm, 58 * mm, 58 * mm],
    ))

    # Images
    story.append(Paragraph(
        "03 / PCB IMAGE ANALYSIS",
        styles["heading"],
    ))

    original_path, annotated_path = record_image_paths(
        record,
        root,
    )

    available_width = 87 * mm
    available_height = 70 * mm

    original_image = scaled_image(
        original_path,
        available_width,
        available_height,
    )

    annotated_image = scaled_image(
        annotated_path,
        available_width,
        available_height,
    )

    left_content = [
        Paragraph("Original image", styles["body"]),
        Spacer(1, 2 * mm),
        original_image or Paragraph(
            "Original image not archived.",
            styles["small"],
        ),
    ]

    right_content = [
        Paragraph("AI detection output", styles["body"]),
        Spacer(1, 2 * mm),
        annotated_image or Paragraph(
            "Annotated image unavailable.",
            styles["small"],
        ),
    ]

    image_table = Table(
        [[left_content, right_content]],
        colWidths=[88 * mm, 88 * mm],
    )

    image_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOX", (0, 0), (-1, -1), 0.4, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))

    story.append(image_table)

    # Defect statistics
    story.append(Paragraph(
        "04 / DEFECT STATISTICS",
        styles["heading"],
    ))

    statistics = [
        [
            Paragraph("Defect class", styles["cell_header"]),
            Paragraph("Count", styles["cell_header"]),
        ]
    ]

    for name, amount in counts.items():

        statistics.append([
            Paragraph(safe_text(name), styles["cell"]),
            Paragraph(str(amount), styles["cell"]),
        ])

    story.append(make_table(
        statistics,
        widths=[125 * mm, 50 * mm],
    ))

    # Detection details
    story.append(Paragraph(
        "05 / DETECTION DETAILS",
        styles["heading"],
    ))

    details = [[
        Paragraph("No.", styles["cell_header"]),
        Paragraph("Defect class", styles["cell_header"]),
        Paragraph("Confidence", styles["cell_header"]),
        Paragraph("Bounding box (x1, y1, x2, y2)", styles["cell_header"]),
    ]]

    for index, detection in enumerate(detections, 1):

        bbox = detection.get("bbox", [])

        bbox_text = ", ".join(
            str(round(float(x), 2))
            for x in bbox
        )

        confidence = float(
            detection.get("confidence", 0)
        ) * 100

        details.append([
            Paragraph(str(index), styles["cell"]),
            Paragraph(
                safe_text(detection.get("class_name", "")),
                styles["cell"],
            ),
            Paragraph(
                f"{confidence:.2f}%",
                styles["cell"],
            ),
            Paragraph(
                safe_text(bbox_text),
                styles["cell"],
            ),
        ])

    if len(details) == 1:
        details.append([
            Paragraph("-", styles["cell"]),
            Paragraph("No detections", styles["cell"]),
            Paragraph("-", styles["cell"]),
            Paragraph("-", styles["cell"]),
        ])

    story.append(make_table(
        details,
        widths=[12 * mm, 42 * mm, 28 * mm, 93 * mm],
    ))

    story.append(Spacer(1, 5 * mm))

    story.append(Paragraph(
        "Note: Results represent visual predictions from the AI model. "
        "They do not replace electrical testing or physical verification "
        "for confirming short circuits or open circuits.",
        styles["small"],
    ))


# ============================================================
# SINGLE INSPECTION PDF
# ============================================================

def create_inspection_pdf(
    record: dict,
    output_path: str | Path | None = None,
):

    PDF_DIR.mkdir(parents=True, exist_ok=True)

    if output_path is None:

        safe_id = re.sub(
            r"[^a-zA-Z0-9_-]",
            "_",
            str(record.get("id", "inspection")),
        )

        output_path = (
            PDF_DIR / f"inspection_{safe_id}.pdf"
        )

    styles = get_styles()
    story = []

    append_record_content(
        story,
        record,
        styles,
    )

    return build_document(
        output_path,
        story,
    )


# ============================================================
# BATCH INSPECTION PDF
# ============================================================

def create_batch_pdf(
    records: list[dict],
    output_path: str | Path | None = None,
):

    if not records:
        raise ValueError(
            "Không có bản ghi để tạo báo cáo batch."
        )

    PDF_DIR.mkdir(parents=True, exist_ok=True)

    if output_path is None:

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        output_path = (
            PDF_DIR / f"batch_report_{timestamp}.pdf"
        )

    styles = get_styles()
    story = []

    story.append(Paragraph(
        "PCB BATCH INSPECTION REPORT",
        styles["title"],
    ))

    story.append(Paragraph(
        "Consolidated AI inspection results",
        styles["subtitle"],
    ))

    total_defects = sum(
        int(item.get("total_detections", 0))
        for item in records
    )

    aggregated = {}

    for record in records:

        counts = parse_json(
            record.get("counts_json"),
            {},
        )

        for name, amount in counts.items():

            aggregated[name] = (
                aggregated.get(name, 0) + int(amount)
            )

    story.append(Paragraph(
        "01 / BATCH SUMMARY",
        styles["heading"],
    ))

    summary = [
        ["Images inspected", "Total defects", "Defect types"],
        [
            str(len(records)),
            str(total_defects),
            str(sum(v > 0 for v in aggregated.values())),
        ],
    ]

    story.append(make_table(
        summary,
        widths=[58 * mm, 58 * mm, 58 * mm],
    ))

    story.append(Paragraph(
        "02 / DEFECT STATISTICS",
        styles["heading"],
    ))

    stats = [[
        Paragraph("Defect class", styles["cell_header"]),
        Paragraph("Total count", styles["cell_header"]),
    ]]

    for name, amount in aggregated.items():

        stats.append([
            Paragraph(safe_text(name), styles["cell"]),
            Paragraph(str(amount), styles["cell"]),
        ])

    story.append(make_table(
        stats,
        widths=[120 * mm, 55 * mm],
    ))

    story.append(Paragraph(
        "03 / IMAGE INSPECTION RESULTS",
        styles["heading"],
    ))

    result_table = [[
        Paragraph("Image", styles["cell_header"]),
        Paragraph("Model", styles["cell_header"]),
        Paragraph("Defects", styles["cell_header"]),
        Paragraph("Inspection ID", styles["cell_header"]),
    ]]

    for record in records:

        result_table.append([
            Paragraph(
                safe_text(record.get("source_name", "")),
                styles["cell"],
            ),
            Paragraph(
                safe_text(record.get("model_name", "")),
                styles["cell"],
            ),
            Paragraph(
                str(record.get("total_detections", 0)),
                styles["cell"],
            ),
            Paragraph(
                safe_text(record.get("id", "")),
                styles["small"],
            ),
        ])

    story.append(make_table(
        result_table,
        widths=[55 * mm, 35 * mm, 25 * mm, 60 * mm],
    ))

    # Detailed page for each inspection
    for record in records:

        story.append(PageBreak())

        append_record_content(
            story,
            record,
            styles,
            show_title=True,
        )

    return build_document(
        output_path,
        story,
    )
