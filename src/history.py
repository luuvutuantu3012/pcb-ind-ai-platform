
from __future__ import annotations

import json
import re
import sqlite3
import uuid

from datetime import datetime
from pathlib import Path
from typing import Any


# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

HISTORY_DIR = ROOT / "results" / "inspection"
DATABASE_PATH = HISTORY_DIR / "history.db"


# ============================================================
# DATABASE
# ============================================================

def get_connection() -> sqlite3.Connection:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


def initialize_database() -> None:
    with get_connection() as connection:

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                source_name TEXT NOT NULL,
                model_name TEXT NOT NULL,
                total_detections INTEGER NOT NULL,
                defect_types INTEGER NOT NULL,
                image_width INTEGER NOT NULL,
                image_height INTEGER NOT NULL,
                counts_json TEXT NOT NULL,
                detections_json TEXT NOT NULL,
                annotated_path TEXT NOT NULL,
                report_path TEXT NOT NULL
            )
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS
            idx_inspections_created_at
            ON inspections(created_at)
            """
        )


# ============================================================
# SAVE INSPECTION
# ============================================================

def save_inspection(
    source_name: str,
    result: dict[str, Any],
    model_name: str = "YOLO26n",
    original_image: Any = None,
) -> dict[str, Any]:

    initialize_database()

    record_id = uuid.uuid4().hex[:12]

    created_at = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    summary = result["summary"]
    detections = result["detections"]

    counts = summary.get("counts", {})

    defect_types = sum(
        1 for value in counts.values() if value > 0
    )

    # Each inspection gets its own folder.
    record_dir = HISTORY_DIR / record_id
    record_dir.mkdir(parents=True, exist_ok=True)

    image_path = record_dir / "detected.jpg"
    report_path = record_dir / "report.json"

    # Save annotated image.
    result["annotated_image"].save(
        image_path,
        format="JPEG",
        quality=95,
    )

    if original_image is not None:
        original_image.save(
            record_dir / "original.jpg",
            format="JPEG",
            quality=95,
        )

    report = {
        "inspection_id": record_id,
        "created_at": created_at,
        "source_image": source_name,
        "model": model_name,
        "summary": summary,
        "detections": detections,
    }

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Store relative paths for portability.
    relative_image = str(image_path.relative_to(ROOT))
    relative_report = str(report_path.relative_to(ROOT))

    with get_connection() as connection:

        connection.execute(
            """
            INSERT INTO inspections (
                id,
                created_at,
                source_name,
                model_name,
                total_detections,
                defect_types,
                image_width,
                image_height,
                counts_json,
                detections_json,
                annotated_path,
                report_path
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                created_at,
                source_name,
                model_name,
                int(summary["total_detections"]),
                defect_types,
                int(summary["image_width"]),
                int(summary["image_height"]),
                json.dumps(counts, ensure_ascii=False),
                json.dumps(detections, ensure_ascii=False),
                relative_image,
                relative_report,
            ),
        )

    return {
        "id": record_id,
        "created_at": created_at,
        "image_path": image_path,
        "report_path": report_path,
    }


# ============================================================
# READ INSPECTION HISTORY
# ============================================================

def list_inspections(
    limit: int = 100,
) -> list[dict[str, Any]]:

    initialize_database()

    limit = max(1, min(int(limit), 1000))

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT *
            FROM inspections
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [dict(row) for row in rows]


def get_inspection(
    record_id: str,
) -> dict[str, Any] | None:

    initialize_database()

    with get_connection() as connection:

        row = connection.execute(
            """
            SELECT *
            FROM inspections
            WHERE id = ?
            """,
            (record_id,),
        ).fetchone()

    return dict(row) if row else None
