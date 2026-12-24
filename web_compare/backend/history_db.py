from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import COMPARISON_ASSETS_DIR, COMPARISON_DB_PATH, LEGACY_HISTORY_DB, ROOT


def _connect() -> sqlite3.Connection:
    COMPARISON_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(COMPARISON_DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS comparisons (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                source_name TEXT NOT NULL,
                source_type TEXT NOT NULL,
                split_name TEXT,
                mode TEXT NOT NULL,
                conf_threshold REAL NOT NULL,
                iou_threshold REAL NOT NULL,
                imgsz INTEGER NOT NULL,
                image_width INTEGER NOT NULL,
                image_height INTEGER NOT NULL,
                total_models INTEGER NOT NULL,
                fastest_model TEXT,
                avg_agreement REAL,
                gt_count INTEGER,
                summary_json TEXT NOT NULL,
                results_json TEXT NOT NULL,
                ground_truth_json TEXT,
                original_image_path TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_comparisons_created_at
            ON comparisons(created_at DESC)
            """
        )


def save_comparison(
    source_name: str,
    source_type: str,
    mode: str,
    conf: float,
    iou: float,
    imgsz: int,
    image_width: int,
    image_height: int,
    model_results: dict[str, Any],
    summary: dict[str, Any],
    ground_truth: list[dict[str, Any]] | None = None,
    split_name: str | None = None,
    original_image: Any = None,
) -> dict[str, Any]:
    init_db()
    record_id = uuid.uuid4().hex[:12]
    created_at = datetime.now().astimezone().isoformat(timespec="seconds")

    session_dir = COMPARISON_ASSETS_DIR / record_id
    session_dir.mkdir(parents=True, exist_ok=True)

    rel_original: str | None = None
    if original_image is not None:
        orig_path = session_dir / "original.jpg"
        original_image.convert("RGB").save(orig_path, format="JPEG", quality=92)
        rel_original = str(orig_path.relative_to(ROOT)).replace("\\", "/")

    gt_count = len(ground_truth) if ground_truth is not None else None

    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO comparisons (
                id, created_at, source_name, source_type, split_name,
                mode, conf_threshold, iou_threshold, imgsz,
                image_width, image_height, total_models,
                fastest_model, avg_agreement, gt_count,
                summary_json, results_json, ground_truth_json, original_image_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                created_at,
                source_name,
                source_type,
                split_name,
                mode,
                float(conf),
                float(iou),
                int(imgsz),
                int(image_width),
                int(image_height),
                len(model_results),
                summary.get("fastest_model"),
                summary.get("avg_pairwise_agreement"),
                gt_count,
                json.dumps(summary, ensure_ascii=False),
                json.dumps(model_results, ensure_ascii=False),
                json.dumps(ground_truth, ensure_ascii=False) if ground_truth is not None else None,
                rel_original,
            ),
        )

    return {
        "id": record_id,
        "created_at": created_at,
        "original_image_url": f"/api/comparisons/{record_id}/image" if rel_original else None,
    }


def _row_to_dict(row: sqlite3.Row, include_details: bool = True) -> dict[str, Any]:
    d = dict(row)
    d["summary"] = json.loads(d.pop("summary_json") or "{}")
    if include_details:
        d["models"] = json.loads(d.pop("results_json") or "{}")
        gt_raw = d.pop("ground_truth_json", None)
        d["ground_truth"] = json.loads(gt_raw) if gt_raw else None
    else:
        d.pop("results_json", None)
        d.pop("ground_truth_json", None)
    d["original_image_url"] = (
        f"/api/comparisons/{d['id']}/image" if d.get("original_image_path") else None
    )
    return d


def list_comparisons(
    limit: int = 100,
    search: str | None = None,
    mode: str | None = None,
) -> list[dict[str, Any]]:
    init_db()
    limit = max(1, min(int(limit), 500))
    clauses = []
    params: list[Any] = []
    if search:
        clauses.append("(source_name LIKE ? OR id LIKE ? OR fastest_model LIKE ?)")
        like = f"%{search.strip()}%"
        params.extend([like, like, like])
    if mode and mode != "all":
        clauses.append("mode = ?")
        params.append(mode)

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM comparisons {where} ORDER BY created_at DESC LIMIT ?",
            params,
        ).fetchall()
    return [_row_to_dict(r, include_details=True) for r in rows]


def get_comparison(record_id: str) -> dict[str, Any] | None:
    init_db()
    with _connect() as conn:
        row = conn.execute("SELECT * FROM comparisons WHERE id = ?", (record_id,)).fetchone()
    return _row_to_dict(row, include_details=True) if row else None


def delete_comparison(record_id: str) -> bool:
    init_db()
    with _connect() as conn:
        cur = conn.execute("DELETE FROM comparisons WHERE id = ?", (record_id,))
        deleted = cur.rowcount > 0
    if deleted:
        session_dir = COMPARISON_ASSETS_DIR / record_id
        if session_dir.is_dir():
            for p in session_dir.iterdir():
                try:
                    p.unlink()
                except OSError:
                    pass
            try:
                session_dir.rmdir()
            except OSError:
                pass
    return deleted


def get_legacy_inspections_count() -> int:
    if not LEGACY_HISTORY_DB.is_file():
        return 0
    try:
        conn = sqlite3.connect(LEGACY_HISTORY_DB)
        count = conn.execute("SELECT COUNT(*) FROM inspections").fetchone()[0]
        conn.close()
        return int(count)
    except Exception:
        return 0
