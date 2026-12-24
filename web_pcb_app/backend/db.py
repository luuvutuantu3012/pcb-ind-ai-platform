from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from .knowledge import DEFECT_KB

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "results" / "pcb_app"
DB_PATH = DATA_DIR / "inspections.db"
SESSIONS_DIR = DATA_DIR / "sessions"
REPORTS_DIR = DATA_DIR / "reports"


def _connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pcb_inspections (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                source_name TEXT NOT NULL,
                batch_id TEXT,
                engine TEXT NOT NULL,
                mode TEXT NOT NULL,
                verdict TEXT NOT NULL,
                max_severity TEXT NOT NULL,
                total_defects INTEGER NOT NULL,
                defect_types INTEGER NOT NULL,
                avg_confidence REAL NOT NULL,
                latency_ms REAL NOT NULL,
                conf_threshold REAL NOT NULL,
                iou_threshold REAL NOT NULL,
                image_width INTEGER NOT NULL,
                image_height INTEGER NOT NULL,
                verdict_json TEXT NOT NULL,
                counts_json TEXT NOT NULL,
                detections_json TEXT NOT NULL,
                original_path TEXT,
                annotated_path TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_pcb_insp_created
            ON pcb_inspections(created_at DESC)
            """
        )


def save_inspection(
    source_name: str,
    engine: str,
    mode: str,
    verdict_info: dict[str, Any],
    detections: list[dict[str, Any]],
    counts: dict[str, int],
    latency_ms: float,
    conf: float,
    iou: float,
    image_width: int,
    image_height: int,
    original_image: Any = None,
    annotated_image: Any = None,
    batch_id: str | None = None,
) -> dict[str, Any]:
    init_db()
    rid = uuid.uuid4().hex[:12]
    created_at = datetime.now().astimezone().isoformat(timespec="seconds")

    sdir = SESSIONS_DIR / rid
    sdir.mkdir(parents=True, exist_ok=True)

    rel_orig: str | None = None
    rel_ann: str | None = None

    if original_image is not None:
        op = sdir / "original.jpg"
        original_image.convert("RGB").save(op, format="JPEG", quality=93)
        rel_orig = str(op.relative_to(ROOT)).replace("\\", "/")
    if annotated_image is not None:
        ap = sdir / "annotated.jpg"
        annotated_image.convert("RGB").save(ap, format="JPEG", quality=93)
        rel_ann = str(ap.relative_to(ROOT)).replace("\\", "/")

    avg_conf = (
        round(sum(d["confidence"] for d in detections) / len(detections), 4)
        if detections
        else 0.0
    )
    defect_types = sum(1 for v in counts.values() if v > 0)

    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO pcb_inspections (
                id, created_at, source_name, batch_id, engine, mode,
                verdict, max_severity, total_defects, defect_types,
                avg_confidence, latency_ms, conf_threshold, iou_threshold,
                image_width, image_height, verdict_json, counts_json,
                detections_json, original_path, annotated_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rid,
                created_at,
                source_name,
                batch_id,
                engine,
                mode,
                verdict_info["verdict"],
                verdict_info["max_severity"],
                len(detections),
                defect_types,
                avg_conf,
                float(latency_ms),
                float(conf),
                float(iou),
                int(image_width),
                int(image_height),
                json.dumps(verdict_info, ensure_ascii=False),
                json.dumps(counts, ensure_ascii=False),
                json.dumps(detections, ensure_ascii=False),
                rel_orig,
                rel_ann,
            ),
        )

    return {
        "id": rid,
        "created_at": created_at,
        "original_url": f"/api/inspections/{rid}/image/original" if rel_orig else None,
        "annotated_url": f"/api/inspections/{rid}/image/annotated" if rel_ann else None,
    }


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["verdict_info"] = json.loads(d.pop("verdict_json") or "{}")
    d["counts"] = json.loads(d.pop("counts_json") or "{}")
    d["detections"] = json.loads(d.pop("detections_json") or "[]")
    d["original_url"] = f"/api/inspections/{d['id']}/image/original" if d.get("original_path") else None
    d["annotated_url"] = f"/api/inspections/{d['id']}/image/annotated" if d.get("annotated_path") else None
    return d


def list_inspections(
    limit: int = 200,
    search: str | None = None,
    verdict: str | None = None,
    engine: str | None = None,
    defect_class: str | None = None,
) -> list[dict[str, Any]]:
    init_db()
    limit = max(1, min(int(limit), 1000))
    clauses = []
    params: list[Any] = []
    if search and search.strip():
        clauses.append("(source_name LIKE ? OR id LIKE ?)")
        like = f"%{search.strip()}%"
        params.extend([like, like])
    if verdict and verdict != "all":
        clauses.append("verdict = ?")
        params.append(verdict)
    if engine and engine != "all":
        clauses.append("engine = ?")
        params.append(engine)

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM pcb_inspections {where} ORDER BY created_at DESC LIMIT ?",
            params,
        ).fetchall()

    items = [_row_to_dict(r) for r in rows]
    if defect_class and defect_class != "all":
        items = [x for x in items if (x["counts"].get(defect_class, 0) > 0)]
    return items


def get_inspection(rid: str) -> dict[str, Any] | None:
    init_db()
    with _connect() as conn:
        row = conn.execute("SELECT * FROM pcb_inspections WHERE id = ?", (rid,)).fetchone()
    return _row_to_dict(row) if row else None


def delete_inspection(rid: str) -> bool:
    init_db()
    with _connect() as conn:
        cur = conn.execute("DELETE FROM pcb_inspections WHERE id = ?", (rid,))
        ok = cur.rowcount > 0
    if ok:
        sdir = SESSIONS_DIR / rid
        if sdir.is_dir():
            for p in sdir.iterdir():
                try:
                    p.unlink()
                except OSError:
                    pass
            try:
                sdir.rmdir()
            except OSError:
                pass
    return ok


def get_analytics() -> dict[str, Any]:
    items = list_inspections(limit=1000)
    total_boards = len(items)
    verdict_counts = {"PASS": 0, "WARNING": 0, "FAIL": 0}
    severity_counts = {"critical": 0, "major": 0, "minor": 0}
    defect_counts = {d["name"]: 0 for d in DEFECT_KB}
    engine_counts: dict[str, dict[str, int]] = {}
    daily: dict[str, dict[str, Any]] = {}

    total_defects = 0
    latency_sum = 0.0

    for item in items:
        v = item["verdict"]
        verdict_counts[v] = verdict_counts.get(v, 0) + 1
        total_defects += int(item["total_defects"])
        latency_sum += float(item["latency_ms"])

        vi = item.get("verdict_info", {})
        for sk in ("critical", "major", "minor"):
            severity_counts[sk] += int((vi.get("severity_counts") or {}).get(sk, 0))

        for k, cnt in (item.get("counts") or {}).items():
            defect_counts[k] = defect_counts.get(k, 0) + int(cnt)

        eng = item["engine"]
        if eng not in engine_counts:
            engine_counts[eng] = {"engine": eng, "boards": 0, "defects": 0, "fails": 0}
        engine_counts[eng]["boards"] += 1
        engine_counts[eng]["defects"] += int(item["total_defects"])
        if v == "FAIL":
            engine_counts[eng]["fails"] += 1

        day = str(item["created_at"])[:10]
        if day not in daily:
            daily[day] = {"date": day, "boards": 0, "defects": 0, "pass": 0, "fail": 0}
        daily[day]["boards"] += 1
        daily[day]["defects"] += int(item["total_defects"])
        if v == "PASS":
            daily[day]["pass"] += 1
        elif v == "FAIL":
            daily[day]["fail"] += 1

    pass_rate = round(verdict_counts["PASS"] / total_boards * 100, 1) if total_boards else 0.0
    fail_rate = round(verdict_counts["FAIL"] / total_boards * 100, 1) if total_boards else 0.0
    avg_latency = round(latency_sum / total_boards, 2) if total_boards else 0.0

    pareto = [
        {
            "name": d["name"],
            "label_vi": d["label_vi"],
            "count": defect_counts.get(d["name"], 0),
            "color": d["color"],
            "severity": d["severity"],
        }
        for d in DEFECT_KB
    ]
    pareto.sort(key=lambda x: -x["count"])

    return {
        "total_boards": total_boards,
        "total_defects": total_defects,
        "pass_rate": pass_rate,
        "fail_rate": fail_rate,
        "avg_defects_per_board": round(total_defects / total_boards, 2) if total_boards else 0.0,
        "avg_latency_ms": avg_latency,
        "verdict_counts": verdict_counts,
        "severity_counts": severity_counts,
        "defect_pareto": pareto,
        "by_engine": list(engine_counts.values()),
        "daily_trend": sorted(daily.values(), key=lambda x: x["date"]),
    }
