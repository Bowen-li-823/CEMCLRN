"""SQLite storage for detections and the model registry.

Deliberately uses only the Python standard library so it can be unit-tested
without FastAPI/TensorFlow installed (see cloud/tests/test_db.py).
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS detections (
    id                TEXT PRIMARY KEY,          -- client-generated UUID (makes uploads idempotent)
    created_at        TEXT NOT NULL,             -- when the photo was taken (ISO-8601 UTC)
    received_at       TEXT NOT NULL,             -- when the server got it (differs if phone was offline)
    device_id         TEXT,
    predicted_label   TEXT NOT NULL,             -- mobile (Tier 1) prediction
    confidence        REAL NOT NULL,
    latency_ms        REAL,                      -- on-device inference time
    model_version     TEXT,                      -- mobile model version that made the prediction
    server_label      TEXT,                      -- cloud (Tier 2) model second opinion
    server_confidence REAL,
    server_model_version TEXT,
    user_label        TEXT,                      -- human-verified label (used for retraining)
    labeled_by        TEXT,                      -- 'phone' | 'admin'
    image_path        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_det_created ON detections(created_at);
CREATE INDEX IF NOT EXISTS idx_det_user_label ON detections(user_label);

CREATE TABLE IF NOT EXISTS models (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    kind        TEXT NOT NULL,                   -- 'mobile' | 'server'
    version     INTEGER NOT NULL,
    created_at  TEXT NOT NULL,
    path        TEXT NOT NULL,                   -- folder relative to MODELS_DIR
    metrics     TEXT,                            -- JSON (accuracy, f1, latency, size ...)
    metadata    TEXT,                            -- JSON (labels, img_size, backbone ...)
    is_active   INTEGER NOT NULL DEFAULT 0,
    UNIQUE(kind, version)
);
"""

FINAL_LABEL = "COALESCE(user_label, server_label, predicted_label)"


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_ts(ts: Optional[str]) -> str:
    """Parse a client timestamp; fall back to now if missing/invalid/in the future."""
    now = datetime.now(timezone.utc)
    if not ts:
        return utcnow_iso()
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt = dt.astimezone(timezone.utc)
        if dt > now + timedelta(minutes=5):  # clock skew guard
            return utcnow_iso()
        return dt.replace(microsecond=0).isoformat()
    except ValueError:
        return utcnow_iso()


class Database:
    def __init__(self, path: Path | str):
        self.path = str(path)
        with self.connect() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------ detections
    def insert_detection(self, d: dict) -> bool:
        """Insert a detection. Returns False if the id already existed (retry/duplicate)."""
        row = {
            "id": d["id"],
            "created_at": normalize_ts(d.get("created_at")),
            "received_at": utcnow_iso(),
            "device_id": d.get("device_id"),
            "predicted_label": d["predicted_label"],
            "confidence": float(d["confidence"]),
            "latency_ms": d.get("latency_ms"),
            "model_version": d.get("model_version"),
            "server_label": d.get("server_label"),
            "server_confidence": d.get("server_confidence"),
            "server_model_version": d.get("server_model_version"),
            "user_label": d.get("user_label"),
            "labeled_by": "phone" if d.get("user_label") else None,
            "image_path": d["image_path"],
        }
        cols = ", ".join(row)
        qs = ", ".join("?" for _ in row)
        with self.connect() as c:
            cur = c.execute(f"INSERT OR IGNORE INTO detections ({cols}) VALUES ({qs})", list(row.values()))
            return cur.rowcount == 1

    def get_detection(self, det_id: str) -> Optional[dict]:
        with self.connect() as c:
            r = c.execute("SELECT * FROM detections WHERE id = ?", (det_id,)).fetchone()
            return dict(r) if r else None

    def set_user_label(self, det_id: str, label: Optional[str], by: str = "admin") -> bool:
        with self.connect() as c:
            cur = c.execute(
                "UPDATE detections SET user_label = ?, labeled_by = ? WHERE id = ?",
                (label, by if label else None, det_id),
            )
            return cur.rowcount == 1

    def set_server_prediction(self, det_id: str, label: str, conf: float, version: str) -> None:
        with self.connect() as c:
            c.execute(
                "UPDATE detections SET server_label=?, server_confidence=?, server_model_version=? WHERE id=?",
                (label, conf, version, det_id),
            )

    def list_detections(self, status: str = "all", limit: int = 50, offset: int = 0) -> list[dict]:
        where = {"all": "1=1", "labeled": "user_label IS NOT NULL", "unlabeled": "user_label IS NULL"}[status]
        with self.connect() as c:
            rows = c.execute(
                f"SELECT *, {FINAL_LABEL} AS final_label FROM detections WHERE {where} "
                "ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            return [dict(r) for r in rows]

    def training_samples(self, pseudo_threshold: Optional[float] = None) -> list[dict]:
        """Human-verified samples, plus (optionally) high-confidence cloud pseudo-labels."""
        with self.connect() as c:
            rows = [dict(r, source="user", label=r["user_label"]) for r in c.execute(
                "SELECT id, image_path, user_label FROM detections WHERE user_label IS NOT NULL")]
            if pseudo_threshold is not None:
                rows += [dict(r, source="pseudo", label=r["server_label"]) for r in c.execute(
                    "SELECT id, image_path, server_label FROM detections "
                    "WHERE user_label IS NULL AND server_label IS NOT NULL AND server_confidence >= ?",
                    (pseudo_threshold,))]
        return rows

    # ------------------------------------------------------------------ stats
    def stats(self, days: int, class_to_bin: dict, low_conf: float) -> dict:
        since = (datetime.now(timezone.utc) - timedelta(days=days)).replace(microsecond=0).isoformat()
        with self.connect() as c:
            q = lambda sql, *a: c.execute(sql, (since, *a)).fetchall()  # noqa: E731
            w = "WHERE created_at >= ?"
            total = q(f"SELECT COUNT(*) n FROM detections {w}")[0]["n"]
            by_class = {r["l"]: r["n"] for r in q(
                f"SELECT {FINAL_LABEL} l, COUNT(*) n FROM detections {w} GROUP BY l")}
            daily_rows = q(
                f"SELECT substr(created_at,1,10) d, {FINAL_LABEL} l, COUNT(*) n FROM detections {w} "
                "GROUP BY d, l ORDER BY d")
            agg = c.execute(
                "SELECT AVG(confidence) conf, AVG(latency_ms) lat, "
                "AVG(CASE WHEN confidence < ? THEN 1.0 ELSE 0.0 END) low, "
                "SUM(CASE WHEN user_label IS NOT NULL THEN 1 ELSE 0 END) labeled "
                "FROM detections WHERE created_at >= ?", (low_conf, since)).fetchall()
            field = q(
                "SELECT AVG(CASE WHEN predicted_label = user_label THEN 1.0 ELSE 0.0 END) mobile_acc, "
                "AVG(CASE WHEN server_label IS NULL THEN NULL WHEN server_label = user_label THEN 1.0 ELSE 0.0 END) server_acc "
                f"FROM detections {w} AND user_label IS NOT NULL")[0]
            agree = q(
                "SELECT AVG(CASE WHEN predicted_label = server_label THEN 1.0 ELSE 0.0 END) a, COUNT(*) n "
                f"FROM detections {w} AND server_label IS NOT NULL")[0]
            lats = sorted(r["latency_ms"] for r in q(
                f"SELECT latency_ms FROM detections {w} AND latency_ms IS NOT NULL"))
            devices = {r["device_id"] or "unknown": r["n"] for r in q(
                f"SELECT device_id, COUNT(*) n FROM detections {w} GROUP BY device_id")}

        daily: dict[str, dict] = {}
        for r in daily_rows:
            daily.setdefault(r["d"], {})[r["l"]] = r["n"]
        by_bin: dict[str, int] = {}
        for label, n in by_class.items():
            b = class_to_bin.get(label, "residual")
            by_bin[b] = by_bin.get(b, 0) + n
        a = agg[0]
        return {
            "days": days,
            "total": total,
            "labeled": a["labeled"] or 0,
            "by_class": by_class,
            "by_bin": by_bin,
            "daily": daily,
            "avg_confidence": a["conf"],
            "avg_latency_ms": a["lat"],
            "p95_latency_ms": lats[int(0.95 * (len(lats) - 1))] if lats else None,
            "low_confidence_rate": a["low"],
            "field_accuracy_mobile": field["mobile_acc"],
            "field_accuracy_server": field["server_acc"],
            "mobile_server_agreement": agree["a"],
            "server_checked": agree["n"],
            "devices": devices,
        }

    # ------------------------------------------------------------------ model registry
    def next_model_version(self, kind: str) -> int:
        with self.connect() as c:
            r = c.execute("SELECT MAX(version) v FROM models WHERE kind = ?", (kind,)).fetchone()
            return (r["v"] or 0) + 1

    def register_model(self, kind: str, version: int, path: str, metrics: dict, metadata: dict,
                       activate: bool = True) -> int:
        with self.connect() as c:
            c.execute(
                "INSERT INTO models (kind, version, created_at, path, metrics, metadata, is_active) "
                "VALUES (?, ?, ?, ?, ?, ?, 0)",
                (kind, version, utcnow_iso(), path, json.dumps(metrics), json.dumps(metadata)),
            )
        if activate:
            self.activate_model(kind, version)
        return version

    def activate_model(self, kind: str, version: int) -> bool:
        with self.connect() as c:
            exists = c.execute("SELECT 1 FROM models WHERE kind=? AND version=?", (kind, version)).fetchone()
            if not exists:
                return False
            c.execute("UPDATE models SET is_active = 0 WHERE kind = ?", (kind,))
            c.execute("UPDATE models SET is_active = 1 WHERE kind = ? AND version = ?", (kind, version))
            return True

    @staticmethod
    def _model_row(r: sqlite3.Row) -> dict:
        d = dict(r)
        d["metrics"] = json.loads(d["metrics"] or "{}")
        d["metadata"] = json.loads(d["metadata"] or "{}")
        d["is_active"] = bool(d["is_active"])
        return d

    def active_model(self, kind: str) -> Optional[dict]:
        with self.connect() as c:
            r = c.execute("SELECT * FROM models WHERE kind = ? AND is_active = 1", (kind,)).fetchone()
            return self._model_row(r) if r else None

    def list_models(self) -> list[dict]:
        with self.connect() as c:
            return [self._model_row(r) for r in c.execute("SELECT * FROM models ORDER BY kind, version DESC")]
