"""Thread-safe SQLite persistence layer for reconstruction jobs and metrics."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobDatabase:
    """Lightweight WAL-mode SQLite store for job queue metadata and JSON results."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    stage_label TEXT NOT NULL,
                    progress_pct INTEGER NOT NULL DEFAULT 0,
                    selected_pipelines TEXT NOT NULL,
                    options_json TEXT NOT NULL,
                    input_filename TEXT NOT NULL,
                    input_path TEXT NOT NULL,
                    preprocess_json TEXT,
                    results_json TEXT,
                    comparison_json TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_session_created ON jobs (session_id, created_at DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs (status)")
            conn.commit()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "job_id": row["job_id"],
            "session_id": row["session_id"],
            "status": row["status"],
            "stage": row["stage"],
            "stage_label": row["stage_label"],
            "progress_pct": int(row["progress_pct"]),
            "selected_pipelines": json.loads(row["selected_pipelines"]),
            "options": json.loads(row["options_json"]),
            "input_filename": row["input_filename"],
            "input_path": row["input_path"],
            "preprocessing": json.loads(row["preprocess_json"]) if row["preprocess_json"] else None,
            "pipelines": json.loads(row["results_json"]) if row["results_json"] else [],
            "comparison": json.loads(row["comparison_json"]) if row["comparison_json"] else {},
            "error_message": row["error_message"],
            "created_at": row["created_at"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
        }

    def create_job(
        self,
        job_id: str,
        session_id: str,
        selected_pipelines: List[str],
        options: Dict[str, Any],
        input_filename: str,
        input_path: str,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, session_id, status, stage, stage_label, progress_pct,
                    selected_pipelines, options_json, input_filename, input_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    session_id,
                    "queued",
                    "queued",
                    "Kuyrukta bekliyor",
                    0,
                    json.dumps(selected_pipelines),
                    json.dumps(options),
                    input_filename,
                    input_path,
                    now,
                ),
            )
            conn.commit()
        return self.get_job(job_id)  # type: ignore[return-value]

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._row_to_dict(row) if row else None

    def update_job(
        self,
        job_id: str,
        *,
        status: Optional[str] = None,
        stage: Optional[str] = None,
        stage_label: Optional[str] = None,
        progress_pct: Optional[int] = None,
        preprocessing: Optional[Dict[str, Any]] = None,
        pipelines: Optional[List[Dict[str, Any]]] = None,
        comparison: Optional[Dict[str, str]] = None,
        error_message: Optional[str] = None,
        started_at: Optional[str] = None,
        finished_at: Optional[str] = None,
    ) -> None:
        fields: List[str] = []
        values: List[Any] = []

        if status is not None:
            fields.append("status = ?")
            values.append(status)
        if stage is not None:
            fields.append("stage = ?")
            values.append(stage)
        if stage_label is not None:
            fields.append("stage_label = ?")
            values.append(stage_label)
        if progress_pct is not None:
            fields.append("progress_pct = ?")
            values.append(int(progress_pct))
        if preprocessing is not None:
            fields.append("preprocess_json = ?")
            values.append(json.dumps(preprocessing, ensure_ascii=False))
        if pipelines is not None:
            fields.append("results_json = ?")
            values.append(json.dumps(pipelines, ensure_ascii=False))
        if comparison is not None:
            fields.append("comparison_json = ?")
            values.append(json.dumps(comparison, ensure_ascii=False))
        if error_message is not None:
            fields.append("error_message = ?")
            values.append(error_message)
        if started_at is not None:
            fields.append("started_at = ?")
            values.append(started_at)
        if finished_at is not None:
            fields.append("finished_at = ?")
            values.append(finished_at)

        if not fields:
            return
        values.append(job_id)

        with self._lock, closing(self._connect()) as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE job_id = ?", values)
            conn.commit()

    def list_jobs(
        self,
        session_id: Optional[str] = None,
        status: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[int, List[Dict[str, Any]]]:
        where: List[str] = []
        params: List[Any] = []
        if session_id:
            where.append("session_id = ?")
            params.append(session_id)
        if status:
            where.append("status = ?")
            params.append(status)
        if search:
            where.append("(input_filename LIKE ? OR job_id LIKE ?)")
            like = f"%{search}%"
            params.extend([like, like])

        where_sql = f"WHERE {' AND '.join(where)}" if where else ""
        with self._lock, closing(self._connect()) as conn:
            total = int(conn.execute(f"SELECT COUNT(*) FROM jobs {where_sql}", params).fetchone()[0])
            rows = conn.execute(
                f"SELECT * FROM jobs {where_sql} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        return total, [self._row_to_dict(r) for r in rows]

    def delete_job(self, job_id: str) -> bool:
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
            conn.commit()
            return cur.rowcount > 0

    def recover_stale_jobs(self) -> List[str]:
        """Mark interrupted processing jobs as failed and return queued job_ids to re-enqueue."""
        now = utc_now_iso()
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'failed', stage = 'failed',
                    stage_label = 'Sunucu yeniden başlatıldığı için kesildi',
                    error_message = 'Sunucu işlemi tamamlamadan yeniden başlatıldı.',
                    finished_at = ?
                WHERE status = 'processing'
                """,
                (now,),
            )
            queued_rows = conn.execute(
                "SELECT job_id FROM jobs WHERE status = 'queued' ORDER BY created_at ASC"
            ).fetchall()
            conn.commit()
        return [r["job_id"] for r in queued_rows]
