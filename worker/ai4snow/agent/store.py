"""Small local SQLite store for job status, sessions and trace summaries."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

VALID_STATES = frozenset({"queued", "running", "completed", "failed", "cancelled"})


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AgentStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, video_path TEXT NOT NULL, state TEXT NOT NULL,
                run_dir TEXT, message TEXT NOT NULL DEFAULT '', cancel_requested INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY, summary_json TEXT NOT NULL, updated_at TEXT NOT NULL
            )""")
            db.execute(
                "CREATE TABLE IF NOT EXISTS job_events (id INTEGER PRIMARY KEY, job_id TEXT NOT NULL, state TEXT NOT NULL, message TEXT NOT NULL, at TEXT NOT NULL)"
            )
            db.execute("""CREATE TABLE IF NOT EXISTS analysis_requests (
                request_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, task_id TEXT NOT NULL,
                original_message TEXT NOT NULL, filename TEXT NOT NULL DEFAULT '', state TEXT NOT NULL DEFAULT 'pending',
                answer TEXT, result_message_id TEXT, error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""")
            db.execute("UPDATE analysis_requests SET state='pending' WHERE state='processing'")
            db.execute("""CREATE TABLE IF NOT EXISTS chat_messages (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT, message_id TEXT NOT NULL UNIQUE,
                session_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL,
                filename TEXT NOT NULL DEFAULT '', task_id TEXT, artifact_id TEXT, created_at TEXT NOT NULL)""")
            db.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS chat_task_message ON chat_messages(session_id,task_id) WHERE task_id IS NOT NULL"
            )
            db.execute("""CREATE TABLE IF NOT EXISTS video_context (
                session_id TEXT PRIMARY KEY, reference_artifact_id TEXT, target_artifact_id TEXT, updated_at TEXT NOT NULL)""")
            db.execute("CREATE INDEX IF NOT EXISTS analysis_owner ON analysis_requests(task_id,session_id)")
            db.execute("CREATE INDEX IF NOT EXISTS messages_by_session ON chat_messages(session_id,sequence)")
            # In-process workers cannot recover a running child after a restart.
            db.execute(
                "INSERT INTO job_events(job_id,state,message,at) SELECT id,'failed','Agent service restarted; re-submit task',? FROM jobs WHERE state IN ('queued','running')",
                (utc_now(),),
            )
            db.execute(
                "UPDATE jobs SET state='failed', message='Agent service restarted; re-submit task', updated_at=? "
                "WHERE state IN ('queued','running')",
                (utc_now(),),
            )

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def create_job(self, job_id: str, video_path: str) -> dict[str, Any]:
        now = utc_now()
        with self._lock, self._connect() as db:
            db.execute(
                "INSERT INTO jobs(id,video_path,state,created_at,updated_at) VALUES(?,?,?,?,?)",
                (job_id, video_path, "queued", now, now),
            )
        return self.get_job(job_id)  # type: ignore[return-value]

    def create_or_get_active(self, job_id: str, video_path: str, *, binding=None):
        """Commit the job and message together before dispatching to the pool."""
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if binding:
                previous = db.execute(
                    "SELECT j.*, a.session_id, a.original_message FROM analysis_requests a "
                    "JOIN jobs j ON j.id=a.task_id WHERE a.request_id=?",
                    (binding["request_id"],),
                ).fetchone()
                if previous:
                    if (
                        previous["session_id"] != binding["session_id"]
                        or previous["original_message"] != binding["message"]
                        or previous["video_path"] != video_path
                    ):
                        raise ValueError("请求编号已用于其他分析")
                    return dict(previous), False

            row = db.execute(
                "SELECT * FROM jobs WHERE video_path=? AND state IN ('queued','running') LIMIT 1",
                (video_path,),
            ).fetchone()
            if row:
                job_id = row["id"]
                if (
                    binding
                    and db.execute("SELECT 1 FROM analysis_requests WHERE task_id=?", (job_id,)).fetchone()
                ):
                    raise ValueError("该视频已有进行中的分析，请查看原任务")
            else:
                now = utc_now()
                db.execute(
                    "INSERT INTO jobs(id,video_path,state,created_at,updated_at) VALUES(?,?,?,?,?)",
                    (job_id, video_path, "queued", now, now),
                )
            if binding:
                self._bind_analysis(db, task_id=job_id, **binding)
            return dict(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()), row is None

    def can_access_task(self, session_id, task_id, *, allow_legacy=True):
        """Legacy unbound jobs remain available to this local-only application."""
        with self._connect() as db:
            owners = db.execute(
                "SELECT session_id FROM analysis_requests WHERE task_id=?", (task_id,)
            ).fetchall()
        return (allow_legacy and not owners) or any(row["session_id"] == session_id for row in owners)

    def message(self, session_id, message_id):
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM chat_messages WHERE session_id=? AND message_id=?", (session_id, message_id)
            ).fetchone()
        return dict(row) if row else None

    def update_job(self, job_id: str, state: str, *, run_dir: str | None = None, message: str = "") -> bool:
        if state not in VALID_STATES:
            raise ValueError(f"无效任务状态: {state}")
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state,cancel_requested FROM jobs WHERE id=?", (job_id,)).fetchone()
            if not row or row["state"] in ("completed", "failed", "cancelled"):
                return False
            if row["cancel_requested"] and state in ("running", "completed"):
                return False
            changed = db.execute(
                "UPDATE jobs SET state=?, run_dir=COALESCE(?,run_dir), message=?, updated_at=? WHERE id=?",
                (state, run_dir, message[:600], utc_now(), job_id),
            ).rowcount
            if changed:
                db.execute(
                    "INSERT INTO job_events(job_id,state,message,at) VALUES(?,?,?,?)",
                    (job_id, state, message[:600], utc_now()),
                )
            return bool(changed)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return dict(row) if row else None

    def recent_jobs(self, limit: int = 10, *, session_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                """SELECT id,state,message,created_at,updated_at FROM jobs j
                   WHERE NOT EXISTS (SELECT 1 FROM analysis_requests WHERE task_id=j.id)
                      OR EXISTS (SELECT 1 FROM analysis_requests WHERE task_id=j.id AND session_id=?)
                   ORDER BY created_at DESC LIMIT ?""",
                (session_id, max(1, min(limit, 50))),
            ).fetchall()
        return [dict(row) for row in rows]

    def request_cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if not row:
                raise KeyError("任务不存在")
            if row["state"] in ("completed", "failed", "cancelled") or row["cancel_requested"]:
                return dict(row)
            now = utc_now()
            if row["state"] == "queued":
                db.execute(
                    "UPDATE jobs SET cancel_requested=1,state='cancelled',message=?,updated_at=? WHERE id=?",
                    ("任务在启动前取消", now, job_id),
                )
                db.execute(
                    "INSERT INTO job_events(job_id,state,message,at) VALUES(?,?,?,?)",
                    (job_id, "cancelled", "任务在启动前取消", now),
                )
            else:
                db.execute(
                    "UPDATE jobs SET cancel_requested=1,message=?,updated_at=? WHERE id=?",
                    ("正在请求停止，等待进程退出", now, job_id),
                )
                db.execute(
                    "INSERT INTO job_events(job_id,state,message,at) VALUES(?,?,?,?)",
                    (job_id, row["state"], "用户请求取消，等待进程退出", now),
                )
            return dict(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def cancel_requested(self, job_id: str) -> bool:
        job = self.get_job(job_id)
        return bool(job and job["cancel_requested"])

    def add_message(self, session_id, message_id, role, content, filename=""):
        if role not in ("user", "assistant"):
            raise ValueError("无效消息角色")
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM chat_messages WHERE message_id=?", (message_id,)).fetchone()
            if row:
                if row["session_id"] != session_id or row["role"] != role or row["content"] != content:
                    raise ValueError("消息编号冲突")
                return dict(row)
            db.execute(
                "INSERT INTO chat_messages(message_id,session_id,role,content,filename,created_at) VALUES(?,?,?,?,?,?)",
                (message_id, session_id, role, content, filename[:255], utc_now()),
            )
            return dict(
                db.execute("SELECT * FROM chat_messages WHERE message_id=?", (message_id,)).fetchone()
            )

    def has_messages(self, session_id):
        with self._connect() as db:
            return (
                db.execute("SELECT 1 FROM chat_messages WHERE session_id=? LIMIT 1", (session_id,)).fetchone()
                is not None
            )

    def analysis_context(self, session_id, task_id):
        with self._connect() as db:
            row = db.execute(
                "SELECT original_message,request_id,state FROM analysis_requests WHERE session_id=? AND task_id=? "
                "AND state NOT IN ('cancelled','failed','superseded') ORDER BY rowid DESC LIMIT 1",
                (session_id, task_id),
            ).fetchone()
        return dict(row) if row else None

    def latest_task_id(self, session_id):
        with self._connect() as db:
            row = db.execute(
                "SELECT task_id FROM analysis_requests WHERE session_id=? "
                "ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (session_id,),
            ).fetchone()
        return row[0] if row else None

    def messages(self, session_id):
        with self._lock, self._connect() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM chat_messages WHERE session_id=? ORDER BY sequence", (session_id,)
                )
            ]

    def artifact_task(self, session_id, artifact_id):
        with self._lock, self._connect() as db:
            row = db.execute(
                "SELECT task_id FROM chat_messages WHERE session_id=? AND artifact_id=?",
                (session_id, artifact_id),
            ).fetchone()
        return row["task_id"] if row else None

    def video_context(self, session_id):
        with self._lock, self._connect() as db:
            row = db.execute("SELECT * FROM video_context WHERE session_id=?", (session_id,)).fetchone()
        return (
            dict(row)
            if row
            else {"session_id": session_id, "reference_artifact_id": None, "target_artifact_id": None}
        )

    def set_video_role(self, session_id, role, artifact_id):
        if role not in ("reference", "target"):
            raise ValueError("仅支持参考或目标角色")
        column = "reference_artifact_id" if role == "reference" else "target_artifact_id"
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if (
                artifact_id
                and not db.execute(
                    "SELECT 1 FROM chat_messages WHERE session_id=? AND artifact_id=? AND task_id IS NOT NULL",
                    (session_id, artifact_id),
                ).fetchone()
            ):
                raise ValueError("视频资产不属于当前会话")
            db.execute(
                "INSERT OR IGNORE INTO video_context(session_id,updated_at) VALUES(?,?)",
                (session_id, utc_now()),
            )
            db.execute(
                "UPDATE video_context SET " + column + "=?,updated_at=? WHERE session_id=?",
                (artifact_id, utc_now(), session_id),
            )
        return self.video_context(session_id)

    def register_analysis(self, request_id, session_id, task_id, message, filename=""):
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            return self._bind_analysis(db, request_id, session_id, task_id, message, filename)

    @staticmethod
    def _bind_analysis(db, request_id, session_id, task_id, message, filename="", coaching=True):
        row = db.execute("SELECT * FROM analysis_requests WHERE request_id=?", (request_id,)).fetchone()
        if row:
            if (row["session_id"], row["task_id"], row["original_message"]) != (session_id, task_id, message):
                raise ValueError("请求编号已用于其他分析")
            return dict(row)
        msg = db.execute("SELECT * FROM chat_messages WHERE message_id=?", (request_id,)).fetchone()
        if msg:
            if (
                msg["session_id"] != session_id
                or msg["role"] != "user"
                or msg["content"] != message
                or msg["task_id"] not in (None, task_id)
            ):
                raise ValueError("视频请求与消息不匹配")
            db.execute(
                "UPDATE chat_messages SET task_id=?,artifact_id=COALESCE(artifact_id,?) WHERE message_id=?",
                (task_id, uuid4().hex, request_id),
            )
        now = utc_now()
        db.execute(
            "INSERT INTO analysis_requests(request_id,session_id,task_id,original_message,filename,state,"
            "created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
            (
                request_id,
                session_id,
                task_id,
                message,
                filename[:255],
                "pending" if coaching else "disabled",
                now,
                now,
            ),
        )
        return dict(
            db.execute("SELECT * FROM analysis_requests WHERE request_id=?", (request_id,)).fetchone()
        )

    def coaching_status(self, session_id, task_id):
        with self._connect() as db:
            row = db.execute(
                "SELECT state,result_message_id FROM analysis_requests WHERE session_id=? AND task_id=? "
                "ORDER BY rowid DESC LIMIT 1",
                (session_id, task_id),
            ).fetchone()
        return dict(row) if row else None

    def analyses(self, session_id):
        with self._lock, self._connect() as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM analysis_requests WHERE session_id=? ORDER BY created_at,rowid",
                    (session_id,),
                )
            ]

    def claim_ready_analysis(self):
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "UPDATE analysis_requests SET state='cancelled',error='用户已取消视频任务',updated_at=? WHERE state='pending' AND task_id IN (SELECT id FROM jobs WHERE state='cancelled')",
                (utc_now(),),
            )
            db.execute(
                "UPDATE analysis_requests SET state='failed',error='视频任务失败',updated_at=? WHERE state='pending' AND task_id IN (SELECT id FROM jobs WHERE state='failed')",
                (utc_now(),),
            )
            row = db.execute(
                "SELECT a.* FROM analysis_requests a JOIN jobs j ON j.id=a.task_id WHERE a.state='pending' AND j.state='completed' AND j.cancel_requested=0 ORDER BY a.created_at LIMIT 1"
            ).fetchone()
            if not row:
                return None
            db.execute(
                "UPDATE analysis_requests SET state='processing',updated_at=? WHERE request_id=? AND state='pending'",
                (utc_now(), row["request_id"]),
            )
            return dict(row)

    def finish_analysis(self, request_id, answer=None, error=None):
        with self._lock, self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT session_id FROM analysis_requests WHERE request_id=? AND state='processing'",
                (request_id,),
            ).fetchone()
            if not row:
                return
            exists = db.execute(
                "SELECT 1 FROM chat_messages WHERE message_id=? AND session_id=?",
                (request_id, row["session_id"]),
            ).fetchone()
            result_id = ("result-" + request_id if exists else request_id) if not error else None
            db.execute(
                "UPDATE analysis_requests SET state=?,answer=?,result_message_id=?,error=?,updated_at=? WHERE request_id=? AND state='processing'",
                ("failed" if error else "completed", answer, result_id, error, utc_now(), request_id),
            )
            if not error and answer and exists:
                db.execute(
                    "INSERT OR IGNORE INTO chat_messages(message_id,session_id,role,content,created_at) VALUES(?,?,?,?,?)",
                    (result_id, row["session_id"], "assistant", answer, utc_now()),
                )

    def metrics(self, job_id: str) -> dict[str, Any]:
        job = self.get_job(job_id)
        if not job:
            raise KeyError("未知任务编号")
        if job["state"] != "completed":
            raise ValueError(f"任务尚未完成，当前状态：{job['state']}")
        if not job.get("run_dir"):
            raise FileNotFoundError("任务缺少运行目录")
        path = Path(job["run_dir"]) / "review" / "pressure_curve_metrics.json"
        if not path.is_file():
            raise FileNotFoundError("没有找到实际分析指标文件；禁止使用默认分数代替")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("分析结果不是 JSON 对象")
        clean: dict[str, Any] = {}
        for key, value in data.items():
            if isinstance(value, bool) or isinstance(value, str) or isinstance(value, int):
                clean[key] = value
            elif isinstance(value, float) and value == value and abs(value) != float("inf"):
                clean[key] = value
        clean["job_id"] = job_id
        clean["measurement_note"] = (
            "压力曲线为视频姿态推导的代理指标，不是足底压力传感器实测值；sync_score 不是经标定的运动能力评分。"
        )
        clean["metric_definitions"] = (
            "sync_score = clip(100*(0.58*((correlation+1)/2)+0.42*(1-rmse)), 0, 100)，"
            "结合相关系数和均方根误差，并非单纯时间同步。mean_apex_lag_frames 是每段代理曲线最大值帧减转弯顶点帧的平均值；"
            "mean_apex_pressure 是各段代理曲线最大值均值，不证明峰值被完整捕捉。"
            "这些指标不能直接证明滑雪技术水平、动作时序或真实足底压力。"
        )
        return clean

    def save_session(self, session_id: str, summary: dict[str, Any]) -> None:
        payload = json.dumps(summary, ensure_ascii=False, default=str)
        with self._lock, self._connect() as db:
            db.execute(
                "INSERT INTO sessions(id,summary_json,updated_at) VALUES(?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET summary_json=excluded.summary_json, updated_at=excluded.updated_at",
                (session_id, payload, utc_now()),
            )

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as db:
            row = db.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        if not row:
            return None
        return {"id": row["id"], "updated_at": row["updated_at"], "summary": json.loads(row["summary_json"])}
