"""Local FastAPI surface.  Run only on 127.0.0.1 (see README.md)."""

from __future__ import annotations

import fcntl
import hashlib
import os
import shutil
import sqlite3
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Event, RLock, Thread
from uuid import uuid4
from weakref import WeakValueDictionary

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel, Field, field_validator

from .coaching import update_profile
from .config import CONFIG, Config
from .cv_jobs import CVJobs
from .graph import build_graph
from .harness import Harness, ToolRegistry, TraceRecorder
from .llm import LLM, DeepSeekLLM
from .store import AgentStore
from .video_preview import browser_preview


def _safe_identifier(value: str, field: str) -> str:
    if not value or len(value) > 128 or any(not (char.isalnum() or char in "_.-") for char in value):
        raise ValueError(f"{field} 只允许 1-128 位字母、数字、下划线、点和连字符")
    return value


class AnalyzeRequest(BaseModel):
    video_path: str = Field(min_length=1, max_length=512, description="AI4SNOW_INPUT_DIR 下的相对视频路径")
    session_id: str | None = None
    request_id: str | None = None
    original_message: str | None = Field(default=None, max_length=3000)
    filename: str = Field(default="", max_length=255)


class VideoRoleRequest(BaseModel):
    role: str
    artifact_id: str | None = Field(default=None, max_length=128)


class MessageRequest(BaseModel):
    message_id: str = Field(min_length=1, max_length=128)
    role: str
    content: str = Field(min_length=1, max_length=20000)
    filename: str = Field(default="", max_length=255)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=3000)
    session_id: str | None = Field(default=None, max_length=128)
    task_id: str | None = Field(default=None, max_length=128)
    video_path: str | None = Field(default=None, max_length=512)
    message_id: str | None = Field(default=None, max_length=120)

    @field_validator("session_id", "task_id", "message_id")
    @classmethod
    def valid_id(cls, value: str | None, info):
        return _safe_identifier(value, info.field_name) if value else value


def create_app(config: Config = CONFIG, llm: LLM | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        config.db_path.parent.mkdir(parents=True, exist_ok=True)
        instance_lock = config.db_path.with_suffix(".service.lock").open("a+")
        try:
            fcntl.flock(instance_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            instance_lock.close()
            raise RuntimeError("同一任务数据库已有 Agent 服务运行，请勿启动多个实例") from None
        store = AgentStore(config.db_path)
        jobs = CVJobs(config, store)
        registry = ToolRegistry(store, jobs)
        harness = Harness(
            registry,
            TraceRecorder(config.trace_path),
            max_steps=config.max_steps,
            max_tools=config.max_tool_calls,
            max_tokens=config.max_tokens,
        )
        app.state.store, app.state.jobs, app.state.harness = store, jobs, harness
        checkpoint_path = config.db_path.with_name(config.db_path.stem + ".checkpoints.sqlite")
        connection = sqlite3.connect(checkpoint_path, check_same_thread=False)
        saver = SqliteSaver(connection)
        # Only turns sharing a checkpoint must serialize. Idle session locks expire.
        locks = WeakValueDictionary()
        guard = RLock()

        def session_lock(session_id):
            with guard:
                return locks.setdefault(session_id, RLock())

        app.state.session_lock = session_lock
        model = llm or (DeepSeekLLM(config) if config.api_key else None)
        app.state.graph = build_graph(config, model, jobs, harness, saver) if model else None
        stop_handoff = Event()

        def handoff_loop():
            while not stop_handoff.wait(0.5):
                if app.state.graph is None:
                    continue
                pending = store.claim_ready_analysis()
                if not pending:
                    continue
                rid, sid = pending["request_id"], pending["session_id"]
                cfg = {
                    "configurable": {"thread_id": "handoff-" + rid},
                    "recursion_limit": config.max_steps * 3 + 8,
                }
                try:
                    with session_lock(sid):
                        snapshot = app.state.graph.get_state(cfg)
                        if snapshot.values.get("handoff_completed_id") == rid:
                            result = snapshot.values
                        else:
                            chat = app.state.graph.get_state({"configurable": {"thread_id": sid}}).values
                            result = app.state.graph.invoke(
                                {
                                    "session_id": sid,
                                    "task_id": pending["task_id"],
                                    "user_query": pending["original_message"],
                                    "requested_video": "",
                                    "handoff_id": rid,
                                    "coach_profile": chat.get("coach_profile", {}),
                                    "chat_history": chat.get("chat_history", [])[-6:],
                                },
                                config=cfg,
                            )
                        if not result.get("validation", {}).get("passed"):
                            raise ValueError("视频指标缺失、损坏或证据校验失败")
                        store.finish_analysis(rid, answer=result.get("answer"))
                    harness.trace.write(
                        {
                            "event": "analysis_handoff_completed",
                            "session_id": sid,
                            "task_id": pending["task_id"],
                            "request_id": rid,
                            "token_usage": result.get("token_usage", 0),
                            "path": result.get("trace", []),
                        }
                    )
                except Exception as exc:
                    store.finish_analysis(rid, error="无法生成分析：" + type(exc).__name__)
                    harness.trace.write(
                        {
                            "event": "analysis_handoff_failed",
                            "session_id": sid,
                            "task_id": pending["task_id"],
                            "request_id": rid,
                            "error": type(exc).__name__,
                        }
                    )

        handoff_thread = Thread(target=handoff_loop, daemon=True, name="ai4snow-handoff")
        handoff_thread.start()
        try:
            yield
        finally:
            stop_handoff.set()
            handoff_thread.join(timeout=config.llm_timeout_seconds + 5)
            jobs.shutdown()
            connection.close()
            fcntl.flock(instance_lock.fileno(), fcntl.LOCK_UN)
            instance_lock.close()

    app = FastAPI(title="AI4Snow Local Agent", version="0.2.0", lifespan=lifespan)

    web = Path(__file__).with_name("web")
    app.mount("/static", StaticFiles(directory=web / "static"), name="static")

    @app.get("/", include_in_schema=False)
    def web_page():
        return FileResponse(web / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/health")
    def health():
        return {
            "ok": True,
            "mode": "local-only",
            "version": app.version,
            "model": config.model,
            "deepseek_key_configured": bool(config.api_key),
            "agent_ready": app.state.graph is not None,
            "input_dir": str(config.input_dir),
            "cv_python": config.cv_python,
            "cv_concurrency": config.cv_concurrency,
        }

    @app.post("/api/agent/analyze", status_code=202)
    def analyze(request: AnalyzeRequest):
        try:
            fields = (request.session_id, request.request_id, request.original_message)
            if any(fields) and not all(fields):
                raise ValueError("会话、请求编号和原始问题必须一起提供")
            binding = None
            if request.session_id:
                binding = dict(
                    session_id=_safe_identifier(request.session_id, "session_id"),
                    request_id=_safe_identifier(request.request_id, "request_id"),
                    message=request.original_message,
                    filename=request.filename,
                    coaching=app.state.graph is not None,
                )
            return app.state.jobs.submit(request.video_path, binding=binding)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/agent/sessions/{session_id}/analyses")
    def session_analyses(session_id: str):
        _safe_identifier(session_id, "session_id")
        return {"analyses": app.state.store.analyses(session_id)}

    @app.post("/api/agent/uploads", status_code=201)
    async def upload_video(request: Request):
        """Stream one browser video into the configured input directory."""
        suffix = request.headers.get("x-video-extension", "").lower()
        if suffix not in (".mp4", ".mov"):
            raise HTTPException(status_code=415, detail="仅支持 MP4 或 MOV 视频")
        if request.headers.get("content-type", "").split(";", 1)[0].lower() != "application/octet-stream":
            raise HTTPException(status_code=415, detail="上传内容类型无效")
        limit = 1024 * 1024 * 1024
        try:
            length = int(request.headers.get("content-length", "0"))
        except ValueError:
            raise HTTPException(status_code=400, detail="上传长度无效") from None
        if length > limit:
            raise HTTPException(status_code=413, detail="视频不能超过 1 GiB")
        root = config.input_dir.resolve()
        root.mkdir(parents=True, exist_ok=True)
        reserve = config.cv_min_free_mb * 1024 * 1024
        if shutil.disk_usage(root).free < reserve + length:
            raise HTTPException(status_code=507, detail="磁盘可用空间不足，无法接收视频")
        name = "upload_" + uuid4().hex + suffix
        path = root / name
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags, 0o600)
        total = 0
        header = bytearray()
        complete = False
        try:
            with os.fdopen(fd, "wb") as output:
                async for chunk in request.stream():
                    total += len(chunk)
                    if total > limit:
                        raise HTTPException(status_code=413, detail="视频不能超过 1 GiB")
                    if shutil.disk_usage(root).free < reserve:
                        raise HTTPException(status_code=507, detail="磁盘可用空间不足，上传已中止")
                    if len(header) < 32:
                        header.extend(chunk[: 32 - len(header)])
                    output.write(chunk)
            if total < 12 or bytes(header[4:8]) != b"ftyp":
                raise HTTPException(status_code=415, detail="文件不是可识别的 MP4/MOV 视频")
            complete = True
            return {"video_path": name, "size_bytes": total}
        finally:
            if not complete:
                path.unlink(missing_ok=True)

    @app.get("/api/agent/videos")
    def videos():
        root = config.input_dir.resolve()
        if not root.is_dir():
            return {"videos": []}
        entries = []
        for path in sorted(root.iterdir()):
            if path.is_file() and path.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi"}:
                try:
                    resolved = path.resolve(strict=True)
                    if resolved.is_relative_to(root):
                        entries.append({"name": path.name, "size_bytes": path.stat().st_size})
                except OSError:
                    continue
        return {"videos": entries[:200]}

    def check_task(task_id, session_id):
        if not app.state.store.can_access_task(session_id, task_id):
            raise HTTPException(status_code=403, detail="任务不属于当前会话")

    @app.get("/api/agent/tasks/{task_id}")
    def task(task_id: str, session_id: str | None = None):
        check_task(task_id, session_id)
        _safe_identifier(task_id, "task_id")
        record = app.state.store.get_job(task_id)
        if not record:
            raise HTTPException(status_code=404, detail="任务不存在")
        status = {
            key: record[key]
            for key in ("id", "state", "message", "cancel_requested", "created_at", "updated_at")
        }

        if session_id and record["state"] == "completed":
            status["coaching"] = app.state.store.coaching_status(session_id, task_id)
        return status

    @app.get("/api/agent/tasks")
    def recent_tasks(session_id: str | None = None):
        return {"tasks": app.state.store.recent_jobs(limit=30, session_id=session_id)}

    @app.delete("/api/agent/tasks/{task_id}", status_code=202)
    def cancel_task(task_id: str, session_id: str | None = None):
        check_task(task_id, session_id)
        _safe_identifier(task_id, "task_id")
        try:
            record = app.state.store.request_cancel(task_id)
            return {
                key: record[key]
                for key in ("id", "state", "message", "cancel_requested", "created_at", "updated_at")
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/agent/tasks/{task_id}/metrics")
    def metrics(task_id: str, session_id: str | None = None):
        check_task(task_id, session_id)
        _safe_identifier(task_id, "task_id")
        try:
            return app.state.store.metrics(task_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/agent/tasks/{task_id}/video")
    def task_video(task_id: str, session_id: str | None = None):
        check_task(task_id, session_id)
        _safe_identifier(task_id, "task_id")
        job = app.state.store.get_job(task_id)
        if not job or job["state"] != "completed" or not job.get("run_dir"):
            raise HTTPException(status_code=404, detail="没有已完成的分析视频")
        folder = Path(job["run_dir"]).resolve()
        if not folder.is_relative_to((config.root / "output").resolve()):
            raise HTTPException(status_code=403, detail="分析目录不在授权范围")
        for video in sorted(folder.glob("*_overlay.mp4")):
            resolved = video.resolve()
            if resolved.is_relative_to(folder) and resolved.is_file():
                try:
                    preview = browser_preview(resolved, config.db_path.parent / "previews", task_id)
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    raise HTTPException(
                        status_code=503, detail="预览转码失败，原始分析视频仍保存在本地"
                    ) from exc
                return FileResponse(preview, media_type="video/mp4")
        raise HTTPException(status_code=404, detail="未找到叠加视频")

    @app.get("/api/agent/artifacts/{artifact_id}/video")
    def artifact_video(artifact_id: str, session_id: str):
        _safe_identifier(artifact_id, "artifact_id")
        _safe_identifier(session_id, "session_id")
        task_id = app.state.store.artifact_task(session_id, artifact_id)
        if not task_id:
            raise HTTPException(status_code=404, detail="当前会话没有此视频资产")
        return task_video(task_id, session_id)

    @app.get("/api/agent/sessions/{session_id}/video-context")
    def get_video_context(session_id: str):
        _safe_identifier(session_id, "session_id")
        return app.state.store.video_context(session_id)

    @app.put("/api/agent/sessions/{session_id}/video-context")
    def set_video_context(session_id: str, request: VideoRoleRequest):
        try:
            _safe_identifier(session_id, "session_id")
            if request.artifact_id:
                _safe_identifier(request.artifact_id, "artifact_id")
            return app.state.store.set_video_role(session_id, request.role, request.artifact_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def legacy_messages(session_id):
        """Give pre-message checkpoints the same IDs before and after their first write."""
        snapshot = app.state.graph.get_state({"configurable": {"thread_id": session_id}})
        for index, old in enumerate(snapshot.values.get("chat_history", [])):
            if old.get("role") in ("user", "assistant") and old.get("content"):
                digest = hashlib.sha256((session_id + str(index) + old["content"]).encode()).hexdigest()[:32]
                yield dict(message_id="legacy-" + digest, role=old["role"], content=old["content"])

    @app.get("/api/agent/sessions/{session_id}/messages")
    def get_messages(session_id: str):
        _safe_identifier(session_id, "session_id")
        store = app.state.store
        records = store.messages(session_id)
        if not records and app.state.graph is not None and store.get_session(session_id):
            with app.state.session_lock(session_id):
                records = store.messages(session_id) or list(legacy_messages(session_id))
        return {"messages": records}

    @app.post("/api/agent/sessions/{session_id}/messages")
    def add_message(session_id: str, message: MessageRequest):
        try:
            _safe_identifier(session_id, "session_id")
            _safe_identifier(message.message_id, "message_id")
            # Copy only the available old checkpoint history once; its original
            # message/video positions are not inferred.
            with app.state.session_lock(session_id):
                if app.state.graph is not None and not app.state.store.has_messages(session_id):
                    for old in legacy_messages(session_id):
                        app.state.store.add_message(session_id, **old)
                return app.state.store.add_message(
                    session_id, message.message_id, message.role, message.content, message.filename
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/agent/sessions/{session_id}")
    def session(session_id: str):
        _safe_identifier(session_id, "session_id")
        record = app.state.store.get_session(session_id)
        if not record:
            raise HTTPException(status_code=404, detail="会话不存在")
        if app.state.graph is not None:
            try:
                with app.state.session_lock(session_id):
                    snapshot = app.state.graph.get_state({"configurable": {"thread_id": session_id}})
                record["history"] = snapshot.values.get("chat_history", [])[-8:]
            except Exception:
                record["history"] = []
                record["warning"] = "会话状态无法读取，请检查本地 checkpoint"
        return record

    @app.post("/api/agent/chat")
    def chat(request: ChatRequest):
        session_id = request.session_id or uuid4().hex
        with app.state.session_lock(session_id):
            return chat_turn(request, session_id)

    def chat_turn(request, session_id):
        store = app.state.store
        if request.task_id:
            check_task(request.task_id, session_id)
        if request.message_id:
            message = store.message(session_id, request.message_id)
            if not message or message["role"] != "user" or message["content"] != request.message:
                raise HTTPException(status_code=400, detail="聊天消息不存在或不属于当前会话")
            reply = store.message(session_id, "reply-" + request.message_id)
            if reply and reply["role"] == "assistant":
                return {
                    "session_id": session_id,
                    "answer": reply["content"],
                    "task_id": None,
                    "agent_role": "replay",
                    "tool_calls": 0,
                    "token_usage": 0,
                    "validation": {},
                    "trace": [{"event": "reply_restored"}],
                }
        task_id = request.task_id or store.latest_task_id(session_id)
        if task_id and any(x in request.message for x in ("分析到哪里", "分析进度", "完成了吗", "分析状态")):
            current = store.get_job(task_id)
            if current and current["state"] != "completed":
                labels = {
                    "queued": "排队中",
                    "running": "正在分析",
                    "failed": "分析失败",
                    "cancelled": "分析已取消",
                }
                answer = "视频任务" + labels[current["state"]] + "。"
                if request.message_id:
                    store.add_message(session_id, "reply-" + request.message_id, "assistant", answer)
                return {
                    "session_id": session_id,
                    "task_id": task_id,
                    "answer": answer,
                    "agent_role": "status",
                    "analysis_status": current["state"],
                    "tool_calls": 0,
                    "token_usage": 0,
                    "validation": {},
                    "trace": [{"event": "deterministic_status"}],
                }
        if app.state.graph is None:
            raise HTTPException(
                status_code=503, detail="AI 讲解未启用。请在 .env.agent 配置 DEEPSEEK_API_KEY 后重启服务。"
            )
        initial = {
            "session_id": session_id,
            "user_query": request.message,
            "requested_video": request.video_path or "",
            "handoff_id": "",
        }
        context = app.state.store.video_context(session_id)
        initial["comparison_context_requested"] = any(
            x in request.message
            for x in ("比较这两", "对比这两", "比较两段", "对比两段", "比较参考", "对比参考")
        )
        initial["reference_video_id"] = context.get("reference_artifact_id") or ""
        initial["target_video_id"] = context.get("target_artifact_id") or ""
        if task_id:
            initial["task_id"] = task_id
        try:
            cfg = {"configurable": {"thread_id": session_id}, "recursion_limit": config.max_steps * 3 + 8}
            snapshot = app.state.graph.get_state(cfg)
            if task_id:
                # The automatic review has its own thread. Only read a checkpoint
                # linked by the current session's persisted analysis request.
                link = store.analysis_context(session_id, task_id)
                changed = task_id != snapshot.values.get("profile_video_id")
                if changed:
                    initial.update(prior_review={}, seen_review_id="")
                    if link:
                        initial["coach_profile"] = update_profile(
                            snapshot.values.get("coach_profile"), link["original_message"]
                        )
                if (
                    link
                    and link["state"] == "completed"
                    and (changed or link["request_id"] != snapshot.values.get("seen_review_id"))
                ):
                    done = app.state.graph.get_state(
                        {"configurable": {"thread_id": "handoff-" + link["request_id"]}}
                    ).values
                    if done.get("session_id") == session_id and done.get("task_id") == task_id:
                        initial["prior_review"] = done.get("validation", {}).get("review", {})
                        initial["seen_review_id"] = link["request_id"]
            app.state.harness.trace.write(
                {"event": "checkpoint_restore", "session_id": session_id, "exists": bool(snapshot.values)}
            )
            result = app.state.graph.invoke(initial, config=cfg)
            app.state.harness.trace.write(
                {"event": "checkpoint_saved", "session_id": session_id, "task_id": result.get("task_id")}
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Agent 执行或会话恢复失败（{type(exc).__name__}）；检查本地 checkpoint 是否损坏或版本不兼容。",
            ) from exc
        response = {
            "session_id": session_id,
            "task_id": None if initial.get("comparison_context_requested") else result.get("task_id"),
            "answer": result.get("answer"),
            "agent_role": result.get("task_type"),
            "analysis_status": result.get("analysis_status"),
            "tool_calls": result.get("tool_count", 0),
            "token_usage": result.get("token_usage", 0),
            "validation": result.get("validation", {}),
            "trace": result.get("trace", [])[-20:],
        }
        if request.message_id:
            app.state.store.add_message(
                session_id, "reply-" + request.message_id, "assistant", response["answer"] or "暂无回答。"
            )
        app.state.store.save_session(session_id, response)
        return response

    return app


app = create_app()
