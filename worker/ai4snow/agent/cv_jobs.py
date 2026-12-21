"""Bounded, local execution adapter for the existing CV CLI."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from uuid import uuid4

from .config import Config
from .store import AgentStore


class CVJobs:
    def __init__(self, config: Config, store: AgentStore):
        self.config, self.store = config, store
        self.pool = ThreadPoolExecutor(max_workers=config.cv_concurrency, thread_name_prefix="ai4snow-cv")
        self.stopping = Event()

    @staticmethod
    def _group_members(pgid: int) -> list[int]:
        # ps is read-only; never use broad process-name matching for signals.
        result = subprocess.run(
            ["ps", "-axo", "pid=,pgid=,stat="], capture_output=True, text=True, timeout=3, check=True
        )
        members = []
        for line in result.stdout.splitlines():
            parts = line.split()
            if (
                len(parts) >= 3
                and parts[0].isdigit()
                and parts[1].isdigit()
                and int(parts[1]) == pgid
                and not parts[2].startswith("Z")
            ):
                members.append(int(parts[0]))
        return members

    @staticmethod
    def _stop_group(process: subprocess.Popen) -> None:
        pgid = process.pid
        if process.poll() is not None:
            if CVJobs._group_members(pgid):
                raise RuntimeError("进程组长已退出，无法安全确认剩余进程身份")
            return
        try:
            if os.getpgid(process.pid) != pgid:
                raise RuntimeError("CV 进程组身份不匹配，拒绝发送信号")
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            if CVJobs._group_members(pgid):
                raise RuntimeError("进程组长已退出，无法安全确认剩余进程身份")
            return
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            # Revalidate a still-live managed leader before escalating.
            if process.poll() is None and os.getpgid(process.pid) == pgid:
                os.killpg(pgid, signal.SIGKILL)
                process.wait(timeout=5)
        if CVJobs._group_members(pgid):
            raise RuntimeError("仍有受管进程组成员，无法确认安全清理")

    def resolve_video(self, relative_path: str) -> Path:
        if not relative_path or "\x00" in relative_path:
            raise ValueError("视频路径不能为空")
        root = self.config.input_dir.resolve()
        candidate = (root / relative_path).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise ValueError("只能选择 AI4SNOW_INPUT_DIR 内的文件") from exc
        if not candidate.is_file():
            raise ValueError("视频文件不存在")
        if candidate.suffix.lower() not in {".mp4", ".mov", ".mkv", ".avi"}:
            raise ValueError("仅支持 MP4、MOV、MKV、AVI 视频")
        if candidate.stat().st_size > 1024 * 1024 * 1024:
            raise ValueError("首版限制单个视频不超过 1 GiB")
        return candidate

    def submit(self, relative_path: str, *, binding=None) -> dict:
        video = self.resolve_video(relative_path)
        if shutil.disk_usage(self.config.root).free < self.config.cv_min_free_mb * 1024 * 1024:
            raise ValueError("磁盘可用空间不足，未提交新任务；已有文件不会删除")
        job_id = uuid4().hex[:16]
        job, created = self.store.create_or_get_active(job_id, str(video), binding=binding)
        if created:
            try:
                self.pool.submit(self._execute, job_id, video)
            except RuntimeError as exc:
                self.store.update_job(job_id, "failed", message="后台执行器已停止")
                raise ValueError("后台执行器已停止，请重新启动服务") from exc
        return {key: job[key] for key in ("id", "state", "message", "created_at", "updated_at")}

    def _execute(self, job_id: str, video: Path) -> None:
        pipeline = self.config.root / "run_ski_pipeline.py"
        work_root = self.config.root / "output" / "runs"
        run_dir = work_root / job_id
        work_root.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(parents=True, exist_ok=True)
        if self.stopping.is_set() or self.store.cancel_requested(job_id):
            self.store.update_job(job_id, "cancelled", message="任务在启动前取消")
            return
        if not self.store.update_job(job_id, "running", run_dir=str(run_dir)):
            return
        if not pipeline.is_file():
            self.store.update_job(job_id, "failed", message="run_ski_pipeline.py 不存在")
            return
        command = [
            self.config.cv_python,
            str(pipeline),
            str(video),
            "--name",
            job_id,
            "--output-root",
            str(work_root),
            "--pipeline-id",
            self.config.pipeline_id,
        ]
        if self.config.cv_max_frames:
            command += ["--max-frames", str(self.config.cv_max_frames)]
        if self.store.cancel_requested(job_id):
            self.store.update_job(job_id, "cancelled", message="任务在进程启动前取消")
            return
        process = None
        watchdog = None
        watch_write = None
        try:
            # Send child output directly to a bounded-scope file.  Reading a PIPE
            # only after poll() can deadlock a verbose CV process on a full pipe.
            with (run_dir / "agent_cv.log").open("w", encoding="utf-8") as log:
                process = subprocess.Popen(
                    command,
                    cwd=str(self.config.root),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                    shell=False,
                    start_new_session=True,
                )
                watch_read, watch_write = os.pipe()
                try:
                    watchdog = subprocess.Popen(
                        [
                            sys.executable,
                            str(Path(__file__).with_name("cv_watchdog.py")),
                            str(watch_read),
                            str(process.pid),
                            job_id,
                        ],
                        pass_fds=(watch_read,),
                        start_new_session=True,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                finally:
                    os.close(watch_read)
                started = time.monotonic()
                while process.poll() is None:
                    if watchdog.poll() is not None:
                        self._stop_group(process)
                        self.store.update_job(job_id, "failed", message="CV 监护进程意外退出，已停止任务")
                        return
                    if self.stopping.is_set() or self.store.cancel_requested(job_id):
                        self._stop_group(process)
                        self.store.update_job(job_id, "cancelled", message="用户取消了 CV 任务")
                        return
                    if time.monotonic() - started > self.config.cv_timeout_seconds:
                        self._stop_group(process)
                        self.store.update_job(job_id, "failed", message="CV 推理超时")
                        return
                    time.sleep(0.2)
                if process.returncode != 0:
                    self._stop_group(process)
            if self.store.cancel_requested(job_id):
                self.store.update_job(job_id, "cancelled", message="取消时进程已退出；保留部分输出")
                return
            metrics = run_dir / "review" / "pressure_curve_metrics.json"
            if process.returncode == 0 and metrics.is_file():
                if not self.store.update_job(
                    job_id, "completed", message="指标文件已生成"
                ) and self.store.cancel_requested(job_id):
                    self.store.update_job(
                        job_id, "cancelled", message="完成与取消竞争；任务已停止，输出不作为有效结果"
                    )
            else:
                self.store.update_job(
                    job_id,
                    "failed",
                    message=f"CV 退出码 {process.returncode}；指标文件存在={metrics.is_file()}",
                )
        except Exception as exc:
            if process is not None:
                try:
                    self._stop_group(process)
                except (OSError, RuntimeError, subprocess.SubprocessError):
                    pass
            self.store.update_job(
                job_id, "failed", message=f"CV 启动失败: {type(exc).__name__}: {str(exc)[:240]}"
            )
        finally:
            if watch_write is not None:
                try:
                    os.write(watch_write, b"D")
                except OSError:
                    pass
                os.close(watch_write)
            if watchdog is not None:
                try:
                    watchdog.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass

    def shutdown(self) -> None:
        self.stopping.set()
        self.pool.shutdown(wait=True, cancel_futures=False)
