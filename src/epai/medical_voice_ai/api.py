import json
import logging
import math
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from shutil import copyfileobj, rmtree
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep, time
from typing import Annotated, Any
from urllib.parse import quote
from uuid import uuid4

import psutil
import uvicorn
from fastapi import APIRouter, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response
from filelock import Timeout as FileLockTimeout
from pydantic import BaseModel

from medical_voice_ai import tools
from medical_voice_ai.jobs import (
    progress_path,
    queue_lock,
    transcript_path,
)
from medical_voice_ai.tools import fail_job, read_progress

logger = logging.getLogger(__name__)
PREFIX = "/api/v1/transcripts"
OUTPUT_DIR = Path(
    os.environ.get(
        "MEDICAL_VOICE_AI_OUTPUT_DIR", str(tools.ROOT / "storage/output/transcripts")
    )
).resolve()
JOB_TIMEOUT = float(os.environ.get("MEDICAL_VOICE_AI_JOB_TIMEOUT", "600"))
if not math.isfinite(JOB_TIMEOUT) or JOB_TIMEOUT <= 0:
    raise ValueError(
        "MEDICAL_VOICE_AI_JOB_TIMEOUT must be a positive number of seconds"
    )
router = APIRouter(prefix=PREFIX, tags=["Transcript"])
QUEUE_DIRS = ("pending", "processing", "progress")
CLEANUP_INTERVAL_SECONDS = 600
JOB_RETENTION_SECONDS = 86400


class UploadReceipt(BaseModel):
    transcript_url: str


class ProofreadingRequest(BaseModel):
    transcript: dict[str, Any]
    instructions: str


class AsrTextResponse(BaseModel):
    asr: str


def valid_filename(filename: str) -> bool:
    return (
        bool(filename)
        and filename == filename.strip(" .")
        and not any(char in '<>:"/\\|?*' or ord(char) < 32 for char in filename)
    )


def start_worker(source: Path, job_id: str) -> psutil.Popen:
    return psutil.Popen(
        [
            sys.executable,
            "-m",
            "medical_voice_ai.transcript_worker",
            str(source),
            job_id,
        ],
        stdin=subprocess.DEVNULL,
    )


def process_is_live(process: psutil.Process) -> bool:
    with suppress(psutil.NoSuchProcess):
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    return False


def live_worker(progress: tools.ProgressResult) -> psutil.Process | None:
    pid, created = progress.get("worker_pid"), progress.get("worker_created")
    if not pid or not created:
        return None
    with suppress(psutil.NoSuchProcess):
        process = psutil.Process(pid)
        if process.create_time() == created and process_is_live(process):
            return process
    return None


def suspend_tree(process: psutil.Process, suspended: list[psutil.Process]) -> None:
    with suppress(psutil.NoSuchProcess):
        if not process_is_live(process):
            return
        if process.status() != psutil.STATUS_STOPPED:
            process.suspend()
        suspended.append(process)
        deadline = monotonic() + 0.5
        while process.status() != psutil.STATUS_STOPPED:
            if not process_is_live(process):
                return
            if monotonic() >= deadline:
                raise RuntimeError(f"Could not suspend process {process.pid}")
            sleep(0.025)
        for child in process.children():
            suspend_tree(child, suspended)


def stop_worker(worker: psutil.Process) -> None:
    suspended: list[psutil.Process] = []
    try:
        suspend_tree(worker, suspended)
        # Confirm each child stops before terminating its parent. A restarted API
        # can still find live descendants through the recorded worker.
        for process in reversed(suspended):
            with suppress(psutil.NoSuchProcess):
                process.kill()
            deadline = monotonic() + 0.5
            while process_is_live(process):
                if monotonic() >= deadline:
                    raise RuntimeError(f"Process {process.pid} is still running")
                sleep(0.025)
    except (OSError, RuntimeError, psutil.Error):
        for process in reversed(suspended):
            with suppress(psutil.Error):
                process.resume()
        raise


def exceeded_deadline(progress: tools.ProgressResult) -> bool:
    if deadline := progress.get("deadline"):
        cutoff = datetime.fromisoformat(deadline)
        if end_time := progress["end_time"]:
            return datetime.fromisoformat(end_time) >= cutoff
        return datetime.now(UTC) >= cutoff
    return False


def record_timeout(progress_file: Path, reason: Exception) -> bool:
    # A hung worker may hold the progress lock. Stop it even if the write must wait.
    with suppress(FileLockTimeout, OSError), tools.JSON_FILE_LOCK.acquire(timeout=0):
        progress = read_progress(progress_file)
        if f"[Upload] Error: {reason}\n" not in progress["msg"]:
            fail_job(progress_file, reason, force=True)
        return True
    return False


def legacy_paths(filename: str, suffix: str) -> tuple[Path, ...]:
    job = OUTPUT_DIR / filename
    if not job.is_dir() or job.is_symlink() or job.resolve().parent != OUTPUT_DIR:
        return ()
    name = f"{filename}{suffix}"
    work = job / "work"
    if work.is_dir() and work.resolve().parent == job.resolve():
        return work / name, job / name
    return (job / name,)


def related_audio(directory: Path, filename: str) -> list[Path]:
    if not directory.is_dir():
        return []
    return [
        path
        for path in directory.iterdir()
        if path.is_file()
        and (
            (
                os.path.normcase(path.stem) == os.path.normcase(filename)
                and path.suffix.lower() != ".json"
            )
            or os.path.normcase(path.name)
            == os.path.normcase(filename + tools.CONVERTED_SUFFIX)
        )
    ]


def staging_paths(target: Path, *, prefix: str = "") -> list[Path]:
    name = os.path.normcase(f".{prefix}{target.name}")
    return [
        path
        for path in target.parent.iterdir()
        if os.path.normcase(path.name.rsplit(".", 1)[0]) == name
        and path.is_dir()
        and not path.is_symlink()
        and path.resolve().parent == target.parent.resolve()
    ]


def remove_staging_files(target: Path, *, prefix: str = "") -> None:
    for path in staging_paths(target, prefix=prefix):
        rmtree(path)


def _enqueue_audio_stream(
    upload_name: str, stream: Any, speakers: int
) -> UploadReceipt:
    if speakers != -1 and speakers < 1:
        raise HTTPException(
            400, "speakers must be -1 (automatic) or a positive integer"
        )
    filestem = Path(upload_name).stem
    if (
        not valid_filename(upload_name)
        or not valid_filename(filestem)
        or filestem.lower().endswith((".progress", ".converted"))
        or Path(upload_name).suffix.lower() == ".json"
    ):
        raise HTTPException(400, "Invalid audio filename")

    target = OUTPUT_DIR / "pending" / upload_name
    progress_file = progress_path(OUTPUT_DIR, filestem)
    job_id = uuid4().hex
    try:
        with queue_lock(OUTPUT_DIR, "scheduler"):
            _delete_job_files(filestem)
            with TemporaryDirectory(
                dir=target.parent, prefix=f".upload.{filestem}."
            ) as directory:
                staged = Path(directory) / upload_name
                with staged.open("xb") as destination:
                    copyfileobj(stream, destination)
                queued = tools.initial_progress_result(status="pending")
                queued["job_id"] = job_id
                if speakers != -1:
                    queued["speakers"] = speakers
                queued["msg"] = "[Upload] Waiting in queue\n"
                staged.replace(target)
                try:
                    tools.write_json(progress_file, queued)
                except OSError as error:
                    fail_job(progress_file, error)
                    raise
    except FileLockTimeout as error:
        raise HTTPException(409, "The transcript job is still processing") from error

    url = f"{PREFIX}/{quote(filestem, safe='')}"
    return UploadReceipt(transcript_url=f"{url}.json")


@router.post(
    "/upload",
    status_code=202,
    summary="Upload a media file to get the transcript",
)
def upload_transcript(
    file: Annotated[UploadFile, File(description="Local audio file")],
    speakers: Annotated[
        int, Query(description="Number of speakers (-1 for automatic)")
    ] = -1,
) -> UploadReceipt:
    """上傳音檔並排入轉錄佇列。

    請務必等待此上傳 API 回應完成（202 Accepted）後，再呼叫讀取 JSON API；
    若上傳同名檔案（同 filestem），會在排隊前立即清除舊的進度與逐字稿 JSON 檔並重新建立任務。
    """
    if file.size == 0:
        raise HTTPException(400, "The audio file is empty")
    return _enqueue_audio_stream(file.filename or "", file.file, speakers)


@router.post(
    "/upload_for_asr",
    summary="Upload a media file to get the ASR result (without proofreading)",
)
def upload_asr_only(
    file: Annotated[UploadFile, File(description="Local audio or video file")],
    delete_on_finished: Annotated[
        bool,
        Query(
            description="Delete uploaded and converted files after transcription finishes",
        ),
    ] = False,
) -> AsrTextResponse:
    """上傳媒體檔，轉為 ASR 專用格式並送往 whisper-server，直接回傳辨識文字。"""
    upload_name = file.filename or ""
    filestem = Path(upload_name).stem
    if (
        not valid_filename(upload_name)
        or not valid_filename(filestem)
        or filestem.lower().endswith((".progress", ".converted"))
        or Path(upload_name).suffix.lower() == ".json"
    ):
        raise HTTPException(400, "Invalid audio filename")
    if file.size == 0:
        raise HTTPException(400, "The audio file is empty")

    work_dir = OUTPUT_DIR / "asr" / f"{filestem}-{uuid4().hex[:8]}"
    work_dir.mkdir(parents=True, exist_ok=True)
    source = work_dir / upload_name
    converted = work_dir / f"{filestem}{tools.CONVERTED_SUFFIX}"
    try:
        with source.open("wb") as destination:
            copyfileobj(file.file, destination)
        if source.stat().st_size == 0:
            raise HTTPException(400, "The audio file is empty")
        text = tools.transcribe_asr_text(
            source,
            converted,
            whisper_url=os.environ.get(
                "MEDICAL_VOICE_AI_WHISPER_URL", tools.DEFAULT_WHISPER_URL
            ),
        )
        return AsrTextResponse(asr=text)
    except tools.WhisperServerError as error:
        raise HTTPException(502, str(error)) from error
    except (RuntimeError, ValueError) as error:
        raise HTTPException(400, str(error)) from error
    finally:
        if delete_on_finished:
            rmtree(work_dir, ignore_errors=True)


@router.post(
    "/local",
    status_code=202,
    summary="Enqueue a job to get the transcript",
)
def enqueue_local_transcript(
    filepath: Annotated[str, Query(description="Local audio file path")],
    speakers: Annotated[
        int, Query(description="Number of speakers (-1 for automatic)")
    ] = -1,
) -> UploadReceipt:
    """複製本機音檔並排入轉錄佇列（不異動原檔）。

    請務必等待此 API 回應完成（202 Accepted）後，再呼叫讀取 JSON API；
    若存在同名任務（同 filestem），會在排隊前立即清除舊的進度與逐字稿 JSON 檔並重新建立任務。
    """
    if not filepath.strip():
        raise HTTPException(400, "Invalid audio filename")
    source = Path(filepath)
    if not source.is_file():
        raise HTTPException(404, "Local audio file not found")
    try:
        if source.stat().st_size == 0:
            raise HTTPException(400, "The audio file is empty")
        with source.open("rb") as stream:
            return _enqueue_audio_stream(source.name, stream, speakers)
    except HTTPException:
        raise
    except OSError as error:
        raise HTTPException(400, f"Could not read local audio file: {error}") from error


@router.post(
    "/{filestem}/proofreading",
    status_code=202,
    summary="Proofread a transcript",
)
def proofread_transcript_endpoint(
    filestem: str, request: ProofreadingRequest
) -> UploadReceipt:
    if not valid_filename(filestem) or filestem.lower().endswith(
        (".progress", ".converted")
    ):
        raise HTTPException(400, "Invalid transcript filestem")
    try:
        tools.validate_proofread_source(request.transcript)
    except (TypeError, ValueError) as error:
        raise HTTPException(400, str(error)) from error

    target = OUTPUT_DIR / "pending" / f"{filestem}.json"
    progress_file = progress_path(OUTPUT_DIR, filestem)
    job_id = uuid4().hex
    try:
        with queue_lock(OUTPUT_DIR, "scheduler"):
            processing = OUTPUT_DIR / "processing"
            converted = processing / (filestem + tools.CONVERTED_SUFFIX)
            if (
                related_audio(processing, filestem)
                or (processing / f"{filestem}.json").is_file()
                or staging_paths(converted)
            ):
                with queue_lock(OUTPUT_DIR, "worker", timeout=0):
                    if progress_file.is_file():
                        progress = read_progress(progress_file)
                        if progress["status"] == "processing" or live_worker(progress):
                            raise HTTPException(
                                409, "The transcript job is still processing"
                            )
                    cleanup_audio(processing, filestem)
            cleanup_audio(OUTPUT_DIR / "pending", filestem)
            remove_staging_files(OUTPUT_DIR / "pending" / filestem, prefix="upload.")
            with TemporaryDirectory(
                dir=target.parent, prefix=f".upload.{filestem}."
            ) as directory:
                staged = Path(directory) / target.name
                staged.write_text(
                    json.dumps(
                        {
                            "transcript": request.transcript,
                            "instructions": request.instructions,
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                queued = tools.initial_progress_result(status="pending")
                queued["job_id"] = job_id
                queued["msg"] = "[Proofreading] Waiting in queue\n"
                staged.replace(target)
                try:
                    tools.write_json(progress_file, queued)
                except OSError as error:
                    fail_job(progress_file, error)
                    raise
    except FileLockTimeout as error:
        raise HTTPException(409, "The transcript job is still processing") from error

    url = f"{PREFIX}/{quote(filestem, safe='')}"
    return UploadReceipt(transcript_url=f"{url}.json")


def read_job_json(filename: str, suffix: str) -> bytes:
    if not valid_filename(filename):
        raise HTTPException(404, "Transcript file not found")
    primary = OUTPUT_DIR / "progress" / f"{filename}{suffix}"
    for path in (primary, *legacy_paths(filename, suffix)):
        try:
            return tools.read_json_bytes(path)
        except FileNotFoundError:
            continue
    raise HTTPException(404, "Transcript file not found")


def progress_duration(progress: tools.ProgressResult) -> int | None:
    status = progress.get("status")
    if status == "pending":
        return 0
    try:
        start = datetime.fromisoformat(progress["start_time"] or "")
        end = (
            datetime.now(UTC)
            if status == "processing"
            else datetime.fromisoformat(progress["end_time"] or "")
        )
        return max(0, int((end - start).total_seconds()))
    except (KeyError, TypeError, ValueError):
        return None


def _cleanup_finished_job(filestem: str) -> None:
    try:
        with queue_lock(OUTPUT_DIR, "scheduler", timeout=2):
            processing = OUTPUT_DIR / "processing"
            converted = processing / (filestem + tools.CONVERTED_SUFFIX)
            has_processing = (
                related_audio(processing, filestem)
                or (processing / f"{filestem}.json").is_file()
                or bool(staging_paths(converted))
            )
            progress_file = progress_path(OUTPUT_DIR, filestem)
            if has_processing:
                with queue_lock(OUTPUT_DIR, "worker", timeout=2):
                    if progress_file.is_file():
                        progress = read_progress(progress_file)
                        if progress["status"] in ("pending", "processing"):
                            return
                    cleanup_audio(processing, filestem)
            elif progress_file.is_file():
                with tools.JSON_FILE_LOCK:
                    if read_progress(progress_file).get("status") in (
                        "pending",
                        "processing",
                    ):
                        return
            cleanup_audio(OUTPUT_DIR / "pending", filestem)
            remove_staging_files(OUTPUT_DIR / "pending" / filestem, prefix="upload.")
            with tools.JSON_FILE_LOCK:
                transcript_file = transcript_path(OUTPUT_DIR, filestem)
                remove_staging_files(transcript_file)
                remove_staging_files(progress_file)
                legacy_progress = cleanup_legacy_artifacts(filestem)
                transcript_file.unlink(missing_ok=True)
                for path in (*legacy_progress, progress_file):
                    path.unlink(missing_ok=True)
                if legacy_progress:
                    remove_empty_legacy_directories(OUTPUT_DIR / filestem)
    except (FileLockTimeout, OSError, ValueError):
        logger.warning(
            "Could not clean up finished transcript job after read: %s",
            filestem,
            exc_info=True,
        )


@router.get(
    "/cwd",
    response_class=JSONResponse,
    summary="Get the current working directory",
)
def get_cwd() -> JSONResponse:
    """取得服務目前的 working directory（開發除錯用，之後會移除）。"""
    return JSONResponse(
        {"cwd": str(Path.cwd())},
        headers={"Cache-Control": "no-store"},
    )


@router.get(
    "/{filestem}.json",
    response_class=JSONResponse,
    summary="Get job progress and transcript",
)
def get_transcript(
    filestem: str,
    delete_on_finished: Annotated[
        bool,
        Query(
            description="Delete job files after returning a done or failed result",
        ),
    ] = False,
) -> Response:
    """讀取轉錄任務進度與逐字稿 JSON。

    請於上傳（或重新校稿）API 回應完成後再呼叫此端點；
    若在重複上傳尚未回應前提前讀取，可能讀到舊任務檔案或暫時性的 404。
    若設定 `delete_on_finished=true`，當狀態為 `done` 或 `failed` 時會在回傳結果後刪除伺服器上的相關檔案。
    """
    try:
        progress = json.loads(read_job_json(filestem, ".progress.json"))
    except HTTPException as error:
        if error.status_code != 404:
            raise
        data = read_job_json(filestem, ".json")
        if delete_on_finished:
            _cleanup_finished_job(filestem)
        return Response(
            data,
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )
    payload: dict[str, object] = {
        **progress,
        "duration": progress_duration(progress),
    }
    status = progress.get("status")
    if status in ("done", "failed"):
        try:
            transcript = json.loads(read_job_json(filestem, ".json"))
        except HTTPException as error:
            if error.status_code != 404:
                raise
        else:
            if isinstance(transcript, dict):
                payload = {**transcript, **payload}
        if delete_on_finished:
            _cleanup_finished_job(filestem)
    for internal_key in ("job_id", "worker_pid", "worker_created"):
        payload.pop(internal_key, None)
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


def cleanup_audio(directory: Path, filename: str) -> None:
    converted = directory / (filename + tools.CONVERTED_SUFFIX)
    for path in related_audio(directory, filename):
        path.unlink(missing_ok=True)
    if directory.is_dir():
        if directory.name in ("pending", "processing"):
            job_json = directory / f"{filename}.json"
            job_json.unlink(missing_ok=True)
            remove_staging_files(job_json)
        remove_staging_files(converted)


def cleanup_legacy_artifacts(filename: str) -> tuple[Path, ...]:
    if filename.casefold() in QUEUE_DIRS:
        return ()
    transcript_files = legacy_paths(filename, ".json")
    progress_files = legacy_paths(filename, ".progress.json")
    if not progress_files:
        return ()
    for directory in {path.parent for path in progress_files}:
        cleanup_audio(directory, filename)
    for path in (*transcript_files, *progress_files):
        remove_staging_files(path)
    for path in transcript_files:
        path.unlink(missing_ok=True)
    (OUTPUT_DIR / filename / ".job-id").unlink(missing_ok=True)
    return progress_files


def remove_empty_legacy_directories(job: Path) -> None:
    with suppress(OSError):
        (job / "work").rmdir()
    with suppress(OSError):
        job.rmdir()


def _delete_job_files(filename: str) -> None:
    processing = OUTPUT_DIR / "processing"
    converted = processing / (filename + tools.CONVERTED_SUFFIX)
    if (
        related_audio(processing, filename)
        or (processing / f"{filename}.json").is_file()
        or staging_paths(converted)
    ):
        with queue_lock(OUTPUT_DIR, "worker", timeout=0):
            progress_file = progress_path(OUTPUT_DIR, filename)
            if progress_file.is_file():
                progress = read_progress(progress_file)
                if progress["status"] == "processing" or live_worker(progress):
                    raise HTTPException(409, "The transcript job is still processing")
            cleanup_audio(processing, filename)
    cleanup_audio(OUTPUT_DIR / "pending", filename)
    remove_staging_files(OUTPUT_DIR / "pending" / filename, prefix="upload.")
    with tools.JSON_FILE_LOCK:
        transcript_file = transcript_path(OUTPUT_DIR, filename)
        progress_file = progress_path(OUTPUT_DIR, filename)
        remove_staging_files(transcript_file)
        remove_staging_files(progress_file)
        legacy_progress = cleanup_legacy_artifacts(filename)
        transcript_file.unlink(missing_ok=True)
        for path in (*legacy_progress, progress_file):
            path.unlink(missing_ok=True)
        if legacy_progress:
            remove_empty_legacy_directories(OUTPUT_DIR / filename)


@router.delete(
    "/{filestem}",
    status_code=204,
    response_class=Response,
    summary="Delete a transcript",
)
def delete_transcript(filestem: str) -> Response:
    if not valid_filename(filestem) or filestem.lower().endswith(
        (".progress", ".converted")
    ):
        raise HTTPException(404, "Transcript job not found")
    try:
        with queue_lock(OUTPUT_DIR, "scheduler"):
            _delete_job_files(filestem)
    except FileLockTimeout as error:
        raise HTTPException(409, "The transcript job is still processing") from error
    except OSError as error:
        logger.exception("Could not delete transcript job: %s", filestem)
        raise HTTPException(500, "Could not delete all transcript job files") from error
    return Response(status_code=204)


def processing_filename(path: Path) -> str:
    suffix = tools.CONVERTED_SUFFIX
    if path.is_dir() and path.name.startswith(".") and f"{suffix}." in path.name:
        return path.name[1:].rsplit(f"{suffix}.", 1)[0]
    if path.is_file() and path.name.lower().endswith(suffix):
        return path.name[: -len(suffix)]
    if path.is_file() and valid_filename(path.name):
        return path.stem
    return ""


def recover_processing(processing: Path) -> bool:
    names = {processing_filename(path) for path in processing.iterdir()}
    for name in sorted(name for name in names if valid_filename(name)):
        progress_file = progress_path(OUTPUT_DIR, name)
        progress = None
        with suppress(FileNotFoundError, ValueError):
            progress = read_progress(progress_file, locked=False)
        if progress is not None:
            worker = live_worker(progress)
            expired = exceeded_deadline(progress)
            if expired:
                reason = TimeoutError(
                    f"Transcript job timed out after {progress['timeout_seconds']:g} seconds"
                )
                recorded = record_timeout(progress_file, reason)
                if worker is not None:
                    try:
                        stop_worker(worker)
                    except (OSError, RuntimeError, psutil.Error) as error:
                        record_timeout(
                            progress_file,
                            RuntimeError(f"Could not stop the worker: {error}"),
                        )
                if not recorded and not record_timeout(progress_file, reason):
                    return False
            if worker is not None and process_is_live(worker):
                return False
        with queue_lock(OUTPUT_DIR, "worker", timeout=0):
            try:
                final_progress = read_progress(progress_file)
            except FileNotFoundError:
                final_progress = None
            except ValueError as error:
                fail_job(progress_file, error)
                final_progress = None
            if final_progress is not None and live_worker(final_progress):
                return False
            if final_progress is not None and final_progress["status"] in (
                "pending",
                "processing",
            ):
                fail_job(
                    progress_file,
                    RuntimeError("The worker exited before the job finished"),
                )
            cleanup_audio(processing, name)
            with tools.JSON_FILE_LOCK:
                remove_staging_files(progress_file)
                remove_staging_files(transcript_path(OUTPUT_DIR, name))
    return not any(processing.iterdir())


def process_next_upload() -> psutil.Popen | None:
    pending, processing = OUTPUT_DIR / "pending", OUTPUT_DIR / "processing"
    with queue_lock(OUTPUT_DIR, "scheduler", timeout=0):
        if not recover_processing(processing):
            return None
        with queue_lock(OUTPUT_DIR, "worker", timeout=0):
            return claim_upload(pending, processing)


def claim_upload(pending: Path, processing: Path) -> psutil.Popen | None:
    pending_files = [
        path
        for path in pending.iterdir()
        if path.is_file() and valid_filename(path.name)
    ]
    if not pending_files:
        return None
    source = min(pending_files, key=lambda path: (path.stat().st_mtime_ns, path.name))
    progress_file = progress_path(OUTPUT_DIR, source.stem)
    try:
        progress = read_progress(progress_file)
    except (FileNotFoundError, ValueError):
        fail_job(
            progress_file,
            RuntimeError("The upload was interrupted before queueing finished"),
        )
        source.unlink(missing_ok=True)
        return None
    job_id = progress.get("job_id")
    if progress["status"] != "pending" or not job_id:
        fail_job(progress_file, RuntimeError("The queued audio has no active job"))
        source.unlink(missing_ok=True)
        return None
    destination = processing / source.name
    source.replace(destination)
    started = datetime.now(UTC)
    progress["status"] = "processing"
    progress["start_time"] = started.isoformat(timespec="milliseconds")
    progress["timeout_seconds"] = JOB_TIMEOUT
    progress["deadline"] = (started + timedelta(seconds=JOB_TIMEOUT)).isoformat(
        timespec="milliseconds"
    )
    progress["msg"] += "[Upload] Processing started\n"
    tools.write_json(progress_file, progress)
    try:
        worker = start_worker(destination, job_id)
    except (OSError, psutil.Error) as error:
        fail_job(progress_file, error)
        return None
    progress["worker_pid"] = worker.pid
    progress["worker_created"] = worker.create_time()
    tools.write_json(progress_file, progress)
    return worker


def migrate_legacy_queue() -> None:
    # Existing results keep their old paths. Only previously queued audio is moved.
    with (
        queue_lock(OUTPUT_DIR, "scheduler"),
        queue_lock(OUTPUT_DIR, "worker", timeout=0),
    ):
        for job in OUTPUT_DIR.iterdir():
            if not valid_filename(job.name):
                continue
            target_progress = progress_path(OUTPUT_DIR, job.name)
            if target_progress.exists():
                continue
            for previous in legacy_paths(job.name, ".progress.json"):
                if not previous.is_file():
                    continue
                try:
                    progress = read_progress(previous)
                    if progress["status"] == "pending":
                        sources = related_audio(previous.parent, job.name)
                        if sources:
                            source = sources[0]
                            progress.setdefault("job_id", uuid4().hex)
                            source.replace(OUTPUT_DIR / "pending" / source.name)
                            tools.write_json(target_progress, progress)
                            previous.unlink(missing_ok=True)
                        else:
                            fail_job(
                                previous, RuntimeError("Queued audio file is missing")
                            )
                    elif progress["status"] == "processing":
                        fail_job(
                            previous,
                            RuntimeError("The API restarted before the job finished"),
                        )
                except (OSError, ValueError, KeyError):
                    logger.exception(
                        "Could not migrate legacy transcript job: %s", job.name
                    )
                break


def cleanup_unfinished_jobs() -> None:
    pending = OUTPUT_DIR / "pending"
    processing = OUTPUT_DIR / "processing"
    progress_dir = OUTPUT_DIR / "progress"
    with queue_lock(OUTPUT_DIR, "scheduler", timeout=0):
        if processing.is_dir():
            for path in list(processing.iterdir()):
                name = processing_filename(path)
                if not valid_filename(name):
                    continue
                pfile = progress_path(OUTPUT_DIR, name)
                with suppress(FileNotFoundError, ValueError):
                    progress = read_progress(pfile, locked=False)
                    if (worker := live_worker(progress)) is not None:
                        with suppress(OSError, RuntimeError, psutil.Error):
                            stop_worker(worker)

        if progress_dir.is_dir():
            for pfile in list(progress_dir.iterdir()):
                if not pfile.is_file() or not pfile.name.endswith(".progress.json"):
                    continue
                with suppress(FileNotFoundError, ValueError):
                    progress = read_progress(pfile, locked=False)
                    if (worker := live_worker(progress)) is not None:
                        with suppress(OSError, RuntimeError, psutil.Error):
                            stop_worker(worker)

        with queue_lock(OUTPUT_DIR, "worker", timeout=0):
            if pending.is_dir():
                pending_root = pending.resolve()
                for path in list(pending.iterdir()):
                    if (
                        path.is_dir()
                        and not path.is_symlink()
                        and path.name.startswith(".upload.")
                        and path.resolve().parent == pending_root
                    ):
                        rmtree(path)
                    elif path.is_file():
                        if valid_filename(path.name):
                            pfile = progress_path(OUTPUT_DIR, path.stem)
                            try:
                                delete_progress = read_progress(pfile).get(
                                    "status"
                                ) in (
                                    "pending",
                                    "processing",
                                )
                            except (FileNotFoundError, ValueError):
                                delete_progress = True
                            if delete_progress:
                                with tools.JSON_FILE_LOCK:
                                    remove_staging_files(pfile)
                                    pfile.unlink(missing_ok=True)
                        path.unlink(missing_ok=True)

            if processing.is_dir():
                for path in list(processing.iterdir()):
                    name = processing_filename(path)
                    if valid_filename(name):
                        pfile = progress_path(OUTPUT_DIR, name)
                        tfile = transcript_path(OUTPUT_DIR, name)
                        cleanup_audio(processing, name)
                        with tools.JSON_FILE_LOCK:
                            remove_staging_files(pfile)
                            remove_staging_files(tfile)
                            pfile.unlink(missing_ok=True)
                            tfile.unlink(missing_ok=True)
                    if path.exists():
                        if path.is_dir() and not path.is_symlink():
                            rmtree(path)
                        else:
                            path.unlink(missing_ok=True)

            if progress_dir.is_dir():
                for pfile in list(progress_dir.iterdir()):
                    if not pfile.is_file() or not pfile.name.endswith(".progress.json"):
                        continue
                    filestem = pfile.name[: -len(".progress.json")]
                    if not valid_filename(filestem):
                        continue
                    try:
                        progress = read_progress(pfile)
                        unfinished = progress.get("status") in ("pending", "processing")
                    except (FileNotFoundError, ValueError):
                        unfinished = True
                    if not unfinished:
                        continue
                    tfile = transcript_path(OUTPUT_DIR, filestem)
                    with tools.JSON_FILE_LOCK:
                        remove_staging_files(pfile)
                        remove_staging_files(tfile)
                        pfile.unlink(missing_ok=True)
                        tfile.unlink(missing_ok=True)


def cleanup_expired_jobs(
    *,
    now: float | None = None,
    retention_seconds: float = JOB_RETENTION_SECONDS,
) -> None:
    progress_dir = OUTPUT_DIR / "progress"
    if not progress_dir.is_dir():
        return
    cutoff = (time() if now is None else now) - retention_seconds
    with queue_lock(OUTPUT_DIR, "scheduler", timeout=0):
        for pfile in list(progress_dir.iterdir()):
            if not pfile.is_file() or not pfile.name.endswith(".progress.json"):
                continue
            filestem = pfile.name[: -len(".progress.json")]
            if not valid_filename(filestem):
                continue
            try:
                if pfile.stat().st_mtime > cutoff:
                    continue
                progress = read_progress(pfile)
            except (FileNotFoundError, ValueError, OSError):
                continue
            if progress.get("status") not in ("done", "failed"):
                continue
            tfile = transcript_path(OUTPUT_DIR, filestem)
            with tools.JSON_FILE_LOCK:
                remove_staging_files(pfile)
                remove_staging_files(tfile)
                pfile.unlink(missing_ok=True)
                tfile.unlink(missing_ok=True)

        for tfile in list(progress_dir.iterdir()):
            if (
                not tfile.is_file()
                or tfile.suffix.lower() != ".json"
                or tfile.name.endswith(".progress.json")
            ):
                continue
            filestem = tfile.stem
            if (
                not valid_filename(filestem)
                or progress_path(OUTPUT_DIR, filestem).exists()
            ):
                continue
            try:
                if tfile.stat().st_mtime > cutoff:
                    continue
            except OSError:
                continue
            with tools.JSON_FILE_LOCK:
                remove_staging_files(tfile)
                tfile.unlink(missing_ok=True)


def initialize_queue() -> None:
    for directory in QUEUE_DIRS:
        (OUTPUT_DIR / directory).mkdir(parents=True, exist_ok=True)
    with suppress(FileLockTimeout):
        migrate_legacy_queue()
    with suppress(FileLockTimeout):
        cleanup_unfinished_jobs()
    with suppress(FileLockTimeout):
        cleanup_expired_jobs()


def run_upload_queue(stopping: Event) -> None:
    worker = None
    last_cleanup = monotonic()
    while not stopping.is_set():
        if worker is not None and worker.poll() is not None:
            worker = None
        try:
            if started := process_next_upload():
                worker = started
        except FileLockTimeout:
            pass
        except Exception:
            logger.exception("Could not process the transcript queue")
        if monotonic() - last_cleanup >= CLEANUP_INTERVAL_SECONDS:
            try:
                cleanup_expired_jobs()
            except FileLockTimeout:
                pass
            except Exception:
                logger.exception("Could not clean up expired transcript jobs")
            last_cleanup = monotonic()
        stopping.wait(0.25)
    if worker is not None and process_is_live(worker):
        with suppress(OSError, RuntimeError, psutil.Error):
            stop_worker(worker)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    await run_in_threadpool(initialize_queue)
    stopping = Event()
    scheduler = Thread(
        target=run_upload_queue, args=(stopping,), name="transcript-queue", daemon=True
    )
    scheduler.start()
    try:
        yield
    finally:
        stopping.set()
        await run_in_threadpool(scheduler.join)


app = FastAPI(title="Medical Voice AI", lifespan=lifespan)
app.include_router(router)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=10001)
