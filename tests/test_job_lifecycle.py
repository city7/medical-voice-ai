import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from socket import socket
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

import psutil
import pytest
from fastapi import HTTPException
from medical_voice_ai import api, tools
from medical_voice_ai.jobs import progress_path, transcript_path

PREFIX = "/api/v1/transcripts"


def request(base, path, method="GET", body=None):
    headers = {"Content-Type": "multipart/form-data; boundary=test"} if body else {}
    req = Request(base + path, data=body, headers=headers, method=method)
    try:
        with urlopen(req, timeout=5) as response:
            data = response.read()
            return response.status, json.loads(data) if data else None
    except HTTPError as error:
        return error.code, json.load(error)


def wait_for(check, timeout=15):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        try:
            if result := check():
                return result
        except URLError:
            pass
        sleep(0.05)
    raise AssertionError("Expected state did not arrive")


@pytest.mark.parametrize(
    "restart", ["worker-finishes", "before-deadline", "after-deadline"]
)
def test_restart_preserves_job_ownership_and_fences_old_worker(tmp_path, restart):
    expire = restart != "worker-finishes"
    output = tmp_path / "output"
    worker = tmp_path / "worker.py"
    worker.write_text(
        """
import os
import subprocess
import sys
import time
from pathlib import Path
from medical_voice_ai import tools, transcript_worker

control = Path(os.environ["TRANSCRIPT_TEST_CONTROL"])
job_id = sys.argv[2]
child_pid = control / "child.pid"

def pause():
    (control / (job_id + ".started")).touch()
    until = time.monotonic() + 30
    while not (control / (job_id + ".release")).exists():
        if time.monotonic() >= until:
            raise RuntimeError("Test worker was not released")
        time.sleep(0.04)

def should_time_out(filename):
    return (
        filename == "same"
        and os.environ["TRANSCRIPT_TEST_EXPIRE"] == "1"
        and not child_pid.exists()
    )

def convert(source, **kwargs):
    converted = source.with_suffix(".converted.wav")
    converted.touch()
    if not should_time_out(source.stem):
        pause()
    return converted

def transcribe(source, transcript_file, **kwargs):
    tools.write_json(transcript_file, {"transcript": [{"index": 0, "asr": job_id}]})
    return transcript_file

def proofread(transcript, *, progress_file):
    if should_time_out(transcript.stem):
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdin=subprocess.DEVNULL,
        )
        child_pid.write_text(str(child.pid))
        pause()
    log = tools.ProgressLog(progress_file, resume=True)
    log.append("Completed " + job_id, progress=100, status="done")

if __name__ == "__main__":
    tools.convert_audio = convert
    tools.transcribe_audio = transcribe
    tools.proofread_transcript = proofread
    raise SystemExit(transcript_worker.main())
""",
        encoding="utf-8",
    )
    server = tmp_path / "server.py"
    server.write_text(
        """
import os
import subprocess
import sys
from pathlib import Path
import psutil
import uvicorn
from medical_voice_ai import api

def launch_worker(command, **kwargs):
    assert command[1:3] == ["-m", "medical_voice_ai.transcript_worker"]
    return psutil.Popen(
        [command[0], os.environ["TRANSCRIPT_TEST_WORKER"], *command[3:]],
        **kwargs,
    )

if __name__ == "__main__":
    api.start_worker = lambda source, job_id: launch_worker(
        [sys.executable, "-m", "medical_voice_ai.transcript_worker", str(source), job_id],
        stdin=subprocess.DEVNULL,
    )
    api_pid = Path(os.environ["TRANSCRIPT_TEST_CONTROL"]) / (sys.argv[1] + ".api.pid")
    api_pid.write_text(str(os.getpid()))
    uvicorn.run(api.app, host="127.0.0.1", port=int(sys.argv[1]), log_level="critical")
""",
        encoding="utf-8",
    )
    env = {
        **os.environ,
        "MEDICAL_VOICE_AI_OUTPUT_DIR": str(output),
        "TRANSCRIPT_TEST_CONTROL": str(tmp_path),
        "TRANSCRIPT_TEST_WORKER": str(worker),
        "TRANSCRIPT_TEST_EXPIRE": str(int(expire)),
    }
    processes = []
    worker_ids = []

    def start_server(timeout=60):
        with socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        process = subprocess.Popen(
            [sys.executable, str(server), str(port)],
            env={**env, "MEDICAL_VOICE_AI_JOB_TIMEOUT": str(timeout)},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        processes.append(process)
        base = f"http://127.0.0.1:{port}"
        wait_for(lambda: request(base, "/openapi.json")[0] == 200)
        api_pid = int((tmp_path / f"{port}.api.pid").read_text())
        return base, process, psutil.Process(api_pid)

    def upload(base, content, name="same"):
        body = (
            f'--test\r\nContent-Disposition: form-data; name="file"; filename="{name}.wav"\r\n'.encode()
            + b"Content-Type: audio/wav\r\n\r\n"
            + content
            + b"\r\n--test--\r\n"
        )
        status, receipt = request(base, f"{PREFIX}/upload", "POST", body)
        assert status == 202 and list(receipt) == ["transcript_url"]
        assert receipt["transcript_url"] == f"{PREFIX}/{name}.json"
        job_id = tools.read_progress(progress_path(output, name))["job_id"]
        worker_ids.append(job_id)
        return job_id

    def assert_pending(base, name):
        status, progress = request(base, f"{PREFIX}/{name}.json")
        assert status == 200
        assert (progress["status"], progress["progress"]) == ("pending", 0)
        assert progress["start_time"] is None and progress["end_time"] is None
        assert progress["duration"] == 0

    source = output / "processing" / "same.wav"

    def late_worker(job_id, audio=source):
        process = subprocess.Popen(
            [sys.executable, str(worker), str(audio), job_id], env=env
        )
        processes.append(process)
        return process

    try:
        original_timeout = 8
        base, original, original_api = start_server(original_timeout if expire else 60)
        old_id = upload(base, b"old audio")
        wait_for(lambda: (tmp_path / f"{old_id}.started").is_file())
        queued_id = upload(base, b"next audio", "queued")
        later_id = upload(base, b"later audio", "later")
        discard_id = upload(base, b"discard", "discard")
        assert_pending(base, "queued")
        assert_pending(base, "later")
        assert_pending(base, "discard")
        assert sorted(item.name for item in (output / "pending").iterdir()) == [
            "discard.wav",
            "later.wav",
            "queued.wav",
        ]
        assert source.is_file()
        assert request(base, f"{PREFIX}/now")[0] == 405
        assert request(base, f"{PREFIX}/discard", "DELETE")[0] == 204
        original_progress = request(base, f"{PREFIX}/same.json")[1]
        original_cutoff = datetime.fromisoformat(original_progress["deadline"])
        original_api.kill()
        original.wait(timeout=10)
        if restart == "after-deadline":
            wait_for(lambda: datetime.now(UTC) > original_cutoff)
            on_disk = tools.read_progress(progress_path(output, "same"))
            assert on_disk["status"] == "processing"
            assert psutil.pid_exists(on_disk["worker_pid"])
            assert source.is_file()

        base, _, _ = start_server()
        if restart != "after-deadline":
            assert request(base, f"{PREFIX}/same.json")[1]["status"] == "processing"
            assert request(base, f"{PREFIX}/same", "DELETE")[0] == 409
            assert_pending(base, "queued")
            assert_pending(base, "later")
        if not expire:
            (tmp_path / f"{old_id}.release").touch()
        expected_status = "failed" if expire else "done"
        wait_for(
            lambda: request(base, f"{PREFIX}/same.json")[1]["status"] == expected_status
        )
        wait_for(lambda: (tmp_path / f"{queued_id}.started").is_file())
        assert not source.exists() and not source.with_suffix(".converted.wav").exists()
        if expire:
            progress = request(base, f"{PREFIX}/same.json")[1]
            assert f"timed out after {original_timeout} seconds" in progress["msg"]
            assert progress["end_time"] is not None
            assert progress["deadline"] == original_progress["deadline"]
            assert progress["transcript"][0]["asr"] == old_id
            child_pid = int((tmp_path / "child.pid").read_text())
            try:
                assert psutil.Process(child_pid).status() == psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:
                pass
        queued = request(base, f"{PREFIX}/queued.json")[1]
        assert queued["status"] == "processing" and queued["start_time"] is not None
        assert_pending(base, "later")
        (tmp_path / f"{queued_id}.release").touch()
        wait_for(lambda: (tmp_path / f"{later_id}.started").is_file())
        (tmp_path / f"{later_id}.release").touch()
        wait_for(lambda: request(base, f"{PREFIX}/later.json")[1]["status"] == "done")
        assert not (tmp_path / f"{discard_id}.started").exists()
        wait_for(lambda: not any((output / "processing").iterdir()))
        assert not any((output / "pending").iterdir())
        expected_files = {
            "same.json",
            "same.progress.json",
            "queued.json",
            "queued.progress.json",
            "later.json",
            "later.progress.json",
        }
        assert {path.name for path in (output / "progress").iterdir()} == expected_files
        wait_for(lambda: request(base, f"{PREFIX}/same", "DELETE")[0] == 204)
        assert late_worker(old_id).wait(timeout=10) == 0
        assert not source.exists()
        assert request(base, f"{PREFIX}/same.json")[0] == 404

        new_id = upload(base, b"new audio")
        assert old_id != new_id
        wait_for(lambda: (tmp_path / f"{new_id}.started").is_file())
        old_attempt = late_worker(old_id)
        assert source.read_bytes() == b"new audio"
        (tmp_path / f"{new_id}.release").touch()
        assert old_attempt.wait(timeout=10) == 0
        wait_for(lambda: request(base, f"{PREFIX}/same.json")[1]["status"] == "done")
        transcript = request(base, f"{PREFIX}/same.json")[1]
        assert transcript["transcript"][0]["asr"] == new_id
        wait_for(lambda: request(base, f"{PREFIX}/same", "DELETE")[0] == 204)
        assert request(base, f"{PREFIX}/same", "DELETE")[0] == 204
    finally:
        for job_id in worker_ids:
            (tmp_path / f"{job_id}.release").touch()
        for process in reversed(processes):
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)


@pytest.mark.parametrize("late_write", ["progress", "transcript"])
def test_delete_recovers_after_timed_out_worker_exits(
    tmp_path, monkeypatch, late_write
):
    output = tmp_path / "output"
    monkeypatch.setattr(api, "OUTPUT_DIR", output)
    api.initialize_queue()
    filename = "deadline"
    source = output / "processing" / "deadline.wav"
    source.touch()
    job_id = uuid4().hex
    progress_file = progress_path(output, filename)
    progress = tools.initial_progress_result()
    progress["job_id"] = job_id
    progress["timeout_seconds"] = 5
    progress["deadline"] = (datetime.now(UTC) + timedelta(seconds=5)).isoformat()
    tools.write_json(progress_file, progress)
    ready = tmp_path / "ready"
    release = tmp_path / "release"
    script = """
import sys
import time
from pathlib import Path
from medical_voice_ai import tools, transcript_worker

ready, release = map(Path, sys.argv[3:5])
late_write = sys.argv[5]
sys.argv = sys.argv[:3]

def paused_conversion(source, *, progress_file, **kwargs):
    log = tools.ProgressLog(progress_file, resume=True)
    ready.touch()
    deadline = time.monotonic() + 15
    while not release.exists():
        if time.monotonic() >= deadline:
            raise RuntimeError("Test worker was not released")
        time.sleep(0.04)
    if late_write == "progress":
        log.append("Worker tried to finish", progress=100, status="done")
    else:
        tools.write_json(progress_file.with_name("deadline.json"), {"transcript": []})
    raise AssertionError("A timed-out worker published a result")

tools.convert_audio = paused_conversion
raise SystemExit(transcript_worker.main())
"""

    def deny_stop(_worker):
        raise PermissionError("simulated OS stop denial")

    monkeypatch.setattr(api, "stop_worker", deny_stop)
    worker = subprocess.Popen(
        [
            sys.executable,
            "-c",
            script,
            str(source),
            job_id,
            str(ready),
            str(release),
            late_write,
        ]
    )
    try:
        wait_for(ready.is_file)
        wait_for(lambda: api.exceeded_deadline(tools.read_progress(progress_file)))
        assert not api.process_next_upload()
        failed = tools.read_json_bytes(progress_file)
        result = json.loads(failed)
        assert result["status"] == "failed" and result["progress"] == 0
        assert "timed out after 5 seconds" in result["msg"]
        assert "simulated OS stop denial" in result["msg"]
        with pytest.raises(HTTPException) as conflict:
            api.delete_transcript(filename)
        assert conflict.value.status_code == 409

        release.touch()
        assert worker.wait(timeout=10) == 0
        assert tools.read_json_bytes(progress_file) == failed
        assert not transcript_path(output, filename).exists()
        assert not api.process_next_upload()
        assert not source.exists()
        assert tools.read_json_bytes(progress_file) == failed
        assert api.delete_transcript(filename).status_code == 204
        assert not progress_file.exists()
    finally:
        release.touch()
        if worker.poll() is None:
            worker.kill()
            worker.wait(timeout=10)


def test_interrupted_processing_retains_raw_transcript(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "OUTPUT_DIR", tmp_path)
    api.initialize_queue()
    processing = tmp_path / "processing"
    (processing / "clip.wav").touch()
    (processing / "clip.converted.wav").touch()
    (processing / ".clip.converted.wav.partial").mkdir()
    progress = progress_path(tmp_path, "clip")
    transcript = transcript_path(tmp_path, "clip")
    tools.write_json(progress, tools.initial_progress_result(70))
    raw = {"transcript": [{"index": 0, "asr": "original"}]}
    tools.write_json(transcript, raw)

    assert not api.process_next_upload()
    assert not any(processing.iterdir())
    assert json.loads(tools.read_json_bytes(progress))["status"] == "failed"
    assert json.loads(tools.read_json_bytes(transcript)) == raw
    assert api.delete_transcript("clip").status_code == 204
    assert not progress.exists() and not transcript.exists()


def test_pending_migration_and_delete_missing_files(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "OUTPUT_DIR", tmp_path)
    for directory in api.QUEUE_DIRS:
        (tmp_path / directory).mkdir(parents=True, exist_ok=True)
    legacy = tmp_path / "queued" / "work"
    legacy.mkdir(parents=True)
    original = legacy / "queued.mp3"
    original.write_bytes(b"queued data")
    old_progress = legacy / "queued.progress.json"
    tools.write_json(old_progress, tools.initial_progress_result(status="pending"))

    api.migrate_legacy_queue()
    assert not original.exists() and not old_progress.exists()
    assert (tmp_path / "pending" / original.name).read_bytes() == b"queued data"
    status = api.read_progress(progress_path(tmp_path, "queued"))
    assert status["status"] == "pending" and status["job_id"]

    pending = tmp_path / "pending"
    leftovers = [pending / ".upload.queued.temp", pending / ".upload.other.temp"]
    for path in leftovers:
        path.mkdir()
    assert api.delete_transcript("queued").status_code == 204
    assert api.delete_transcript("queued").status_code == 204
    assert not leftovers[0].exists() and leftovers[1].exists()
    assert not progress_path(tmp_path, "queued").exists()


@pytest.mark.parametrize(
    ("status", "end_time", "expected"),
    [
        ("processing", None, 10),
        ("done", "2026-01-01T00:00:03.950+00:00", 3),
        ("failed", "2026-01-01T00:00:04.200+00:00", 4),
        ("failed", None, None),
    ],
)
def test_progress_duration_is_calculated_in_response(
    tmp_path, monkeypatch, status, end_time, expected
):
    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return cls(2026, 1, 1, 0, 0, 10, 900000, tzinfo=tz)

    monkeypatch.setattr(api, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(api, "datetime", Clock)
    path = progress_path(tmp_path, "clip")
    progress = tools.initial_progress_result()
    progress.update(
        status=status, start_time="2026-01-01T00:00:00+00:00", end_time=end_time
    )
    tools.write_json(path, progress)

    response = api.get_transcript("clip")

    assert json.loads(response.body)["duration"] == expected
    assert "duration" not in json.loads(path.read_bytes())


def test_get_transcript_merges_progress_and_transcript(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "OUTPUT_DIR", tmp_path)
    progress = tools.initial_progress_result(70, status="processing")
    progress_file = progress_path(tmp_path, "clip")
    transcript_file = transcript_path(tmp_path, "clip")
    tools.write_json(progress_file, progress)
    tools.write_json(transcript_file, {"speakers": 1, "transcript": [{"asr": "hi"}]})

    processing_body = json.loads(api.get_transcript("clip").body)
    assert processing_body["status"] == "processing"
    assert processing_body["progress"] == 70
    assert "transcript" not in processing_body

    progress["status"] = "done"
    progress["progress"] = 100
    progress["end_time"] = tools.now_iso8601()
    tools.write_json(progress_file, progress)

    done_body = json.loads(api.get_transcript("clip").body)
    assert done_body["status"] == "done"
    assert done_body["progress"] == 100
    assert done_body["speakers"] == 1
    assert done_body["transcript"] == [{"asr": "hi"}]


def test_delete_preserves_progress_if_legacy_audio_cleanup_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "OUTPUT_DIR", tmp_path)
    api.initialize_queue()
    audio = tmp_path / "clip" / "work" / "clip.wav"
    audio.parent.mkdir(parents=True)
    audio.touch()
    progress = tools.initial_progress_result()
    path = progress_path(tmp_path, "clip")
    old_path = audio.with_suffix(".progress.json")
    tools.write_json(path, progress)
    tools.write_json(old_path, progress)
    original_unlink = type(audio).unlink

    def deny_audio_delete(self, *args, **kwargs):
        if self == audio:
            raise PermissionError("simulated deletion failure")
        return original_unlink(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(type(audio), "unlink", deny_audio_delete)
        with pytest.raises(HTTPException) as failure:
            api.delete_transcript("clip")
        assert failure.value.status_code == 500
        assert path.exists() and old_path.exists()

    assert api.delete_transcript("clip").status_code == 204
    assert not any(item.exists() for item in (audio, path, old_path))


def test_initialize_queue_cleans_incomplete_uploads(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "OUTPUT_DIR", tmp_path)
    pending = tmp_path / "pending"
    progress_dir = tmp_path / "progress"
    pending.mkdir(parents=True)
    progress_dir.mkdir(parents=True)

    staging_dir = pending / ".upload.interrupted.12345"
    staging_dir.mkdir()
    (staging_dir / "interrupted.wav").write_bytes(b"partial")

    orphan_audio = pending / "orphan.wav"
    orphan_audio.write_bytes(b"no progress")

    stale_pending = pending / "stale_done.json"
    stale_pending.write_bytes(b"{}")
    stale_done_progress = progress_path(tmp_path, "stale_done")
    done = tools.initial_progress_result(100)
    done["status"] = "done"
    tools.write_json(stale_done_progress, done)

    processing_dir = tmp_path / "processing"
    processing_dir.mkdir(parents=True)
    dead_audio = processing_dir / "dead.wav"
    dead_audio.write_bytes(b"dead")
    dead_progress = progress_path(tmp_path, "dead")
    dead_transcript = transcript_path(tmp_path, "dead")
    tools.write_json(
        dead_progress, tools.initial_progress_result(30, status="processing")
    )
    tools.write_json(dead_transcript, {"transcript": [{"asr": "partial"}]})

    orphaned_processing_progress = progress_path(tmp_path, "ghost")
    tools.write_json(
        orphaned_processing_progress,
        tools.initial_progress_result(40, status="processing"),
    )

    valid_audio = pending / "valid.wav"
    valid_audio.write_bytes(b"queued")
    valid_progress = progress_path(tmp_path, "valid")
    tools.write_json(valid_progress, tools.initial_progress_result(status="pending"))

    done_transcript = transcript_path(tmp_path, "stale_done")
    tools.write_json(done_transcript, {"transcript": [{"asr": "ok", "content": "ok"}]})
    failed_progress = progress_path(tmp_path, "prev_failed")
    failed = tools.initial_progress_result(10)
    failed["status"] = "failed"
    tools.write_json(failed_progress, failed)

    api.initialize_queue()

    assert not staging_dir.exists()
    assert not orphan_audio.exists()
    assert not stale_pending.exists()
    assert not dead_audio.exists()
    assert not dead_progress.exists()
    assert not dead_transcript.exists()
    assert not orphaned_processing_progress.exists()
    assert not progress_path(tmp_path, "interrupted").exists()
    assert not progress_path(tmp_path, "orphan").exists()
    assert not valid_audio.exists()
    assert not valid_progress.exists()
    assert tools.read_progress(stale_done_progress)["status"] == "done"
    assert done_transcript.exists()
    assert tools.read_progress(failed_progress)["status"] == "failed"


@pytest.mark.parametrize("failing_stage", ["asr", "diarization"])
def test_transcribe_audio_fails_fast_when_either_stage_errors(tmp_path, failing_stage):
    wav = tmp_path / "sample.converted.wav"
    progress_file = tmp_path / "sample.progress.json"
    transcript_file = tmp_path / "sample.json"
    (tmp_path / "sitecustomize.py").write_text(
        """
import os
import time
from medical_voice_ai import diarization, tools

failing = os.environ.get("TEST_FAILING_STAGE")

def fail_asr(*args, **kwargs):
    raise tools.WhisperServerError("simulated ASR failure")

def slow_asr(*args, **kwargs):
    time.sleep(30)
    return []

def fail_diarize(*args, **kwargs):
    raise RuntimeError("simulated diarization failure")

def slow_diarize(*args, **kwargs):
    time.sleep(30)
    return []

if failing == "asr":
    tools.recognize = fail_asr
    tools.diarize = slow_diarize
    diarization.diarize = slow_diarize
elif failing == "diarization":
    tools.recognize = slow_asr
    tools.diarize = fail_diarize
    diarization.diarize = fail_diarize
""",
        encoding="utf-8",
    )
    script = """
import sys
from pathlib import Path
import numpy as np
from medical_voice_ai import audio, tools

wav, progress_file, transcript_file = map(Path, sys.argv[1:4])
audio.write_pcm16_wav(wav, np.zeros(tools.SAMPLE_RATE, dtype=np.float32), tools.SAMPLE_RATE)
tools.write_json(progress_file, tools.initial_progress_result())

try:
    tools.transcribe_audio(
        wav,
        transcript_file=transcript_file,
        progress_file=progress_file,
    )
except Exception as error:
    print(type(error).__name__, str(error))
    raise SystemExit(0)
raise SystemExit(1)
"""
    env = os.environ.copy()
    env["TEST_FAILING_STAGE"] = failing_stage
    env["PYTHONPATH"] = (
        f"{tmp_path}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else str(tmp_path)
    )
    started = monotonic()
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(wav),
            str(progress_file),
            str(transcript_file),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    elapsed = monotonic() - started
    assert result.returncode == 0, result.stderr
    assert elapsed < 10
    progress = json.loads(progress_file.read_bytes())
    assert progress["status"] == "failed"
    if failing_stage == "asr":
        assert "[ASR] Error: simulated ASR failure" in progress["msg"]
    else:
        assert "[Transcription] Error: simulated diarization failure" in progress["msg"]


def test_upload_transcript_overwrites_existing_job_unless_processing(
    tmp_path, monkeypatch
):
    from io import BytesIO

    from fastapi import UploadFile

    monkeypatch.setattr(api, "OUTPUT_DIR", tmp_path)
    api.initialize_queue()

    first = api.upload_transcript(
        UploadFile(file=BytesIO(b"first audio"), filename="note.mp3", size=11)
    )
    assert not hasattr(first, "job_id")
    progress_file = progress_path(tmp_path, "note")
    first_job_id = tools.read_progress(progress_file)["job_id"]
    assert (tmp_path / "pending" / "note.mp3").read_bytes() == b"first audio"

    api.upload_transcript(
        UploadFile(file=BytesIO(b"second audio"), filename="note.wav", size=12)
    )
    second_job_id = tools.read_progress(progress_file)["job_id"]
    assert second_job_id != first_job_id
    assert not (tmp_path / "pending" / "note.mp3").exists()
    assert (tmp_path / "pending" / "note.wav").read_bytes() == b"second audio"

    transcript_file = transcript_path(tmp_path, "note")
    done = tools.initial_progress_result(100)
    done["status"] = "done"
    done["end_time"] = tools.now_iso8601()
    tools.write_json(progress_file, done)
    tools.write_json(transcript_file, {"transcript": [{"asr": "old"}]})
    (tmp_path / "pending" / "note.wav").unlink()

    api.upload_transcript(
        UploadFile(file=BytesIO(b"third audio"), filename="note.wav", size=11)
    )
    third_job_id = tools.read_progress(progress_file)["job_id"]
    assert third_job_id != second_job_id
    assert not transcript_file.exists()
    assert tools.read_progress(progress_file)["status"] == "pending"
    assert (tmp_path / "pending" / "note.wav").read_bytes() == b"third audio"

    (tmp_path / "pending" / "note.wav").replace(tmp_path / "processing" / "note.wav")
    processing = tools.initial_progress_result(10, status="processing")
    tools.write_json(progress_file, processing)
    with pytest.raises(HTTPException) as conflict:
        api.upload_transcript(
            UploadFile(file=BytesIO(b"fourth audio"), filename="note.wav", size=12)
        )
    assert conflict.value.status_code == 409
    assert (tmp_path / "processing" / "note.wav").read_bytes() == b"third audio"


def test_proofread_sends_full_transcript_and_retries_missing_indices(
    tmp_path, monkeypatch
):
    calls = []
    prefixes = []

    def fake_post_json(service, url, api_key, content_type, body):
        payload = json.loads(body.decode("utf-8"))
        prefixes.append(payload["messages"][:2])
        user_data = json.loads(payload["messages"][1]["content"])
        full_transcript = user_data["transcript"]
        target_indices = json.loads(payload["messages"][2]["content"])["target_indices"]
        calls.append((len(full_transcript), target_indices))
        # Simulate first batch dropping indices 4 and 5
        returned = [
            {"index": idx, "content": f"句子{idx}。"}
            for idx in target_indices
            if not (len(calls) == 1 and idx in (4, 5))
        ]
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {"transcript": returned}, ensure_ascii=False
                        )
                    },
                }
            ]
        }

    monkeypatch.setattr(tools, "post_json", fake_post_json)
    transcript_file = transcript_path(tmp_path, "batched")
    progress_file = progress_path(tmp_path, "batched")
    tools.write_json(progress_file, tools.initial_progress_result(70))
    tools.write_json(
        transcript_file,
        {
            "transcript": [
                {"index": i, "asr": "" if i == 2 else f"句子{i}"} for i in range(15)
            ]
        },
    )

    tools.proofread_transcript(transcript_file, progress_file=progress_file)

    assert calls == [
        (15, [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
        (15, [4, 5]),
        (15, [13, 14]),
    ]
    assert all(prefix == prefixes[0] for prefix in prefixes)
    saved = json.loads(transcript_file.read_bytes())["transcript"]
    assert saved[2]["content"] == ""
    assert saved[4]["content"] == "句子4。"
    assert saved[14]["content"] == "句子14。"
    progress = tools.read_progress(progress_file)
    assert progress["status"] == "done"
    assert progress["progress"] == 100
    assert "[Proofreading] 13/15 entries" in progress["msg"]
    assert "[Proofreading] 15/15 entries" in progress["msg"]


def test_proofread_retries_llm_errors_three_times_and_fails_job(tmp_path, monkeypatch):
    attempts = 0

    def succeed_on_fourth_attempt(service, url, api_key, content_type, body):
        nonlocal attempts
        attempts += 1
        if attempts <= 3:
            raise RuntimeError(f"LLM temporary failure #{attempts}")
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {"transcript": [{"index": 0, "content": "您好。"}]},
                            ensure_ascii=False,
                        )
                    },
                }
            ]
        }

    monkeypatch.setattr(tools, "post_json", succeed_on_fourth_attempt)
    transcript_file = transcript_path(tmp_path, "retry")
    progress_file = progress_path(tmp_path, "retry")
    initial_progress = tools.initial_progress_result(70)
    initial_progress["msg"] = "[Upload] Processing started\nAudio duration: 1.000 sec\n"
    tools.write_json(progress_file, initial_progress)
    tools.write_json(transcript_file, {"transcript": [{"index": 0, "asr": "您好"}]})

    tools.proofread_transcript(transcript_file, progress_file=progress_file)

    assert attempts == 4
    done_progress = tools.read_progress(progress_file)
    assert done_progress["status"] == "done"
    assert done_progress["msg"].startswith(
        "[Upload] Processing started\nAudio duration: 1.000 sec\n"
    )
    assert (
        json.loads(transcript_file.read_bytes())["transcript"][0]["content"] == "您好。"
    )

    fail_attempts = 0

    def always_fail(service, url, api_key, content_type, body):
        nonlocal fail_attempts
        fail_attempts += 1
        raise RuntimeError("LLM service unavailable")

    monkeypatch.setattr(tools, "post_json", always_fail)
    failed_transcript = transcript_path(tmp_path, "fail")
    failed_progress = progress_path(tmp_path, "fail")
    tools.write_json(failed_progress, tools.initial_progress_result(70))
    tools.write_json(failed_transcript, {"transcript": [{"index": 0, "asr": "您好"}]})

    with pytest.raises(tools.ProofreadingError, match="LLM service unavailable"):
        tools.proofread_transcript(failed_transcript, progress_file=failed_progress)

    assert fail_attempts == 4
    progress = tools.read_progress(failed_progress)
    assert progress["status"] == "failed"
    assert "[Proofreading] Error:" in progress["msg"]
    assert "LLM service unavailable" in progress["msg"]


def test_upload_speakers_query_param_passed_to_worker(tmp_path, monkeypatch):
    from io import BytesIO

    from fastapi import UploadFile
    from medical_voice_ai import transcript_worker

    monkeypatch.setattr(api, "OUTPUT_DIR", tmp_path)
    api.initialize_queue()

    for bad_speakers in (0, -2):
        with pytest.raises(HTTPException) as exc:
            api.upload_transcript(
                UploadFile(file=BytesIO(b"audio"), filename="talk.wav", size=5),
                speakers=bad_speakers,
            )
        assert exc.value.status_code == 400

    api.upload_transcript(
        UploadFile(file=BytesIO(b"audio"), filename="talk.wav", size=5),
        speakers=2,
    )
    progress_file = progress_path(tmp_path, "talk")
    progress = tools.read_progress(progress_file)
    assert progress["speakers"] == 2

    source = tmp_path / "processing" / "talk.wav"
    (tmp_path / "pending" / "talk.wav").replace(source)
    progress["status"] = "processing"
    tools.write_json(progress_file, progress)

    captured = {}

    def fake_convert(path, **kwargs):
        converted = path.with_suffix(".converted.wav")
        converted.touch()
        return converted

    def fake_transcribe(wav, *, speakers, transcript_file, **kwargs):
        captured["speakers"] = speakers
        tools.write_json(transcript_file, {"transcript": []})
        return transcript_file

    def fake_proofread(transcript, **kwargs):
        return transcript

    monkeypatch.setattr(tools, "convert_audio", fake_convert)
    monkeypatch.setattr(tools, "transcribe_audio", fake_transcribe)
    monkeypatch.setattr(tools, "proofread_transcript", fake_proofread)
    monkeypatch.setattr(
        sys, "argv", ["transcript_worker", str(source), progress["job_id"]]
    )

    assert transcript_worker.main() == 0
    assert captured["speakers"] == 2


def test_proofread_source_endpoint_updates_only_content(tmp_path, monkeypatch):
    from medical_voice_ai import transcript_worker

    monkeypatch.setattr(api, "OUTPUT_DIR", tmp_path)
    api.initialize_queue()

    paths = api.app.openapi()["paths"]
    assert "post" in paths["/api/v1/transcripts/{filestem}/proofreading"]
    assert "get" in paths["/api/v1/transcripts/{filestem}.json"]
    assert "delete" in paths["/api/v1/transcripts/{filestem}"]
    assert "/api/v1/transcripts/proofreading" not in paths

    captured_requests = []

    def fake_post_json(service, url, api_key, content_type, body):
        payload = json.loads(body.decode("utf-8"))
        captured_requests.append(payload)
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "transcript": [
                                    {"index": 0, "content": "請量血壓計。"},
                                    {"index": 1, "content": "好的。"},
                                ]
                            },
                            ensure_ascii=False,
                        )
                    },
                }
            ]
        }

    monkeypatch.setattr(tools, "post_json", fake_post_json)

    source = {
        "speakers": 2,
        "audio_duration": 12.345,
        "custom_meta": "keep-me",
        "transcript": [
            {
                "speaker": 0,
                "start": "00:00.000",
                "end": "00:05.000",
                "asr": "請量血壓劑",
                "content": "請量血壓劑。",
            },
            {
                "speaker": 1,
                "start": "00:05.000",
                "end": "00:07.000",
                "content": "好的",
            },
        ],
    }

    receipt = api.proofread_transcript_endpoint(
        "visit",
        api.ProofreadingRequest(
            transcript=source,
            instructions="把血壓劑改為血壓計",
        ),
    )
    assert receipt.model_dump() == {"transcript_url": "/api/v1/transcripts/visit.json"}
    assert (tmp_path / "pending" / "visit.json").is_file()

    pending_response = json.loads(api.get_transcript("visit").body)
    assert pending_response["status"] == "pending"
    assert "job_id" not in pending_response

    processing_file = tmp_path / "processing" / "visit.json"
    (tmp_path / "pending" / "visit.json").replace(processing_file)
    progress_file = progress_path(tmp_path, "visit")
    progress = tools.read_progress(progress_file)
    progress["status"] = "processing"
    tools.write_json(progress_file, progress)

    with pytest.raises(HTTPException) as conflict:
        api.proofread_transcript_endpoint(
            "visit",
            api.ProofreadingRequest(transcript=source, instructions="again"),
        )
    assert conflict.value.status_code == 409

    monkeypatch.setattr(
        sys, "argv", ["transcript_worker", str(processing_file), progress["job_id"]]
    )
    assert transcript_worker.main() == 0

    assert len(captured_requests) == 1
    assert "把血壓劑改為血壓計" in captured_requests[0]["messages"][0]["content"]
    user_payload = json.loads(captured_requests[0]["messages"][1]["content"])
    assert user_payload["transcript"] == [
        {"index": 0, "asr": "請量血壓劑。"},
        {"index": 1, "asr": "好的"},
    ]

    saved_transcript = json.loads(transcript_path(tmp_path, "visit").read_bytes())
    assert saved_transcript == {
        "speakers": 2,
        "audio_duration": 12.345,
        "custom_meta": "keep-me",
        "transcript": [
            {
                "speaker": 0,
                "start": "00:00.000",
                "end": "00:05.000",
                "asr": "請量血壓劑",
                "content": "請量血壓計。",
            },
            {
                "speaker": 1,
                "start": "00:05.000",
                "end": "00:07.000",
                "content": "好的。",
            },
        ],
    }

    done_response = json.loads(api.get_transcript("visit").body)
    assert done_response["status"] == "done"
    assert done_response["progress"] == 100
    assert done_response["transcript"] == saved_transcript["transcript"]

    with pytest.raises(HTTPException) as bad_source:
        api.proofread_transcript_endpoint(
            "visit",
            api.ProofreadingRequest(transcript={"speakers": 1}, instructions="test"),
        )
    assert bad_source.value.status_code == 400

    with pytest.raises(HTTPException) as bad_name:
        api.proofread_transcript_endpoint(
            "bad/name",
            api.ProofreadingRequest(transcript=source, instructions="test"),
        )
    assert bad_name.value.status_code == 400


def test_proofread_detects_and_retries_merged_or_shifted_indices(monkeypatch):
    calls = []
    originals = [
        "主席好",
        "部長好 我們今天討論醫療法修正草案 那有一個提案呢它非常的重要",
        "針對這個受僱醫師的勞動權益要在醫療法裡面增訂保障專章 首先我要請教一下 醫療法的立法精神是什麼",
        "醫療法的立法精神",
        "就是為了要達成到我們整個國民的健康 提供的醫療服務",
    ]
    aligned = [
        "主席好。",
        "部長好！我們今天討論醫療法修正草案，那有一個提案呢，它非常的重要。",
        "針對這個受僱醫師的勞動權益，要在醫療法裡面增訂保障專章。首先我要請教一下，醫療法的立法精神是什麼？",
        "醫療法的立法精神。",
        "就是為了要達成到我們整個國民的健康，提供的醫療服務。",
    ]

    def fake_post_json(service, url, api_key, content_type, body):
        payload = json.loads(body.decode("utf-8"))
        target_indices = json.loads(payload["messages"][2]["content"])["target_indices"]
        calls.append(target_indices)
        if len(calls) == 1:
            # First attempt merges index 1+2 and shifts 3,4
            returned = [
                {"index": 0, "content": aligned[0]},
                {"index": 1, "content": aligned[1] + aligned[2]},
                {"index": 2, "content": aligned[3]},
                {"index": 3, "content": aligned[4]},
                {"index": 4, "content": "後續其他句子。"},
            ]
        else:
            returned = [
                {"index": idx, "content": aligned[idx]} for idx in target_indices
            ]
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {"transcript": returned}, ensure_ascii=False
                        )
                    },
                }
            ]
        }

    monkeypatch.setattr(tools, "post_json", fake_post_json)
    result = {
        "transcript": [{"index": i, "asr": text} for i, text in enumerate(originals)]
    }

    tools.proofread(result)

    assert calls == [[0, 1, 2, 3, 4], [1, 2, 3, 4]]
    assert [entry["content"] for entry in result["transcript"]] == aligned

    def always_shifted(service, url, api_key, content_type, body):
        payload = json.loads(body.decode("utf-8"))
        target = json.loads(payload["messages"][2]["content"])["target_indices"]
        returned = [
            {
                "index": idx,
                "content": aligned[1] + aligned[2]
                if idx == 1
                else aligned[min(idx + 1, 4)],
            }
            for idx in target
        ]
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {"transcript": returned}, ensure_ascii=False
                        )
                    },
                }
            ]
        }

    monkeypatch.setattr(tools, "post_json", always_shifted)
    with pytest.raises(RuntimeError, match="misaligned response indices"):
        tools.proofread(
            {
                "transcript": [
                    {"index": i, "asr": text} for i, text in enumerate(originals)
                ]
            }
        )


def test_proofread_ignores_extra_valid_indices(monkeypatch):
    originals = [f"句子{i}" for i in range(14)]

    def return_full_transcript(service, url, api_key, content_type, body):
        payload = json.loads(body.decode("utf-8"))
        assert payload["max_tokens"] >= 2048
        returned = [{"index": i, "content": f"句子{i}。"} for i in range(14)]
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {"transcript": returned}, ensure_ascii=False
                        )
                    },
                }
            ]
        }

    monkeypatch.setattr(tools, "post_json", return_full_transcript)
    result = {
        "transcript": [{"index": i, "asr": text} for i, text in enumerate(originals)]
    }

    tools.proofread(result)

    assert [entry["content"] for entry in result["transcript"]] == [
        f"句子{i}。" for i in range(14)
    ]


def test_get_transcript_delete_on_finished(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "OUTPUT_DIR", tmp_path)
    api.initialize_queue()

    # 1. pending / processing should NOT be deleted even with delete_on_finished=True
    pfile = progress_path(tmp_path, "clip")
    tfile = transcript_path(tmp_path, "clip")
    pending_audio = tmp_path / "pending" / "clip.wav"
    pending_audio.write_bytes(b"audio")
    tools.write_json(pfile, tools.initial_progress_result(status="pending"))

    assert (
        json.loads(api.get_transcript("clip", delete_on_finished=True).body)["status"]
        == "pending"
    )
    assert pfile.exists() and pending_audio.exists()

    # 2. done while processing/ still has files and worker subprocess briefly holds lock
    pending_audio.replace(tmp_path / "processing" / "clip.wav")
    done = tools.initial_progress_result(100)
    done["status"] = "done"
    done["end_time"] = tools.now_iso8601()
    tools.write_json(pfile, done)
    tools.write_json(tfile, {"transcript": [{"asr": "hi", "content": "hi."}]})

    ready = tmp_path / "lock.ready"
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import sys, time; from pathlib import Path; "
                "from medical_voice_ai.jobs import queue_lock; "
                "root, ready = Path(sys.argv[1]), Path(sys.argv[2]); "
                "lock = queue_lock(root, 'worker'); "
                "lock.acquire(); ready.touch(); time.sleep(0.25); lock.release()"
            ),
            str(tmp_path),
            str(ready),
        ]
    )
    try:
        wait_for(ready.is_file)
        done_body = json.loads(api.get_transcript("clip", delete_on_finished=True).body)
    finally:
        holder.wait(timeout=5)

    assert done_body["status"] == "done"
    assert done_body["transcript"] == [{"asr": "hi", "content": "hi."}]
    assert not pfile.exists()
    assert not tfile.exists()
    assert not (tmp_path / "processing" / "clip.wav").exists()

    with pytest.raises(HTTPException) as not_found:
        api.get_transcript("clip")
    assert not_found.value.status_code == 404

    # 3. failed should also be deleted when delete_on_finished=True
    failed_pfile = progress_path(tmp_path, "err")
    failed = tools.initial_progress_result(10)
    failed["status"] = "failed"
    failed["end_time"] = tools.now_iso8601()
    failed["msg"] = "[ASR] Error: boom\n"
    tools.write_json(failed_pfile, failed)

    failed_body = json.loads(api.get_transcript("err", delete_on_finished=True).body)
    assert failed_body["status"] == "failed"
    assert not failed_pfile.exists()


def test_cleanup_expired_jobs_deletes_only_old_finished_files(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "OUTPUT_DIR", tmp_path)
    api.initialize_queue()

    now = 1_800_000_000.0
    expired_mtime = now - api.JOB_RETENTION_SECONDS - 60
    fresh_mtime = now - 3600

    # Expired done job -> should be deleted
    old_done_p = progress_path(tmp_path, "old_done")
    old_done_t = transcript_path(tmp_path, "old_done")
    done = tools.initial_progress_result(100)
    done["status"] = "done"
    tools.write_json(old_done_p, done)
    tools.write_json(old_done_t, {"transcript": [{"asr": "a", "content": "a."}]})
    os.utime(old_done_p, (expired_mtime, expired_mtime))

    # Expired failed job -> should be deleted
    old_failed_p = progress_path(tmp_path, "old_failed")
    failed = tools.initial_progress_result(10)
    failed["status"] = "failed"
    tools.write_json(old_failed_p, failed)
    os.utime(old_failed_p, (expired_mtime, expired_mtime))

    # Expired orphan .json without .progress.json -> should be deleted
    old_orphan_t = transcript_path(tmp_path, "old_orphan")
    tools.write_json(old_orphan_t, {"transcript": []})
    os.utime(old_orphan_t, (expired_mtime, expired_mtime))

    # Expired pending / processing job -> should NOT be deleted
    old_pending_p = progress_path(tmp_path, "old_pending")
    tools.write_json(old_pending_p, tools.initial_progress_result(status="pending"))
    os.utime(old_pending_p, (expired_mtime, expired_mtime))

    # Fresh done job (< 1 day) -> should NOT be deleted
    fresh_done_p = progress_path(tmp_path, "fresh_done")
    fresh_done_t = transcript_path(tmp_path, "fresh_done")
    tools.write_json(fresh_done_p, done)
    tools.write_json(fresh_done_t, {"transcript": [{"asr": "b", "content": "b."}]})
    os.utime(fresh_done_p, (fresh_mtime, fresh_mtime))

    api.cleanup_expired_jobs(now=now)

    assert not old_done_p.exists()
    assert not old_done_t.exists()
    assert not old_failed_p.exists()
    assert not old_orphan_t.exists()
    assert old_pending_p.exists()
    assert fresh_done_p.exists()
    assert fresh_done_t.exists()


def test_find_ffmpeg_prefers_imageio_ffmpeg(monkeypatch):
    from types import SimpleNamespace

    from medical_voice_ai import audio

    monkeypatch.setitem(
        sys.modules,
        "imageio_ffmpeg",
        SimpleNamespace(get_ffmpeg_exe=lambda: "/opt/imageio/ffmpeg"),
    )
    monkeypatch.setattr(audio.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    assert audio.find_ffmpeg() == "/opt/imageio/ffmpeg"

    def raise_runtime_error():
        raise RuntimeError("No ffmpeg exe could be found")

    monkeypatch.setitem(
        sys.modules,
        "imageio_ffmpeg",
        SimpleNamespace(get_ffmpeg_exe=raise_runtime_error),
    )
    assert audio.find_ffmpeg() == "/usr/bin/ffmpeg"


def test_enqueue_local_transcript_copies_file_without_modifying_source(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(api, "OUTPUT_DIR", tmp_path / "output")
    api.initialize_queue()

    paths = api.app.openapi()["paths"]
    assert "post" in paths["/api/v1/transcripts/local"]

    with pytest.raises(HTTPException) as missing:
        api.enqueue_local_transcript(str(tmp_path / "missing.wav"))
    assert missing.value.status_code == 404

    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(HTTPException) as empty_exc:
        api.enqueue_local_transcript(str(empty))
    assert empty_exc.value.status_code == 400

    json_file = tmp_path / "data.json"
    json_file.write_bytes(b"{}")
    with pytest.raises(HTTPException) as bad_ext:
        api.enqueue_local_transcript(str(json_file))
    assert bad_ext.value.status_code == 400

    source_dir = tmp_path / "media"
    source_dir.mkdir()
    source_file = source_dir / "media_123.wav"
    source_file.write_bytes(b"original audio bytes")

    receipt = api.enqueue_local_transcript(str(source_file), speakers=2)
    assert receipt.model_dump() == {
        "transcript_url": "/api/v1/transcripts/media_123.json"
    }

    queued_copy = api.OUTPUT_DIR / "pending" / "media_123.wav"
    assert queued_copy.read_bytes() == b"original audio bytes"
    progress = tools.read_progress(progress_path(api.OUTPUT_DIR, "media_123"))
    assert progress["status"] == "pending"
    assert progress["speakers"] == 2

    assert api.delete_transcript("media_123").status_code == 204
    assert source_file.exists()
    assert source_file.read_bytes() == b"original audio bytes"


def test_get_cwd_returns_current_working_directory(tmp_path, monkeypatch):
    paths = api.app.openapi()["paths"]
    assert "get" in paths["/api/v1/transcripts/cwd"]

    monkeypatch.chdir(tmp_path)
    body = json.loads(api.get_cwd().body)
    assert body == {"cwd": str(tmp_path)}


def test_upload_asr_only_returns_text_and_respects_delete_on_finished(
    tmp_path, monkeypatch
):
    from io import BytesIO

    import numpy as np
    from fastapi import UploadFile
    from medical_voice_ai import audio

    monkeypatch.setattr(api, "OUTPUT_DIR", tmp_path)
    api.initialize_queue()

    paths = api.app.openapi()["paths"]
    assert "post" in paths["/api/v1/transcripts/upload_for_asr"]
    assert "/api/v1/transcripts/asr/upload" not in paths

    with pytest.raises(HTTPException) as bad_name:
        api.upload_asr_only(
            UploadFile(file=BytesIO(b"{}"), filename="bad.json", size=2)
        )
    assert bad_name.value.status_code == 400

    with pytest.raises(HTTPException) as empty_file:
        api.upload_asr_only(UploadFile(file=BytesIO(b""), filename="empty.mp3", size=0))
    assert empty_file.value.status_code == 400

    def fake_convert(source, wav_file, sample_rate=16000):
        audio.write_pcm16_wav(
            wav_file, np.zeros(sample_rate, dtype=np.float32), sample_rate
        )

    monkeypatch.setattr(tools, "convert_with_ffmpeg", fake_convert)
    monkeypatch.setattr(
        tools.WhisperServer,
        "_request",
        lambda self, samples, sample_rate: {"text": " 你好，今天哪裡不舒服？ "},
    )

    # 1. delete_on_finished=True removes work directory
    res_deleted = api.upload_asr_only(
        UploadFile(file=BytesIO(b"fake media"), filename="clip.mp4", size=10),
        delete_on_finished=True,
    )
    assert res_deleted.asr == "你好，今天哪裡不舒服？"
    asr_dir = tmp_path / "asr"
    assert asr_dir.is_dir() and not any(asr_dir.iterdir())

    # 2. delete_on_finished=False keeps source and converted wav
    res_kept = api.upload_asr_only(
        UploadFile(file=BytesIO(b"fake media"), filename="clip.mp4", size=10),
        delete_on_finished=False,
    )
    assert res_kept.asr == "你好，今天哪裡不舒服？"
    kept_dirs = list(asr_dir.iterdir())
    assert len(kept_dirs) == 1
    assert (kept_dirs[0] / "clip.mp4").is_file()
    assert (kept_dirs[0] / "clip.converted.wav").is_file()

    # 3. WhisperServerError -> 502
    def fail_request(self, samples, sample_rate):
        raise tools.WhisperServerError("whisper-server down")

    monkeypatch.setattr(tools.WhisperServer, "_request", fail_request)
    with pytest.raises(HTTPException) as server_err:
        api.upload_asr_only(
            UploadFile(file=BytesIO(b"fake media"), filename="clip.mp4", size=10),
            delete_on_finished=True,
        )
    assert server_err.value.status_code == 502
