import argparse
import ctypes
import os
import signal
import sys
from contextlib import suppress
from pathlib import Path

import psutil

from medical_voice_ai import tools
from medical_voice_ai.jobs import (
    progress_path,
    queue_lock,
    transcript_path,
)


def bind_to_parent_process() -> None:
    if not sys.platform.startswith("linux"):
        return
    parent_pid = os.getppid()
    with suppress(OSError, AttributeError):
        libc = ctypes.CDLL("libc.so.6")
        # PR_SET_PDEATHSIG = 1: terminate worker if parent API process exits
        libc.prctl(1, signal.SIGKILL, 0, 0, 0)
    if os.getppid() != parent_pid:
        os._exit(1)


def main() -> int:
    bind_to_parent_process()
    parser = argparse.ArgumentParser(description="Process one uploaded audio file.")
    parser.add_argument("source", type=Path)
    parser.add_argument("job_id")
    args = parser.parse_args()

    source = args.source.absolute()
    root = source.parent.parent
    progress_file = progress_path(root, source.stem)
    with queue_lock(root, "worker"):
        if not source.is_file():
            return 0
        with tools.JSON_FILE_LOCK:
            try:
                progress = tools.read_progress(progress_file)
            except FileNotFoundError:
                return 0
            if (
                progress.get("job_id") != args.job_id
                or progress["status"] != "processing"
            ):
                return 0
            process = psutil.Process()
            progress["worker_pid"] = process.pid
            progress["worker_created"] = process.create_time()
            speakers = progress.get("speakers", -1)
            tools.write_json(progress_file, progress)

        try:
            with tools.guard_job_writes(progress_file):
                if source.suffix.lower() == ".json":
                    tools.proofread_source_file(
                        source,
                        transcript_file=transcript_path(root, source.stem),
                        progress_file=progress_file,
                    )
                else:
                    wav = tools.convert_audio(
                        source, resume_progress=True, progress_file=progress_file
                    )
                    transcript = tools.transcribe_audio(
                        wav,
                        whisper_url=os.environ.get(
                            "MEDICAL_VOICE_AI_WHISPER_URL", tools.DEFAULT_WHISPER_URL
                        ),
                        speakers=speakers,
                        diarization_provider=os.environ.get(
                            "MEDICAL_VOICE_AI_DIARIZATION_PROVIDER", "cuda"
                        ),
                        transcript_file=transcript_path(root, source.stem),
                        progress_file=progress_file,
                    )
                    tools.proofread_transcript(
                        transcript,
                        progress_file=progress_file,
                    )
        except tools.JobCancelled:
            return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
