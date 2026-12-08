from pathlib import Path
from typing import Literal

from filelock import FileLock


def queue_lock(
    root: Path,
    purpose: Literal["scheduler", "worker"],
    *,
    timeout: float = 10,
) -> FileLock:
    return FileLock(
        root / ".locks" / f"queue-{purpose}.lock",
        timeout=timeout,
        preserve_lock_file=True,
    )


def transcript_path(root: Path, filename: str) -> Path:
    return root / "progress" / f"{filename}.json"


def progress_path(root: Path, filename: str) -> Path:
    return root / "progress" / f"{filename}.progress.json"
