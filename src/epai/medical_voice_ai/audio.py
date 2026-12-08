import shutil
import subprocess
import time
import wave
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from io import BytesIO
from pathlib import Path

import numpy as np


def find_ffmpeg() -> str | None:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return shutil.which("ffmpeg")


def convert_with_ffmpeg(
    audio_file: Path, wav_file: Path, sample_rate: int = 16000
) -> None:
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError(
            f"Could not find FFmpeg to decode {audio_file.name}. "
            "Install imageio-ffmpeg or FFmpeg and add it to PATH."
        )
    result = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(audio_file),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(wav_file),
        ],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode:
        detail = result.stderr.strip() or f"FFmpeg exited with code {result.returncode}"
        raise RuntimeError(f"Could not decode {audio_file.name}: {detail}")


def read_pcm16_wav(wav_file: Path, sample_rate: int) -> np.ndarray:
    try:
        with wave.open(str(wav_file), "rb") as wav:
            if (
                wav.getcomptype() != "NONE"
                or wav.getsampwidth() != 2
                or wav.getframerate() != sample_rate
                or wav.getnchannels() != 1
            ):
                raise ValueError("Expected a 16 kHz mono PCM_16 WAV")
            frames = wav.readframes(wav.getnframes())
    except wave.Error as error:
        raise ValueError("Expected a 16 kHz mono PCM_16 WAV") from error
    if not frames:
        raise ValueError("Empty audio file")
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0


def write_pcm16_wav(
    target: BytesIO | Path, samples: np.ndarray, sample_rate: int
) -> None:
    pcm = np.round(np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    destination = str(target) if isinstance(target, Path) else target
    with wave.open(destination, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())


@contextmanager
def prepare_audio(
    audio_file: Path, sample_rate: int, report: Callable[[str], None]
) -> Iterator[tuple[np.ndarray, float]]:
    audio_file = audio_file.absolute()
    if not audio_file.is_file():
        raise FileNotFoundError(audio_file)

    try:
        samples = read_pcm16_wav(audio_file, sample_rate)
    except ValueError:
        samples = None

    if samples is not None:
        yield samples, 0.0
        return

    started_at = time.perf_counter()
    converted = audio_file.with_suffix(".converted.wav")
    report(f"[Conversion] Decoding {audio_file.name} with FFmpeg")
    with ExitStack() as cleanup:
        with converted.open("xb"):
            pass
        cleanup.callback(converted.unlink, missing_ok=True)
        convert_with_ffmpeg(audio_file, converted, sample_rate)
        samples = read_pcm16_wav(converted, sample_rate)
        elapsed = time.perf_counter() - started_at
        report(f"[Conversion] 100% (finished): {converted}")
        yield samples, elapsed
