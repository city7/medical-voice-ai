import copy
import json
import math
import re
import ssl
import sys
import time
import wave
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from difflib import SequenceMatcher
from functools import partial
from http.client import HTTPException
from io import BytesIO
from multiprocessing import get_context
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory
from typing import Literal, NotRequired, TypedDict
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4

import numpy as np
from filelock import FileLock

from medical_voice_ai.audio import (
    convert_with_ffmpeg,
    prepare_audio,
    read_pcm16_wav,
    write_pcm16_wav,
)
from medical_voice_ai.diarization import (
    SpeakerSegment,
    diarize,
    extract_speaker_embedding,
)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WHISPER_URL = "http://127.0.0.1:8081/inference"
DEFAULT_WHISPER_TIMEOUT = 120.0
SAMPLE_RATE = 16000
ASR_CHUNK_SECONDS = 25
CONVERTED_SUFFIX = ".converted.wav"
PROOFREAD_BATCH_SIZE = 12
LLM_MAX_RETRIES = 3
PROGRESS_WEIGHTS = {"ASR": 27, "Diarization": 43, "Proofreading": 30}
TRANSCRIPTION_PROGRESS = 100 - PROGRESS_WEIGHTS["Proofreading"]
JSON_FILE_LOCK = FileLock(
    Path.home() / ".cache" / "medical-voice-ai" / "json-files.lock",
    timeout=10,
    preserve_lock_file=True,
)
_JOB_PROGRESS_FILE: ContextVar[Path | None] = ContextVar(
    "job_progress_file", default=None
)
QWEN_LLM_URL = "https://172.22.128.8/llm/v1/chat/completions"
QWEN_LLM_API_KEY = "sk-kiosk-e9e7006809e5ca0969fe4d682c317619dd405602cbb1a429"
QWEN_LLM_MODEL = "qwen3.6:35b-a3b"

GEMMA4_LLM_BASE_URL = "http://172.22.132.148:8088/v1"
GEMMA4_LLM_URL = f"{GEMMA4_LLM_BASE_URL}/chat/completions"
GEMMA4_LLM_API_KEY = ""
GEMMA4_LLM_MODELS = ("gemma4",)
GEMMA4_LLM_MODEL = GEMMA4_LLM_MODELS[0]

LLM_URL = QWEN_LLM_URL
LLM_API_KEY = QWEN_LLM_API_KEY
LLM_MODEL = QWEN_LLM_MODEL
LLM_TIMEOUT = 180


class WhisperServerError(RuntimeError):
    pass


class ProofreadingError(RuntimeError):
    pass


class JobCancelled(RuntimeError):
    pass


@dataclass(frozen=True)
class AsrSegment:
    start: float
    end: float
    content: str
    has_timestamps: bool = True


@dataclass(frozen=True)
class WhisperServer:
    url: str
    timeout: float

    def __post_init__(self) -> None:
        endpoint = urlsplit(self.url)
        if endpoint.scheme not in {"http", "https"} or not endpoint.hostname:
            raise ValueError("--whisper-url must be an HTTP or HTTPS inference URL")
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("--whisper-timeout must be a positive number of seconds")

    def transcribe(
        self, samples: np.ndarray, sample_rate: int, offset_samples: int
    ) -> list[AsrSegment]:
        payload = self._request(samples, sample_rate)
        text = payload.get("text", "")
        segments = payload.get("segments", [])
        if (
            not isinstance(text, str)
            or not isinstance(segments, list)
            or not ("text" in payload or "segments" in payload)
        ):
            raise WhisperServerError(
                "Invalid transcription response from whisper-server"
            )

        chunk_start = offset_samples / sample_rate
        chunk_end = (offset_samples + len(samples)) / sample_rate
        result = []
        for segment in segments:
            if not isinstance(segment, dict) or not isinstance(
                segment.get("text"), str
            ):
                raise WhisperServerError(
                    "Invalid transcription segment from whisper-server"
                )
            content = segment["text"].strip()
            if not content:
                continue

            start = segment.get("start")
            end = segment.get("end")
            if (
                isinstance(start, (int, float))
                and isinstance(end, (int, float))
                and math.isfinite(start)
                and math.isfinite(end)
            ):
                absolute_start = chunk_start + max(start, 0.0)
                absolute_end = min(chunk_start + end, chunk_end)
                if absolute_end > absolute_start:
                    result.append(AsrSegment(absolute_start, absolute_end, content))
                    continue

            result.append(
                AsrSegment(chunk_start, chunk_end, content, has_timestamps=False)
            )

        full_text = text.strip()
        segment_text = "".join(part.content for part in result)
        if full_text and "".join(segment_text.split()) != "".join(full_text.split()):
            return [AsrSegment(chunk_start, chunk_end, full_text, has_timestamps=False)]
        return result

    def _request(self, samples: np.ndarray, sample_rate: int) -> dict[str, object]:
        wav = BytesIO()
        write_pcm16_wav(wav, samples, sample_rate)
        boundary = uuid4().hex
        fields = {
            "response_format": "verbose_json",
            "language": "auto",
            "no_timestamps": "false",
            "token_timestamps": "false",
            "no_language_probabilities": "true",
        }
        parts = [
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode(
                "ascii"
            )
            for name, value in fields.items()
        ]
        parts.extend(
            (
                (
                    f"--{boundary}\r\n"
                    'Content-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
                    "Content-Type: audio/wav\r\n\r\n"
                ).encode("ascii"),
                wav.getvalue(),
                f"\r\n--{boundary}--\r\n".encode("ascii"),
            )
        )
        request = Request(
            self.url,
            data=b"".join(parts),
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Accept": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
        except HTTPError as error:
            raise WhisperServerError(
                f"whisper-server returned HTTP {error.code} at {self.url}"
            ) from error
        except (OSError, HTTPException) as error:
            raise WhisperServerError(
                f"Could not complete request to whisper-server at {self.url}: {error}"
            ) from error
        except ValueError as error:
            raise WhisperServerError(
                "whisper-server did not return valid JSON"
            ) from error

        if not isinstance(result, dict) or "error" in result:
            raise WhisperServerError("whisper-server did not return a transcription")
        return result


class TranscriptEntry(TypedDict):
    index: NotRequired[int]
    speaker: int | None
    start: str
    end: str
    asr: str
    content: NotRequired[str]


class TranscriptResult(TypedDict):
    speakers: int
    audio_duration: float
    asr_time: float
    diarization_time: float
    proofreading_time: NotRequired[float]
    proofreading_model: NotRequired[str]
    transcript: list[TranscriptEntry]


type ProgressStatus = Literal["pending", "processing", "done", "failed"]


class ProgressResult(TypedDict):
    msg: str
    progress: int
    conversion_time: float | None
    status: ProgressStatus
    start_time: str | None
    end_time: str | None
    job_id: NotRequired[str]
    speakers: NotRequired[int]
    timeout_seconds: NotRequired[float]
    deadline: NotRequired[str]
    worker_pid: NotRequired[int]
    worker_created: NotRequired[float]


type ProgressEvent = tuple[str, int, str]


def report_progress(
    events: Queue[ProgressEvent],
    stage: str,
    label: str,
    previous: int,
    processed: int,
    total: int,
) -> None:
    if processed * 10 // total > previous * 10 // total:
        percent = processed * 100 // total
        events.put((stage, min(percent, 99), f"[{label}] {percent}%"))


def report_diarization_progress(
    events: Queue[ProgressEvent], processed: int, total: int
) -> int:
    if total > 1:
        report_progress(
            events,
            "Diarization",
            "Diarization embeddings",
            processed - 1,
            processed,
            total,
        )
    return 0


def recognize(
    audio: np.ndarray,
    server: WhisperServer,
    events: Queue[ProgressEvent],
) -> list[AsrSegment]:
    segments: list[AsrSegment] = []
    chunk_samples = ASR_CHUNK_SECONDS * SAMPLE_RATE
    total_samples = len(audio)
    for offset in range(0, total_samples, chunk_samples):
        end = min(offset + chunk_samples, total_samples)
        segments.extend(server.transcribe(audio[offset:end], SAMPLE_RATE, offset))
        report_progress(events, "ASR", "ASR audio", offset, end, total_samples)
    return segments


def transcribe_asr_text(
    audio_file: Path,
    converted_wav: Path,
    *,
    whisper_url: str = DEFAULT_WHISPER_URL,
    whisper_timeout: float = DEFAULT_WHISPER_TIMEOUT,
) -> str:
    server = WhisperServer(whisper_url, whisper_timeout)
    convert_with_ffmpeg(audio_file, converted_wav, SAMPLE_RATE)
    audio = read_pcm16_wav(converted_wav, SAMPLE_RATE)
    chunk_samples = ASR_CHUNK_SECONDS * SAMPLE_RATE
    texts: list[str] = []
    for offset in range(0, len(audio), chunk_samples):
        end = min(offset + chunk_samples, len(audio))
        payload = server._request(audio[offset:end], SAMPLE_RATE)
        text = payload.get("text")
        if isinstance(text, str) and text.strip():
            texts.append(text.strip())
            continue
        segments = payload.get("segments")
        if isinstance(segments, list):
            joined = "".join(
                seg.get("text", "").strip()
                for seg in segments
                if isinstance(seg, dict) and isinstance(seg.get("text"), str)
            ).strip()
            if joined:
                texts.append(joined)
    return " ".join(texts)


def measure[**P, T](
    events: Queue[ProgressEvent],
    stage: str,
    function: Callable[P, T],
    *args: P.args,
    **kwargs: P.kwargs,
) -> tuple[T, float]:
    events.put((stage, 0, f"[{stage}] Started"))
    start = time.perf_counter()
    result = function(*args, **kwargs)
    elapsed = time.perf_counter() - start
    events.put((stage, 100, f"[{stage}] Finished"))
    return result, elapsed


def format_time(seconds: float) -> str:
    whole_seconds, milliseconds = divmod(round(seconds * 1000), 1000)
    minutes, seconds = divmod(whole_seconds, 60)
    return f"{minutes:02d}:{seconds:02d}.{milliseconds:03d}"


def merge_transcript(
    asr_segments: list[AsrSegment],
    speaker_segments: list[SpeakerSegment],
) -> list[TranscriptEntry]:
    speaker_text: dict[SpeakerSegment, list[str]] = {}
    entries: list[tuple[float, TranscriptEntry]] = []

    for segment in asr_segments:
        speaker = None
        if segment.has_timestamps:
            midpoint = (segment.start + segment.end) / 2
            speaker = max(
                speaker_segments,
                key=lambda item: (
                    min(item.end, segment.end) - max(item.start, segment.start),
                    -max(item.start - midpoint, midpoint - item.end),
                ),
                default=None,
            )

        if speaker is None:
            entries.append(
                (
                    segment.start,
                    {
                        "speaker": None,
                        "start": format_time(segment.start),
                        "end": format_time(segment.end),
                        "asr": segment.content,
                    },
                )
            )
        else:
            speaker_text.setdefault(speaker, []).append(segment.content)

    for speaker, pieces in speaker_text.items():
        entries.append(
            (
                speaker.start,
                {
                    "speaker": speaker.speaker,
                    "start": format_time(speaker.start),
                    "end": format_time(speaker.end),
                    "asr": " ".join(pieces),
                },
            )
        )
    entries.sort(key=lambda item: item[0])
    return [{**entry, "index": index} for index, (_, entry) in enumerate(entries)]


def read_json_bytes(path: Path) -> bytes:
    with JSON_FILE_LOCK:
        return path.read_bytes()


@contextmanager
def guard_job_writes(progress_file: Path) -> Iterator[None]:
    """Prevent a worker from publishing after its API job has failed."""
    token = _JOB_PROGRESS_FILE.set(progress_file)
    try:
        yield
    finally:
        _JOB_PROGRESS_FILE.reset(token)


def _publish_output(temporary: Path, output: Path) -> None:
    with JSON_FILE_LOCK:
        if progress_file := _JOB_PROGRESS_FILE.get():
            progress = json.loads(progress_file.read_bytes())
            if progress["status"] == "failed":
                raise JobCancelled("The transcript job has already failed")
        temporary.replace(output)


def write_json(output: Path, result: TranscriptResult | ProgressResult) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.") as directory:
        temporary = Path(directory) / output.name
        temporary.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        _publish_output(temporary, output)


def now_iso8601() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def initial_progress_result(
    progress: int = 0, *, status: Literal["pending", "processing"] = "processing"
) -> ProgressResult:
    return {
        "msg": "",
        "progress": progress,
        "conversion_time": None,
        "status": status,
        "start_time": now_iso8601() if status == "processing" else None,
        "end_time": None,
    }


def read_progress(path: Path, *, locked: bool = True) -> ProgressResult:
    progress = json.loads(read_json_bytes(path) if locked else path.read_bytes())
    if (
        not isinstance(progress, dict)
        or progress.get("status") not in ("pending", "processing", "done", "failed")
        or not isinstance(progress.get("msg"), str)
    ):
        raise ValueError(f"Invalid progress file: {path}")
    return progress


def fail_job(progress_file: Path, error: Exception, *, force: bool = False) -> None:
    with JSON_FILE_LOCK:
        try:
            progress = read_progress(progress_file)
        except (FileNotFoundError, ValueError):
            progress = initial_progress_result()
        if force or progress["status"] != "failed":
            if progress["status"] != "failed":
                progress["end_time"] = now_iso8601()
            progress["status"] = "failed"
            progress["msg"] += f"[Upload] Error: {error}\n"
            write_json(progress_file, progress)


class ProgressLog:
    def __init__(
        self, output: Path, *, initial_progress: int = 0, resume: bool = False
    ) -> None:
        self.output = output
        self.result = initial_progress_result(initial_progress)
        if resume:
            try:
                existing = json.loads(read_json_bytes(output))
            except (FileNotFoundError, ValueError):
                existing = None
            if isinstance(existing, dict):
                if isinstance(existing.get("job_id"), str):
                    self.result["job_id"] = existing["job_id"]
                if existing.get("status") == "processing" and isinstance(
                    existing.get("start_time"), str
                ):
                    self.result["start_time"] = existing["start_time"]
                if isinstance(existing.get("msg"), str):
                    self.result["msg"] = existing["msg"]
                if type(existing.get("conversion_time")) in (int, float):
                    self.result["conversion_time"] = existing["conversion_time"]
                for field in (
                    "speakers",
                    "timeout_seconds",
                    "deadline",
                    "worker_pid",
                    "worker_created",
                ):
                    if field in existing:
                        self.result[field] = existing[field]
        write_json(output, self.result)

    def record_conversion(self, elapsed: float) -> None:
        self.result["conversion_time"] = round(elapsed, 3)
        self.append(f"Conversion time: {elapsed:.3f} sec", progress=0)

    def append(
        self, *lines: str, progress: int, status: ProgressStatus = "processing"
    ) -> None:
        print(*lines, sep="\n", flush=True)
        self.result["msg"] += "\n".join(lines) + "\n"
        self.result["progress"] = progress
        self.result["status"] = status
        self.result["end_time"] = (
            now_iso8601() if status in ("done", "failed") else None
        )
        write_json(self.output, self.result)

    @contextmanager
    def record_failure(self, stage: str) -> Iterator[None]:
        try:
            yield
        except JobCancelled:
            raise
        except (Exception, KeyboardInterrupt) as error:
            if isinstance(error, WhisperServerError):
                stage = "ASR"
            detail = str(error) or type(error).__name__
            self.append(
                f"[{stage}] Error: {detail}",
                progress=self.result["progress"],
                status="failed",
            )
            raise


def convert_audio(
    audio_file: str | Path,
    *,
    resume_progress: bool = False,
    progress_file: Path | None = None,
) -> Path:
    """Write a persistent 16 kHz mono PCM_16 WAV next to the original audio."""
    audio_file = Path(audio_file).absolute()
    if not audio_file.parent.is_dir():
        raise FileNotFoundError(audio_file)
    converted = audio_file.with_suffix(CONVERTED_SUFFIX)
    progress_log = ProgressLog(
        progress_file or audio_file.with_suffix(".progress.json"),
        resume=resume_progress,
    )
    report = partial(progress_log.append, progress=0)
    started = time.perf_counter()
    with progress_log.record_failure("Conversion"):
        if not audio_file.is_file():
            raise FileNotFoundError(audio_file)
        with TemporaryDirectory(
            dir=converted.parent, prefix=f".{converted.name}."
        ) as directory:
            temporary = Path(directory) / converted.name
            report(f"[Conversion] Decoding {audio_file.name} with FFmpeg")
            convert_with_ffmpeg(audio_file, temporary, SAMPLE_RATE)
            with wave.open(str(temporary), "rb") as wav:
                if wav.getnframes() == 0:
                    raise ValueError("Empty audio file")
            _publish_output(temporary, converted)
        report(f"[Conversion] 100% (finished): {converted}")
        progress_log.record_conversion(time.perf_counter() - started)
    return converted


def print_segment_embedding(
    audio_file: Path,
    start_time: float,
    end_time: float,
    *,
    threads: int,
    provider: str,
) -> None:
    report = partial(print, file=sys.stderr, flush=True)
    with prepare_audio(audio_file, SAMPLE_RATE, report) as (audio, conversion_time):
        report(f"Conversion time: {conversion_time:.3f} sec")
        duration = len(audio) / SAMPLE_RATE
        if end_time > max(duration, round(duration, 3)):
            raise ValueError(f"--end-time exceeds audio duration ({duration:.3f} sec)")

        start = round(start_time * SAMPLE_RATE)
        end = min(round(end_time * SAMPLE_RATE), len(audio))
        if start >= end:
            raise ValueError("The selected interval contains no audio samples")

        embedding = extract_speaker_embedding(
            audio[start:end],
            SAMPLE_RATE,
            models=ROOT / "models",
            threads=threads,
            provider=provider,
        )
        if embedding is None:
            raise ValueError(
                "Could not extract an embedding from the selected interval"
            )

    print(json.dumps(embedding))


def post_json(service, url, api_key, content_type, body):
    headers = {"Content-Type": content_type}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(url, data=body, headers=headers, method="POST")
    # Match curl -k for the internal HTTPS endpoints.
    try:
        with urlopen(
            request,
            context=ssl._create_unverified_context(),
            timeout=LLM_TIMEOUT,
        ) as response:
            payload = json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"{service} returned HTTP {error.code}") from error
    except (OSError, HTTPException) as error:
        detail = f"request failed: {error}"
        if isinstance(getattr(error, "reason", error), TimeoutError):
            detail = f"timed out after {LLM_TIMEOUT:g}s"
        raise RuntimeError(f"{service} {detail}") from error
    except json.JSONDecodeError as error:
        raise RuntimeError(
            f"{service} HTTP response is invalid JSON: {error}"
        ) from error
    except UnicodeDecodeError as error:
        raise RuntimeError(
            f"{service} HTTP response could not be decoded: {error}"
        ) from error

    if not isinstance(payload, dict):
        raise TypeError(f"{service} HTTP response must be a JSON object")
    if "error" in payload:
        details = payload["error"]
        description = f"{service} returned an API error"
        if isinstance(details, dict):
            code = details.get("code") or details.get("type")
            if isinstance(code, (str, int)):
                description += f" (code: {code})"
        raise RuntimeError(description)
    return payload


def asr_text(entry):
    return entry.get("asr", entry.get("content"))


def _normalize_for_alignment(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.casefold())


def _is_misaligned(index: int, output_text: str, originals: list[str]) -> bool:
    norm_orig = _normalize_for_alignment(originals[index])
    norm_out = _normalize_for_alignment(output_text)
    if not norm_orig or not norm_out:
        return False

    sim_self = SequenceMatcher(None, norm_orig, norm_out).ratio()
    if len(norm_orig) >= 8 and sim_self < 0.2:
        return True
    for offset in (-2, -1, 1, 2):
        neighbor_idx = index + offset
        if not (0 <= neighbor_idx < len(originals)):
            continue
        norm_neighbor = _normalize_for_alignment(originals[neighbor_idx])
        if len(norm_neighbor) < 3:
            continue
        if (
            abs(offset) == 1
            and len(norm_neighbor) >= 4
            and norm_neighbor not in norm_orig
            and len(norm_out) >= len(norm_orig) + len(norm_neighbor) * 0.5
        ):
            match = SequenceMatcher(None, norm_neighbor, norm_out).find_longest_match()
            if match.size >= max(4, len(norm_neighbor) * 0.75):
                return True
        if sim_self < 0.45:
            sim_neighbor = SequenceMatcher(None, norm_neighbor, norm_out).ratio()
            if sim_neighbor >= max(0.6, sim_self + 0.25):
                return True
    return False


def parse_proofreading(choice, originals, expected_indices=None):
    message = choice.get("message")
    if not isinstance(message, dict):
        raise TypeError("choices[0].message must be an object")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("choices[0].message.content must be a nonempty string")
    payload = json.loads(content)
    if not isinstance(payload, dict) or not isinstance(payload.get("transcript"), list):
        raise TypeError("LLM message must contain a transcript array")

    corrected = {}
    seen = set()
    empty = []
    expected = (
        set(range(len(originals)))
        if expected_indices is None
        else set(expected_indices)
    )
    for position, row in enumerate(payload["transcript"]):
        if not isinstance(row, dict):
            raise TypeError(f"Response transcript[{position}] must be an object")
        index = row.get("index")
        if type(index) is not int:
            raise TypeError(f"Response transcript[{position}].index must be an integer")
        if index not in expected:
            if 0 <= index < len(originals):
                continue
            raise ValueError(f"Response has unexpected index {index}")
        if index in seen:
            raise ValueError(f"Response repeats index {index}")
        seen.add(index)
        text = row.get("content")
        if text is not None and not isinstance(text, str):
            raise TypeError(f"Response index {index} content must be a string")
        if not originals[index].strip():
            corrected[index] = ""
        elif text and text.strip():
            corrected[index] = text.strip()
        else:
            empty.append(index)
    return corrected, sorted(expected - seen), sorted(empty)


def _request_proofreading(
    originals,
    *,
    target_indices=None,
    instructions: str | None = None,
):
    target_set = (
        list(range(len(originals))) if target_indices is None else list(target_indices)
    )
    target_originals = [originals[index] for index in target_set]
    max_tokens = max(2048, 2 * sum(len(text) + 32 for text in target_originals))
    request_context = (
        f"Full transcript ({len(originals)} entries, "
        f"requested={len(target_set)}, max_tokens={max_tokens})"
    )
    prompt = (
        '幫每個對話校稿, 並加上標點符號, 校稿結果存放在 "content"。'
        "務必使用正體中文，不可使用簡體中文。"
        "保留原意及用語，不要摘要或增添內容。只輸出 JSON 物件，"
        '格式為 {"transcript":[{"index":<target_index>,"content":"校稿結果"}]}。'
        "嚴格一對一校稿：每筆 index 的 content 只能對應同一筆 index 的 asr，"
        "絕對不可將相鄰兩筆合併到同一筆，也不可將句子移動到其他 index。"
        "各筆以 asr 為原文校稿。"
        "原文若無需修改，請原樣填入 content。若原文為空白，content 請填空字串。"
        "請參考完整 transcript 的前後文，只針對下一則訊息 target_indices 中列出的 index 進行校稿並回傳，"
        "不要輸出 target_indices 以外的 index，每個列出的 index 請原樣回傳一次，不可遺漏。"
    )
    if instructions and instructions.strip():
        prompt += f"額外校稿指示：{instructions.strip()}"
    transcript_payload = {
        "transcript": [
            {"index": index, "asr": text} for index, text in enumerate(originals)
        ]
    }
    target_payload = {"target_indices": target_set}
    request = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": json.dumps(transcript_payload, ensure_ascii=False),
            },
            {
                "role": "user",
                "content": json.dumps(target_payload, ensure_ascii=False),
            },
        ],
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "think": False,
        "reasoning_effort": "none",
    }
    try:
        response = post_json(
            "LLM",
            LLM_URL,
            LLM_API_KEY,
            "application/json",
            json.dumps(request, ensure_ascii=False).encode("utf-8"),
        )
    except (RuntimeError, TypeError) as error:
        raise RuntimeError(f"{request_context}: {error}") from error

    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError(
            f"{request_context}: LLM response must contain a choice object"
        )
    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    if finish_reason == "length":
        raise RuntimeError(
            f"{request_context}: LLM output exceeded the token limit (finish_reason='length')"
        )

    try:
        corrected, missing, empty = parse_proofreading(
            choice, originals, expected_indices=target_set
        )
    except json.JSONDecodeError as error:
        raise RuntimeError(
            f"{request_context}: LLM message is invalid JSON: {error} (finish_reason={finish_reason!r})"
        ) from error
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            f"{request_context}: {error} (finish_reason={finish_reason!r})"
        ) from error

    misaligned = sorted(
        index
        for index, text in corrected.items()
        if _is_misaligned(index, text, originals)
    )
    for index in misaligned:
        corrected.pop(index, None)

    return corrected, missing, empty, misaligned, request_context, finish_reason


def _collect_proofreading(
    originals: list[str],
    *,
    instructions: str | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[int, str]:
    if not originals:
        return {}
    corrected: dict[int, str] = {}
    pending_indices: list[int] = []
    for index, text in enumerate(originals):
        if not text.strip():
            corrected[index] = ""
        else:
            pending_indices.append(index)

    total = len(originals)
    if progress_callback is not None and corrected and not pending_indices:
        progress_callback(len(corrected), total)

    for start in range(0, len(pending_indices), PROOFREAD_BATCH_SIZE):
        target_indices = pending_indices[start : start + PROOFREAD_BATCH_SIZE]
        for attempt in range(LLM_MAX_RETRIES + 1):
            try:
                (
                    batch_corrected,
                    missing,
                    empty,
                    misaligned,
                    request_context,
                    finish_reason,
                ) = _request_proofreading(
                    originals,
                    target_indices=target_indices,
                    instructions=instructions,
                )
            except RuntimeError as error:
                if attempt == LLM_MAX_RETRIES:
                    raise
                print(
                    f"[Proofreading] {error}. Retrying ({attempt + 1}/{LLM_MAX_RETRIES})...",
                    flush=True,
                )
                continue
            corrected.update(batch_corrected)
            remaining = sorted(set(missing) | set(empty) | set(misaligned))
            if not remaining:
                break
            if attempt == LLM_MAX_RETRIES:
                problems = []
                if missing:
                    problems.append(f"missing response indices {missing}")
                if empty:
                    problems.append(f"missing or empty content for indices {empty}")
                if misaligned:
                    problems.append(f"misaligned response indices {misaligned}")
                reason = ", ".join(problems)
                raise RuntimeError(
                    f"{request_context}: {reason} (finish_reason={finish_reason!r})"
                )
            print(
                f"[Proofreading] Incomplete or misaligned indices {remaining}. "
                f"Retrying ({attempt + 1}/{LLM_MAX_RETRIES})...",
                flush=True,
            )
            target_indices = remaining
        if progress_callback is not None:
            progress_callback(len(corrected), total)
    return corrected


def proofread(
    result,
    *,
    progress_callback: Callable[[int, int], None] | None = None,
):
    entries = result["transcript"]
    originals = [asr_text(entry) for entry in entries]
    corrected = _collect_proofreading(originals, progress_callback=progress_callback)

    for index, entry in enumerate(entries):
        entry["asr"] = originals[index]
        entry["content"] = corrected[index]
        entry.pop("proofreading", None)
        entry.pop("proofreding", None)


def validate_proofread_source(source: dict) -> list[str]:
    if not isinstance(source, dict) or not isinstance(source.get("transcript"), list):
        raise TypeError("transcript must be a JSON object with a transcript array")
    originals: list[str] = []
    for index, entry in enumerate(source["transcript"]):
        if not isinstance(entry, dict):
            raise TypeError(f"transcript.transcript[{index}] must be an object")
        text = entry.get("content")
        if not isinstance(text, str):
            text = entry.get("asr")
        if not isinstance(text, str):
            raise TypeError(
                f"transcript.transcript[{index}] must have a string content or asr field"
            )
        originals.append(text)
    return originals


def proofread_source(
    source: dict,
    instructions: str,
    *,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict:
    originals = validate_proofread_source(source)
    result = copy.deepcopy(source)
    entries = result["transcript"]

    corrected = _collect_proofreading(
        originals, instructions=instructions, progress_callback=progress_callback
    )
    for index, entry in enumerate(entries):
        entry["content"] = corrected[index]
    return result


def proofread_source_file(
    source_file: str | Path,
    *,
    transcript_file: Path,
    progress_file: Path,
) -> Path:
    output = Path(transcript_file).resolve()
    progress_log = ProgressLog(
        progress_file,
        initial_progress=0,
        resume=True,
    )
    try:
        with progress_log.record_failure("Proofreading"):
            payload = json.loads(read_json_bytes(Path(source_file)))
            if not isinstance(payload, dict):
                raise TypeError("Proofreading job payload must be a JSON object")
            source = payload.get("transcript")
            instructions = payload.get("instructions", "")
            if not isinstance(instructions, str):
                raise TypeError("instructions must be a string")
            originals = validate_proofread_source(source)
            progress_log.append(
                f"[Proofreading] {len(originals)} transcript entries",
                progress=0,
            )

            def report_batch_progress(completed: int, total: int) -> None:
                percent = min(99, (completed * 100) // total) if total else 99
                progress_log.append(
                    f"[Proofreading] {completed}/{total} entries",
                    progress=percent,
                )

            updated = proofread_source(
                source, instructions, progress_callback=report_batch_progress
            )
            write_json(output, updated)
            progress_log.append(
                f"[Proofreading] Saved proofread transcript to {output}",
                progress=100,
                status="done",
            )
    except (OSError, TypeError, ValueError) as error:
        raise ProofreadingError(str(error)) from error
    return output


def transcribe_audio(
    wav_file: str | Path,
    *,
    whisper_url: str = DEFAULT_WHISPER_URL,
    whisper_timeout: float = DEFAULT_WHISPER_TIMEOUT,
    speakers: int = -1,
    threads: int = 4,
    diarization_provider: str = "cuda",
    transcript_file: Path | None = None,
    progress_file: Path | None = None,
) -> Path:
    """Transcribe a converted WAV and write its transcript and progress JSON files."""
    wav_file = Path(wav_file).absolute()
    marker = CONVERTED_SUFFIX
    if not wav_file.name.lower().endswith(marker) or len(wav_file.name) == len(marker):
        raise ValueError("Expected a filename.converted.wav file from convert_audio")
    output = transcript_file or wav_file.with_name(
        f"{wav_file.name[: -len(marker)]}.json"
    )
    progress_log = ProgressLog(
        progress_file or output.with_suffix(".progress.json"), resume=True
    )
    with progress_log.record_failure("Transcription"):
        if threads < 1:
            raise ValueError("threads must be positive")
        if speakers != -1 and speakers < 1:
            raise ValueError("speakers must be -1 (automatic) or a positive integer")
        if diarization_provider not in ("cpu", "cuda"):
            raise ValueError("diarization_provider must be cpu or cuda")

        server = WhisperServer(whisper_url, whisper_timeout)
        audio = read_pcm16_wav(wav_file, SAMPLE_RATE)
        duration = len(audio) / SAMPLE_RATE

        stage_progress = dict.fromkeys(PROGRESS_WEIGHTS, 0)
        context = get_context("spawn")
        with context.Manager() as manager:
            events = manager.Queue()
            start = time.perf_counter()
            executor = ProcessPoolExecutor(max_workers=2, mp_context=context)
            completed = False
            try:
                asr_task = executor.submit(
                    measure,
                    events,
                    "ASR",
                    recognize,
                    audio,
                    server,
                    events,
                )
                diarization_task = executor.submit(
                    measure,
                    events,
                    "Diarization",
                    diarize,
                    audio,
                    SAMPLE_RATE,
                    models=ROOT / "models",
                    speakers=speakers,
                    threads=threads,
                    provider=diarization_provider,
                    progress_callback=partial(report_diarization_progress, events),
                )
                while True:
                    if asr_task.done() and (error := asr_task.exception()) is not None:
                        raise error
                    if (
                        diarization_task.done()
                        and (error := diarization_task.exception()) is not None
                    ):
                        raise error
                    finished = asr_task.done() and diarization_task.done()
                    try:
                        stage, percent, message = events.get(
                            timeout=0 if finished else 0.1
                        )
                    except Empty:
                        if finished:
                            break
                    else:
                        stage_progress[stage] = percent
                        weighted_progress = (
                            sum(
                                percent_complete * PROGRESS_WEIGHTS[stage_name]
                                for stage_name, percent_complete in stage_progress.items()
                            )
                            // 100
                        )
                        progress_log.append(message, progress=weighted_progress)
                asr_segments, asr_elapsed = asr_task.result()
                segments, diarization_elapsed = diarization_task.result()
                completed = True
            finally:
                if not completed:
                    for process in list(getattr(executor, "_processes", {}).values()):
                        with suppress(OSError, ProcessLookupError):
                            process.kill()
                executor.shutdown(wait=completed, cancel_futures=not completed)
            elapsed = time.perf_counter() - start

        result: TranscriptResult = {
            "speakers": len({segment.speaker for segment in segments}),
            "audio_duration": round(duration * 1000) / 1000,
            "asr_time": round(asr_elapsed, 3),
            "diarization_time": round(diarization_elapsed, 3),
            "transcript": merge_transcript(asr_segments, segments),
        }
        write_json(output, result)
        progress_log.append(
            f"Audio duration: {duration:.3f} sec",
            f"ASR time (whisper-server): {asr_elapsed:.3f} sec",
            f"Diarization time (requested {diarization_provider}): "
            f"{diarization_elapsed:.3f} sec",
            f"Inference time: {elapsed:.3f} sec",
            f"RTF: {elapsed / duration:.4f}",
            f"Output: {output}",
            progress=TRANSCRIPTION_PROGRESS,
        )
    return output


def proofread_transcript(
    transcript_file: str | Path,
    *,
    progress_file: Path | None = None,
) -> Path:
    """Proofread the complete transcript in one LLM request and update it in place."""
    output = Path(transcript_file).resolve()
    if not output.parent.is_dir():
        raise FileNotFoundError(output)
    progress_log = ProgressLog(
        progress_file or output.with_suffix(".progress.json"),
        initial_progress=TRANSCRIPTION_PROGRESS,
        resume=True,
    )
    try:
        with progress_log.record_failure("Proofreading"):
            result = json.loads(read_json_bytes(output))
            if not isinstance(result, dict) or not isinstance(
                result.get("transcript"), list
            ):
                raise TypeError("Expected a JSON object with a transcript array")
            for index, entry in enumerate(result["transcript"]):
                if not isinstance(entry, dict) or not isinstance(asr_text(entry), str):
                    raise TypeError(
                        f"Transcript entry {index} must have a string asr field "
                        "(or content in the legacy format)"
                    )
                entry["index"] = index

            progress_log.append(
                f"[Proofreading] {len(result['transcript'])} transcript entries",
                progress=TRANSCRIPTION_PROGRESS,
            )

            def report_batch_progress(completed: int, total: int) -> None:
                percent = (
                    TRANSCRIPTION_PROGRESS
                    + (completed * PROGRESS_WEIGHTS["Proofreading"]) // total
                    if total
                    else 99
                )
                progress_log.append(
                    f"[Proofreading] {completed}/{total} entries",
                    progress=min(99, percent),
                )

            started = time.perf_counter()
            try:
                proofread(result, progress_callback=report_batch_progress)
            except RuntimeError as error:
                raise ProofreadingError(
                    f"{error}. Transcript kept at {output}"
                ) from error
            result.pop("inference_time", None)
            result["proofreading_time"] = round(time.perf_counter() - started, 3)
            result["proofreading_model"] = LLM_MODEL
            write_json(output, result)
            progress_log.append(
                f"[Proofreading] Saved proofread transcript to {output}",
                progress=100,
                status="done",
            )
    except (OSError, TypeError, ValueError) as error:
        raise ProofreadingError(str(error)) from error
    return output


def cleanup_files(audio_file: str | Path) -> None:
    """Delete the original audio and all three output files if present."""
    audio_file = Path(audio_file).absolute()
    for path in (
        audio_file.with_suffix(CONVERTED_SUFFIX),
        audio_file.with_suffix(".json"),
        audio_file.with_suffix(".progress.json"),
        audio_file,
    ):
        path.unlink(missing_ok=True)
