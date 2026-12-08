import argparse
import json
import math
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from multiprocessing import Manager
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory
from typing import TypedDict

import numpy as np
import sherpa_onnx

from medical_voice_ai.audio import prepare_audio
from medical_voice_ai.diarization import (
    SpeakerSegment,
    diarize,
    extract_speaker_embedding,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/asr/breeze-asr-25"
BREEZE_ENCODER = MODEL / "breeze-asr-25-half-encoder.int8.onnx"
BREEZE_DECODER = MODEL / "breeze-asr-25-half-decoder.int8.onnx"
BREEZE_TOKENS = MODEL / "breeze-asr-25-half-tokens.txt"
SAMPLE_RATE = 16000
ASR_CHUNK_SECONDS = 25


class TranscriptEntry(TypedDict):
    speaker: int | None
    start: str
    end: str
    content: str


class TranscriptResult(TypedDict):
    speakers: int
    audio_duration: float
    asr_time: float
    diarization_time: float
    inference_time: float
    transcript: list[TranscriptEntry]


class ProgressResult(TypedDict):
    msg: str
    progress: int
    conversion_time: float | None


type ProgressEvent = tuple[str, int, str]


@dataclass(frozen=True)
class AsrSegment:
    start: float
    end: float
    content: str
    has_timestamps: bool = True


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
    audio: np.ndarray, threads: int, provider: str, events: Queue[ProgressEvent]
) -> list[AsrSegment]:
    recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=str(BREEZE_ENCODER),
        decoder=str(BREEZE_DECODER),
        tokens=str(BREEZE_TOKENS),
        language="",
        num_threads=threads,
        provider=provider,
        enable_segment_timestamps=True,
    )

    segments: list[AsrSegment] = []
    chunk_samples = ASR_CHUNK_SECONDS * SAMPLE_RATE
    total_samples = len(audio)
    for offset in range(0, total_samples, chunk_samples):
        end = min(offset + chunk_samples, total_samples)
        stream = recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, audio[offset:end])
        recognizer.decode_stream(stream)
        result = stream.result

        chunk_start = offset / SAMPLE_RATE
        chunk_end = end / SAMPLE_RATE
        timed_segments = []
        for start, duration, text in zip(
            result.segment_timestamps,
            result.segment_durations,
            result.segment_texts,
            strict=True,
        ):
            content = text.strip()
            start_time = min(chunk_start + max(start, 0.0), chunk_end)
            end_time = min(chunk_start + start + duration, chunk_end)
            if not content:
                continue
            if start_time < end_time:
                timed_segments.append(AsrSegment(start_time, end_time, content))
            else:
                timed_segments.append(
                    AsrSegment(chunk_start, chunk_end, content, has_timestamps=False)
                )

        text = result.text.strip()
        segment_text = "".join(part.content for part in timed_segments)
        if text and "".join(segment_text.split()) != "".join(text.split()):
            segments.append(
                AsrSegment(chunk_start, chunk_end, text, has_timestamps=False)
            )
        else:
            segments.extend(timed_segments)
        report_progress(events, "ASR", "ASR audio", offset, end, total_samples)

    return segments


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


def parse_time(value: str) -> float:
    minutes, separator, seconds = value.strip().partition(":")
    try:
        if separator:
            second_value = float(seconds)
            if not minutes.isdecimal() or not 0 <= second_value < 60:
                raise ValueError
            elapsed = int(minutes) * 60 + second_value
        else:
            elapsed = float(minutes)
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError
    except (ValueError, OverflowError):
        raise argparse.ArgumentTypeError(
            "Expected a non-negative time in seconds or MM:SS.mmm format"
        ) from None
    return elapsed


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
                        "content": segment.content,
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
                    "content": " ".join(pieces),
                },
            )
        )
    entries.sort(key=lambda item: item[0])
    return [entry for _, entry in entries]


def write_json(output: Path, result: TranscriptResult | ProgressResult) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory) / output.name
        temporary.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(output)


class ProgressLog:
    def __init__(self, output: Path) -> None:
        self.output = output
        self.result: ProgressResult = {
            "msg": "",
            "progress": 0,
            "conversion_time": None,
        }
        write_json(output, self.result)

    def record_conversion(self, elapsed: float) -> None:
        self.result["conversion_time"] = round(elapsed, 3)
        self.append(f"Conversion time: {elapsed:.3f} sec", progress=0)

    def append(self, *lines: str, progress: int) -> None:
        print(*lines, sep="\n", flush=True)
        self.result["msg"] += "\n".join(lines) + "\n"
        self.result["progress"] = progress
        write_json(self.output, self.result)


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio_file", type=Path)
    parser.add_argument(
        "--start-time",
        "--start_time",
        type=parse_time,
        help="Start of the embedding interval in seconds or MM:SS.mmm",
    )
    parser.add_argument(
        "--end-time",
        "--end_time",
        type=parse_time,
        help="End of the embedding interval in seconds or MM:SS.mmm",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--speakers", type=int, default=-1)
    parser.add_argument(
        "--asr-provider",
        choices=("cpu", "cuda"),
        default="cpu",
        help="ASR execution provider (default: cpu)",
    )
    parser.add_argument(
        "--diarization-provider",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Diarization model execution provider (default: cuda)",
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.speakers != -1 and args.speakers < 1:
        parser.error("--speakers must be -1 (automatic) or a positive integer")

    if (args.start_time is None) != (args.end_time is None):
        parser.error("--start-time and --end-time must be specified together")
    if args.start_time is not None and args.end_time is not None:
        if args.start_time >= args.end_time:
            parser.error("--start-time must be less than --end-time")
        try:
            print_segment_embedding(
                args.audio_file,
                args.start_time,
                args.end_time,
                threads=args.threads,
                provider=args.diarization_provider,
            )
        except ValueError as error:
            parser.error(str(error))
        return

    output = ROOT / "storage/output/asr" / f"{args.audio_file.stem}.json"
    progress_log = ProgressLog(output.with_suffix(".progress.json"))
    for path in (BREEZE_ENCODER, BREEZE_DECODER, BREEZE_TOKENS):
        if not path.is_file():
            message = (
                f"Breeze-ASR-25 model file not found: {path}. See README.md for setup."
            )
            progress_log.append(message, progress=0)
            parser.exit(1)

    with prepare_audio(
        args.audio_file, SAMPLE_RATE, partial(progress_log.append, progress=0)
    ) as (audio, conversion_time):
        progress_log.record_conversion(conversion_time)
        if len(audio) == 0:
            raise ValueError("Empty audio file")
        duration = len(audio) / SAMPLE_RATE

        stage_progress = {"ASR": 0, "Diarization": 0}
        with Manager() as manager:
            events = manager.Queue()
            start = time.perf_counter()
            with ProcessPoolExecutor(max_workers=2) as executor:
                asr_task = executor.submit(
                    measure,
                    events,
                    "ASR",
                    recognize,
                    audio,
                    args.threads,
                    args.asr_provider,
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
                    speakers=args.speakers,
                    threads=args.threads,
                    provider=args.diarization_provider,
                    progress_callback=partial(report_diarization_progress, events),
                )
                while True:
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
                            stage_progress["ASR"] * 26
                            + stage_progress["Diarization"] * 74
                        ) // 100
                        progress_log.append(
                            message, progress=min(weighted_progress, 99)
                        )
                asr_segments, asr_elapsed = asr_task.result()
                segments, diarization_elapsed = diarization_task.result()
            elapsed = time.perf_counter() - start

        result: TranscriptResult = {
            "speakers": len({segment.speaker for segment in segments}),
            "audio_duration": round(duration * 1000) / 1000,
            "asr_time": round(asr_elapsed, 3),
            "diarization_time": round(diarization_elapsed, 3),
            "inference_time": round(elapsed, 3),
            "transcript": merge_transcript(asr_segments, segments),
        }
        write_json(output, result)
    progress_log.append(
        f"Audio duration: {duration:.3f} sec",
        f"ASR time (requested {args.asr_provider}): {asr_elapsed:.3f} sec",
        f"Diarization time (requested {args.diarization_provider}): "
        f"{diarization_elapsed:.3f} sec",
        f"Inference time: {elapsed:.3f} sec",
        f"RTF: {elapsed / duration:.4f}",
        f"Output: {output}",
        progress=100,
    )


if __name__ == "__main__":
    main()
