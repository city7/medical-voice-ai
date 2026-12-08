import argparse
import math
import sys
from pathlib import Path

from medical_voice_ai.tools import (
    DEFAULT_WHISPER_TIMEOUT,
    DEFAULT_WHISPER_URL,
    ProofreadingError,
    WhisperServerError,
    convert_audio,
    print_segment_embedding,
    proofread_transcript,
    transcribe_audio,
)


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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Transcribe and proofread audio, or proofread an existing transcript JSON."
    )
    parser.add_argument(
        "audio_file",
        metavar="input_file",
        type=Path,
        help="Audio file or transcript JSON",
    )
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
        "--whisper-url",
        default=DEFAULT_WHISPER_URL,
        help=f"Full whisper-server inference URL (default: {DEFAULT_WHISPER_URL})",
    )
    parser.add_argument(
        "--whisper-timeout",
        type=float,
        default=DEFAULT_WHISPER_TIMEOUT,
        help="HTTP timeout in seconds per audio chunk (default: 120)",
    )
    parser.add_argument(
        "--diarization-provider",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Diarization model execution provider (default: cuda)",
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.audio_file.suffix.lower() == ".json":
        if args.start_time is not None or args.end_time is not None:
            parser.error("--start-time and --end-time require an audio file")
        try:
            proofread_transcript(args.audio_file)
        except ProofreadingError:
            return 1
        except (OSError, TypeError, ValueError) as error:
            print(f"[Proofreading] Error: {error}", flush=True)
            return 1
        return 0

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
        return 0

    try:
        wav_file = convert_audio(args.audio_file)
        transcript_file = transcribe_audio(
            wav_file,
            whisper_url=args.whisper_url,
            whisper_timeout=args.whisper_timeout,
            speakers=args.speakers,
            threads=args.threads,
            diarization_provider=args.diarization_provider,
        )
        proofread_transcript(transcript_file)
    except (WhisperServerError, ProofreadingError):
        return 1
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
