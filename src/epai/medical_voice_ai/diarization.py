import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import sherpa_onnx


@dataclass(frozen=True)
class SpeakerSegment:
    start: float
    end: float
    speaker: int
    embedding: list[float] | None = field(default=None, compare=False)


def _speaker_embedding_config(
    models: Path, threads: int, provider: str
) -> sherpa_onnx.SpeakerEmbeddingExtractorConfig:
    model = (
        models / "speaker/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
    )
    return sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(model), num_threads=threads, provider=provider
    )


def _compute_speaker_embedding(
    extractor: sherpa_onnx.SpeakerEmbeddingExtractor,
    audio: np.ndarray,
    sample_rate: int,
) -> list[float] | None:
    if audio.size == 0:
        return None

    stream = extractor.create_stream()
    stream.accept_waveform(sample_rate, audio)
    stream.input_finished()
    if not extractor.is_ready(stream):
        return None

    embedding = [float(value) for value in extractor.compute(stream)]
    if len(embedding) != extractor.dim or not all(map(math.isfinite, embedding)):
        return None
    return embedding


def extract_speaker_embedding(
    audio: np.ndarray,
    sample_rate: int,
    *,
    models: Path,
    threads: int,
    provider: str,
) -> list[float] | None:
    config = _speaker_embedding_config(models, threads, provider)
    if not config.validate():
        raise ValueError(f"Invalid speaker embedding model: {config.model}")
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
    return _compute_speaker_embedding(extractor, audio, sample_rate)


def diarize(
    audio: np.ndarray,
    sample_rate: int,
    *,
    models: Path,
    speakers: int = -1,
    threshold: float = 0.5,
    threads: int = 4,
    provider: str = "cpu",
    include_embeddings: bool = False,
    progress_callback: Callable[[int, int], int] | None = None,
) -> list[SpeakerSegment]:
    segmentation = (
        models / "diarization/sherpa-onnx-pyannote-segmentation-3-0/model.onnx"
    )
    embedding_config = _speaker_embedding_config(models, threads, provider)
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(segmentation),
            ),
            num_threads=threads,
            provider=provider,
        ),
        embedding=embedding_config,
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=speakers,
            threshold=threshold,
        ),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise ValueError("Invalid speaker diarization configuration")

    diarization = sherpa_onnx.OfflineSpeakerDiarization(config)
    if sample_rate != diarization.sample_rate:
        raise ValueError(f"Expected sample rate: {diarization.sample_rate}")

    result = diarization.process(audio, callback=progress_callback)
    segments = [
        SpeakerSegment(segment.start, segment.end, segment.speaker)
        for segment in result.sort_by_start_time()
    ]
    if not include_embeddings or not segments:
        return segments

    del diarization
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(embedding_config)
    for index, segment in enumerate(segments):
        start = max(0, round(segment.start * sample_rate))
        end = max(0, round(segment.end * sample_rate))
        embedding = _compute_speaker_embedding(extractor, audio[start:end], sample_rate)
        if embedding is not None:
            segments[index] = replace(segment, embedding=embedding)
    return segments
