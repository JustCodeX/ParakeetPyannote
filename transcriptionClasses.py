from typing import TypedDict


class Segment(TypedDict, total=False):
    id: int
    start: float
    end: float
    text: str
    speaker: str


class TranscriptionResult(TypedDict, total=False):
    task: str
    language: str
    duration: float
    model: str
    text: str
    segments: list[Segment]
    words: list[dict]
    audio_duration: float
    preprocessing_time: float
    model_load_time: float
    chunk_extraction_time: float
    transcription_time: float
    diarization_time: float
    handoff_time: float
    total_time: float
    transcription_rtf: float
    diarization_rtf: float
    total_rtf: float
    runtime: float
    audio_file: str
    ground_truth: str
    wer: float
    cer: float
    der: float
    wder: float
