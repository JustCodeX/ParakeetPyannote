import gc
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict, cast

import torch
from huggingface_hub import get_token
from pyannote.audio import Pipeline

from transcriptionClasses import Segment, TranscriptionResult

DEFAULT_MODEL = "grikdotnet/parakeet-tdt-0.6b-fp16"
DEFAULT_LANGUAGE = "de"
DEFAULT_NUM_SPEAKERS = None
# 300 Sekunden (5 Min) ist ein guter Kompromiss zwischen RAM-Schonung und Diarization-Konstanz
CHUNK_DURATION_S = 300 

MODEL_CONFIGS = {
    "parakeet-tdt-0.6b-v3": {
        "hf_id": "nemo-parakeet-tdt-0.6b-v3",
        "quantization": "int8",
        "description": "INT8 (fastest)",
    },
    "istupakov/parakeet-tdt-0.6b-v3-onnx": {
        "hf_id": "istupakov/parakeet-tdt-0.6b-v3-onnx",
        "quantization": None,
        "description": "FP32",
    },
    "grikdotnet/parakeet-tdt-0.6b-fp16": {
        "hf_id": "grikdotnet/parakeet-tdt-0.6b-fp16",
        "quantization": "fp16",
        "description": "FP16",
    },
}


_MODEL_CACHE: Dict[str, Any] = {}
_DIARIZATION_PIPELINE_CACHE: Dict[str, Any] = {}
_GLOBAL_TORCH_THREADS_CONFIGURED = False


class GroundTruthTurn(TypedDict):
    start: float
    end: float
    speaker: str
    text: str


def _compute_thread_count() -> int:
    cpu_count = os.cpu_count() or 1
    return max(1, cpu_count // 2)


def _configure_global_torch_threads() -> None:
    global _GLOBAL_TORCH_THREADS_CONFIGURED
    if _GLOBAL_TORCH_THREADS_CONFIGURED:
        return

    thread_count = _compute_thread_count()
    torch.set_num_threads(thread_count)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    _GLOBAL_TORCH_THREADS_CONFIGURED = True


def _configure_hf_cache() -> None:
    project_root = Path(__file__).resolve().parent
    api_dir = project_root / "parakeet-tdt-0.6b-v3-fastapi-openai"
    model_cache_dir = api_dir / "models"
    os.environ.setdefault("HF_HOME", model_cache_dir.as_posix())
    os.environ.setdefault("HF_HUB_CACHE", model_cache_dir.as_posix())
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "true")


def _get_providers() -> List[str]:
    import onnxruntime as ort

    available = ort.get_available_providers()
    providers: List[str] = []
    if "TensorrtExecutionProvider" in available:
        providers.append("TensorrtExecutionProvider")
    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def _build_session_options() -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = _compute_thread_count()
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return options


_configure_global_torch_threads()


def get_model(model_name: str = DEFAULT_MODEL) -> Any:
    _configure_hf_cache()
    if model_name not in MODEL_CONFIGS:
        model_name = DEFAULT_MODEL
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    import onnx_asr

    cfg = MODEL_CONFIGS[model_name]
    print(f"Loading ASR-Model {model_name} on cpu...")
    model = onnx_asr.load_model(
        cfg["hf_id"],
        quantization=cfg["quantization"],
        providers=_get_providers(),
        sess_options=_build_session_options(),
    ).with_timestamps()
    _MODEL_CACHE[model_name] = model
    return model


def _get_cached_model(model_name: str = DEFAULT_MODEL) -> Any:
    if model_name not in MODEL_CONFIGS:
        model_name = DEFAULT_MODEL
    model = _MODEL_CACHE.get(model_name)
    if model is None:
        raise RuntimeError(
            f"Model '{model_name}' is not preloaded. Call preload_models() once at app startup before transcribe_audio()."
        )
    return model

def _extract_audio_chunk(source_path: str, target_path: str, start_s: float, duration_s: float) -> None:
    """Extrahiert einen Teil des Audios via FFmpeg (RAM-schonend)"""
    cmd = [
        "ffmpeg", "-nostdin", "-y",
        "-ss", str(start_s),
        "-t", str(duration_s),
        "-i", source_path,
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        target_path
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)


def _release_diarization_pipeline(pipeline: Any | None) -> None:
    for cache_key, cached_pipeline in list(_DIARIZATION_PIPELINE_CACHE.items()):
        if cached_pipeline is pipeline:
            del _DIARIZATION_PIPELINE_CACHE[cache_key]

    del pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def _run_ffmpeg_convert_to_wav(source_path: str, target_path: str) -> None:
    print("Converting audio to 16kHz mono WAV...")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-threads",
        "0",
        "-i",
        source_path,
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        target_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg conversion failed: {result.stderr}")


def _get_audio_duration(file_path: str) -> float:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", file_path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(result.stdout.strip())
    except Exception:
        return 0.0


def _safe_rtf(step_time: float, audio_duration: float) -> float:
    if audio_duration <= 0.0:
        return 0.0
    return step_time / audio_duration


def _clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\u2581", " ").strip()
    text = re.sub(r"\s+([,.!?])", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _build_text_from_words(words: List[Dict[str, Any]]) -> str:
    token_stream = "".join(str(word.get("raw_token", word.get("word", ""))) for word in words)
    return _clean_text(token_stream)


def _format_speaker_label(raw_label: str) -> str:
    m = re.search(r"(\d+)$", str(raw_label))
    return f"SPEAKER_{int(m.group(1)):02d}" if m else str(raw_label)


def _get_hf_token() -> Optional[str]:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    if not token:
        token = get_token()
    return token


def _get_diarization_pipeline(device: Optional[str] = None) -> Any:
    cache_key = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if cache_key in _DIARIZATION_PIPELINE_CACHE:
        return _DIARIZATION_PIPELINE_CACHE[cache_key]

    hf_token = _get_hf_token()
    load_error: Optional[Exception] = None
    target_device = torch.device(cache_key)
    for model_id in ["pyannote/speaker-diarization-3.0", "pyannote/speaker-diarization-3.1"]:
        try:
            print(f"Loading diarization model: {model_id}...")
            pipeline = Pipeline.from_pretrained(model_id, use_auth_token=hf_token)
            pipeline.to(target_device)
            _DIARIZATION_PIPELINE_CACHE[cache_key] = pipeline
            if pipeline:
                break
        except Exception as exc:
            print(f"Model {model_id} failed to load: {exc}")
            load_error = exc

    if cache_key not in _DIARIZATION_PIPELINE_CACHE:
        raise RuntimeError(
            "Could not load a pyannote diarization model. Set HF_TOKEN/HUGGINGFACE_TOKEN and accept model terms if required."
        ) from load_error

    return _DIARIZATION_PIPELINE_CACHE[cache_key]


def _get_cached_diarization_pipeline(device: Optional[str] = None) -> Any:
    cache_key = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pipeline = _DIARIZATION_PIPELINE_CACHE.get(cache_key)
    if pipeline is None:
        raise RuntimeError(
            "Diarization pipeline is not preloaded. Call preload_models(use_diarization=True) once at app startup before transcribe_audio()."
        )
    return pipeline


def preload_models(model_name: str = DEFAULT_MODEL, use_diarization: bool = True, device: Optional[str] = None) -> None:
    """Load and cache the ASR model and optionally the diarization pipeline at application startup."""
    get_model(model_name)
    if use_diarization:
        _get_diarization_pipeline(device)


def assign_speaker_to_words(words: List[Dict[str, Any]], diarization: Any) -> List[Dict[str, Any]]:
    turns: List[Dict[str, Any]] = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        turns.append({"start": float(turn.start), "end": float(turn.end), "speaker": _format_speaker_label(speaker)})

    if not turns:
        for word in words:
            word["speaker"] = "SPEAKER_00"
        return words

    for word in words:
        word_start = float(word["start"])
        word_end = float(word["end"])
        overlaps: List[tuple[float, str]] = []

        for turn in turns:
            overlap_start = max(word_start, turn["start"])
            overlap_end = min(word_end, turn["end"])
            overlap_time = max(0.0, overlap_end - overlap_start)
            if overlap_time > 0.0:
                overlaps.append((overlap_time, str(turn["speaker"])))

        if overlaps:
            word["speaker"] = max(overlaps, key=lambda item: item[0])[1]
        else:
            midpoint = (word_start + word_end) / 2.0
            closest = min(turns, key=lambda turn: min(abs(midpoint - turn["start"]), abs(midpoint - turn["end"])))
            word["speaker"] = str(closest["speaker"])

    for i in range(1, len(words)):
        if words[i]["raw_token"] in [".", ",", "!", "?", " .", " ,"]:
            words[i]["speaker"] = words[i - 1]["speaker"]

    for i in range(1, len(words) - 1):
        prev_speaker = words[i - 1]["speaker"]
        next_speaker = words[i + 1]["speaker"]
        if prev_speaker == next_speaker and words[i]["speaker"] != prev_speaker:
            words[i]["speaker"] = prev_speaker

    return words


def group_words_into_segments(words: List[Dict[str, Any]]) -> List[Segment]:
    if not words:
        return []

    segments: List[Segment] = []
    current_words = [words[0]]
    current_speaker = words[0].get("speaker")

    for i in range(1, len(words)):
        word = words[i]
        if word["speaker"] != current_speaker:
            segments.append(
                {
                    "id": len(segments),
                    "start": current_words[0]["start"],
                    "end": current_words[-1]["end"],
                    "text": _build_text_from_words(current_words),
                    "speaker": current_speaker,
                }
            )
            current_words = [word]
            current_speaker = word["speaker"]
        else:
            current_words.append(word)

    segments.append(
        {
            "id": len(segments),
            "start": current_words[0]["start"],
            "end": current_words[-1]["end"],
            "text": _build_text_from_words(current_words),
            "speaker": current_speaker,
        }
    )

    for segment in segments:
        segment["text"] = _clean_text(segment["text"])

    return segments


def _transcribe_words(model: Any, wav_path: str) -> List[Dict[str, Any]]:
    words: List[Dict[str, Any]] = []
    chunk_result = model.recognize(wav_path)
    if not chunk_result or not chunk_result.text:
        return words

    punctuation_marks = {".", ",", "!", "?", ":", ";"}

    for index, (token, timestamp) in enumerate(zip(chunk_result.tokens, chunk_result.timestamps)):
        cleaned_token = _clean_text(token)
        if not cleaned_token:
            continue

        if cleaned_token in punctuation_marks and words:
            words[-1]["word"] += cleaned_token
            words[-1]["raw_token"] += token
            continue

        next_timestamp = chunk_result.timestamps[index + 1] if index < len(chunk_result.timestamps) - 1 else timestamp + 0.3
        words.append(
            {
                "start": float(timestamp),
                "end": float(next_timestamp),
                "word": cleaned_token,
                "raw_token": token,
            }
        )
    return words


def _build_single_speaker_segment(words: List[Dict[str, Any]]) -> List[Segment]:
    return [
        {
            "id": 0,
            "start": words[0]["start"] if words else 0,
            "end": words[-1]["end"] if words else 0,
            "text": _build_text_from_words(words),
            "speaker": "SPEAKER_00",
        }
    ]


def _transcribe_audio_chunks(model: Any, wav_path: str, audio_duration: float, temp_dir_path: Path) -> tuple[List[Dict[str, Any]], float]:
    words: List[Dict[str, Any]] = []
    transcription_time = 0.0
    chunk_extraction_time = 0.0
    current_offset = 0.0
    chunk_index = 0

    while current_offset < audio_duration:
        chunk_duration = min(CHUNK_DURATION_S, audio_duration - current_offset)
        if chunk_duration <= 0.0:
            break

        chunk_wav_path = temp_dir_path / f"chunk_{chunk_index:05d}.wav"
        extraction_start_time = time.perf_counter()
        _extract_audio_chunk(wav_path, chunk_wav_path.as_posix(), current_offset, chunk_duration)
        chunk_extraction_time += time.perf_counter() - extraction_start_time

        transcription_start_time = time.perf_counter()
        chunk_words = _transcribe_words(model, chunk_wav_path.as_posix())
        transcription_time += time.perf_counter() - transcription_start_time
        for word in chunk_words:
            word["start"] = float(word["start"]) + current_offset
            word["end"] = float(word["end"]) + current_offset
        words.extend(chunk_words)

        current_offset += chunk_duration
        chunk_index += 1

    return words, transcription_time, chunk_extraction_time


def transcribe_audio(
    audio_path: str,
    model_size: str = DEFAULT_MODEL,
    language: str = DEFAULT_LANGUAGE,
    num_speakers: int | None = DEFAULT_NUM_SPEAKERS,
    use_diarization: bool = True,
    asr_model: Any | None = None,
    diarization_pipeline: Any | None = None,
) -> TranscriptionResult:
    source_path = Path(audio_path).expanduser().resolve()

    total_start_time = time.perf_counter()
    preprocessing_start_time = time.perf_counter()

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_dir_path = Path(temp_dir)
        wav_path = (temp_dir_path / "input.wav").as_posix()
        _run_ffmpeg_convert_to_wav(source_path.as_posix(), wav_path)
        audio_duration = _get_audio_duration(wav_path)
        preprocessing_time = time.perf_counter() - preprocessing_start_time

        diarization_time = 0.0
        handoff_time = 0.0
        model_load_time = 0.0
        chunk_extraction_time = 0.0
        transcription_time = 0.0

        words: List[Dict[str, Any]] = []
        diarization_result: Any | None = None

        if use_diarization:
            pipeline = diarization_pipeline or _get_cached_diarization_pipeline()
            diarization_kwargs: Dict[str, Any] = {}
            if num_speakers is not None:
                diarization_kwargs["num_speakers"] = num_speakers

            print("Diarizing...")
            diarization_start_time = time.perf_counter()
            diarization_result = pipeline(wav_path, **diarization_kwargs)
            diarization_time = time.perf_counter() - diarization_start_time

            _release_diarization_pipeline(pipeline)

            del pipeline
            del diarization_pipeline
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        model_load_start_time = time.perf_counter()
        model = asr_model or _get_cached_model(model_size)
        model_load_time = time.perf_counter() - model_load_start_time

        print("Transcribing...")
        words, transcription_time, chunk_extraction_time = _transcribe_audio_chunks(
            model, wav_path, audio_duration, temp_dir_path
        )

        if use_diarization and diarization_result is not None and words:
            handoff_start_time = time.perf_counter()
            words = assign_speaker_to_words(words, diarization_result)
            segments = group_words_into_segments(words)
            handoff_time = time.perf_counter() - handoff_start_time
        else:
            segments = _build_single_speaker_segment(words)

    total_time = time.perf_counter() - total_start_time
    full_text = _clean_text(" ".join(s["text"] for s in segments))

    result: TranscriptionResult = {
        "task": "transcribe",
        "language": language,
        "duration": audio_duration,
        "model": model_size,
        "text": full_text,
        "segments": cast(List[Segment], segments),
        "words": words,
        "audio_duration": audio_duration,
        "preprocessing_time": preprocessing_time,
        "model_load_time": model_load_time,
        "chunk_extraction_time": chunk_extraction_time,
        "transcription_time": transcription_time,
        "diarization_time": diarization_time,
        "handoff_time": handoff_time,
        "total_time": total_time,
        "transcription_rtf": _safe_rtf(transcription_time, audio_duration),
        "diarization_rtf": _safe_rtf(diarization_time, audio_duration),
        "total_rtf": _safe_rtf(total_time, audio_duration),
        "runtime": total_time,
    }

    return result
