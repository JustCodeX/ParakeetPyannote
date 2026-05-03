import json
import os
from pathlib import Path
from typing import cast

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import torch.multiprocessing as mp

from eval import GroundTruthTurn, evaluate_result, load_ground_truth, _parse_ground_truth_file
from savetranscript import save_transcription_to_file
from transcription import DEFAULT_LANGUAGE, DEFAULT_MODEL, DEFAULT_NUM_SPEAKERS, preload_models, transcribe_audio

def run_comparison() -> None:
    parser = argparse.ArgumentParser(description="Transcribe audio using ONNX ASR and pyannote diarization")
    parser.add_argument("audio_file", help="Path to the audio file")
    parser.add_argument("--ground-truth", default=None, help="Optional explicit path to an RTTM ground-truth file")
    parser.add_argument("--language", default=DEFAULT_LANGUAGE, help="Language code")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--num-speakers", type=int, default=DEFAULT_NUM_SPEAKERS)
    parser.add_argument("--diarize", dest="diarize", action="store_true", default=True, help="Enable diarization (default)")
    parser.add_argument("--no-diarize", dest="diarize", action="store_false", help="Disable diarization")
    parser.add_argument("--response-format", default="text", choices=["json", "verbose_json", "text"])
    args = parser.parse_args()

    use_diarization = args.diarize
    num_speakers = args.num_speakers if use_diarization else None

    print(f"---------- Initializing Pipeline ----------")

    preload_models(
        model_name=args.model,
        use_diarization=use_diarization,
    )

    result = transcribe_audio(
        audio_path=args.audio_file,
        model_size=args.model,
        language=args.language,
        num_speakers=num_speakers,
        use_diarization=use_diarization,
    )

    ground_truth_data = (
        _parse_ground_truth_file(Path(args.ground_truth).expanduser().resolve())
        if args.ground_truth
        else load_ground_truth(args.audio_file)
    )

    metrics = evaluate_result(
        result,
        ground_truth_data.get("text", ""),
        ground_truth_data.get("turns", cast(list[GroundTruthTurn], [])),
    )
    result["ground_truth"] = ground_truth_data.get("text", "")
    result["wer"] = metrics["wer"]
    result["cer"] = metrics["cer"]
    result["der"] = metrics["der"]
    result["wder"] = metrics["wder"]
    result["audio_file"] = args.audio_file
    result["language"] = args.language

    save_transcription_to_file(result)

    print()
    print("=== FINAL RESULTS SUMMARY ===")
    print(
        f"Model: {DEFAULT_MODEL} | WER: {metrics['wer']:.3f} | CER: {metrics['cer']:.3f} | "
        f"DER: {metrics['der']:.3f} | WDER: {metrics['wder']:.3f} | Runtime: {result.get('runtime', 0.0):.2f}s"
    )

    if args.response_format in {"json", "verbose_json"}:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    mp.freeze_support()
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    run_comparison()
