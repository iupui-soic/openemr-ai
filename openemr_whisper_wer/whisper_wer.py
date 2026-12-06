"""
Whisper WER Calculator

Fetches audio from Notion database, transcribes with Whisper on Modal (ephemeral),
calculates Word Error Rate, and generates detailed error analysis.

Usage:
    python whisper_wer.py --output results.csv
    python whisper_wer.py --output results.csv --use-large-v3  # More accurate, slower
    python whisper_wer.py --kaggle  # Evaluate on Kaggle medical speech dataset
    python whisper_wer.py --kaggle --split validate --output-dir ./results
    python whisper_wer.py --local-dataset primock57 --output results/primock57-whisper-turbo.csv
    python whisper_wer.py --local-dataset fareez --output results/fareez-whisper-v3.csv --use-large-v3

Requirements:
    pip install modal jiwer pandas requests notion-client httpx
"""

import os

import modal

# Local-only imports (not needed in Modal container)
if not os.environ.get("MODAL_IS_REMOTE"):
    from wer_utils import (
        NotionFetcher,
        WERCalculator,
        calculate_and_save_results,
        add_normalized_wer,
    )

# ============================================================================
# Modal App - Whisper Transcription (Ephemeral)
# ============================================================================

app = modal.App("whisper-transcription")

# Reference the Kaggle dataset volume (for --kaggle mode)
kaggle_volume = modal.Volume.from_name("medical-speech-dataset")

whisper_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install(
        "torch",
        "transformers",
        "accelerate",
        "datasets[audio]",
        "soundfile",
        "librosa",
        "jiwer",
        "pandas",
    )
)


# Whisper's own safeguards against repetition loops. The first runs used the
# chunked pipeline (chunk_length_s=30), which decodes each window greedily and
# cannot use them: one 12-word Kaggle utterance came back with 432 inserted
# words. With --loop-guards the recording is decoded in sequence, a window whose
# text compresses too well or has a low average log-probability is decoded
# again at a higher temperature, and no window is conditioned on the text
# before it. The values are the ones on the openai/whisper-large-v3-turbo model card.
LOOP_GUARD_KWARGS = {
    "condition_on_prev_tokens": False,
    "compression_ratio_threshold": 1.35,
    "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    "logprob_threshold": -1.0,
    "no_speech_threshold": 0.6,
    "return_timestamps": True,
    # Every dataset here is English. Without these the model guesses the language, and in a
    # first rerun on 2026-12-06 it answered 23 accented Kaggle utterances (Large v3) and 3
    # (Large v3 Turbo) in Malay, Hindi or Punjabi, each scored at about 100%.
    "language": "en",
    "task": "transcribe",
}


def load_whisper(model_id: str):
    """Model and processor without the pipeline, for decoding with the loop guards."""
    import torch
    import transformers
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, torch_dtype=dtype, low_cpu_mem_usage=True, use_safetensors=True).to(device)
    processor = AutoProcessor.from_pretrained(model_id)
    print(f"Loaded {model_id} with loop guards (transformers {transformers.__version__}, torch {torch.__version__})")
    return model, processor


def transcribe_with_loop_guards(model, processor, wav_path: str) -> str:
    """Sequential decoding of one 16 kHz mono WAV file with LOOP_GUARD_KWARGS."""
    import soundfile as sf
    import torch

    audio, rate = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if len(audio) > 30 * rate:
        # Longer than one window: keep the whole recording and let generate() walk through it.
        inputs = processor(audio, sampling_rate=rate, return_tensors="pt", truncation=False,
                           padding="longest", return_attention_mask=True)
    else:
        inputs = processor(audio, sampling_rate=rate, return_tensors="pt", return_attention_mask=True)
    inputs = inputs.to(model.device, dtype=model.dtype)
    torch.manual_seed(0)  # the fallback temperatures sample, so fix the seed per recording
    ids = model.generate(**inputs, **LOOP_GUARD_KWARGS)
    return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def to_wav_16k(input_path: str) -> str:
    """Convert any audio file to 16 kHz mono WAV next to it and return the new path."""
    import subprocess

    output_path = input_path.rsplit('.', 1)[0] + "_16k_mono.wav"
    subprocess.run(["ffmpeg", "-y", "-i", input_path, "-ar", "16000", "-ac", "1",
                    "-c:a", "pcm_s16le", output_path], check=True, capture_output=True)
    return output_path


@app.cls(image=whisper_image, gpu="A100", timeout=1800)
class WhisperTranscriber:
    # Use modal.parameter() instead of __init__ (Modal deprecation fix)
    model_id: str = modal.parameter(default="openai/whisper-large-v3-turbo")
    loop_guards: bool = modal.parameter(default=False)

    @modal.enter()
    def load_model(self):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        if self.loop_guards:
            self.model, self.processor = load_whisper(self.model_id)
            return

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        print(f"Loading {self.model_id}...")
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id,
            torch_dtype=self.torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        )
        model.to(self.device)

        processor = AutoProcessor.from_pretrained(self.model_id)
        # Use batch_size=4 for large-v3 (full) to be safe on long audio
        batch = 4 if "large-v3" in self.model_id and "turbo" not in self.model_id else 16
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            chunk_length_s=30,
            batch_size=batch,
            torch_dtype=self.torch_dtype,
            device=self.device,
        )
        print("Model loaded!")

    @modal.method()
    def transcribe(self, audio_bytes: bytes) -> str:
        """
        Transcribe audio bytes to text.

        Args:
            audio_bytes: Raw audio file bytes (m4a, mp3, wav, etc.)

        Returns:
            Transcribed text
        """
        import tempfile
        import os
        import subprocess

        # Detect format from magic bytes
        if audio_bytes[:12].find(b'ftyp') >= 0:
            suffix = ".m4a"
        elif audio_bytes[:3] == b'ID3' or audio_bytes[:2] == b'\xff\xfb':
            suffix = ".mp3"
        elif audio_bytes[:4] == b'RIFF':
            suffix = ".wav"
        elif audio_bytes[:4] == b'fLaC':
            suffix = ".flac"
        elif audio_bytes[:4] == b'OggS':
            suffix = ".ogg"
        else:
            suffix = ".m4a"

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(audio_bytes)
            input_path = f.name

        output_path = input_path.rsplit('.', 1)[0] + "_converted.wav"

        try:
            # Convert to 16kHz mono WAV for optimal Whisper performance
            subprocess.run([
                "ffmpeg", "-y", "-i", input_path,
                "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", output_path
            ], check=True, capture_output=True)

            if self.loop_guards:
                return transcribe_with_loop_guards(self.model, self.processor, output_path)
            result = self.pipe(output_path, return_timestamps=True)
            return result["text"].strip()

        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"FFmpeg conversion failed: {e.stderr.decode()}")
        finally:
            if os.path.exists(input_path):
                os.unlink(input_path)
            if os.path.exists(output_path):
                os.unlink(output_path)


# ============================================================================
# Kaggle Dataset Evaluator (Volume-based)
# ============================================================================

# Image with wer_utils.py for Kaggle evaluation
whisper_kaggle_image = whisper_image.add_local_file(
    os.path.join(os.path.dirname(__file__), "wer_utils.py"),
    "/root/wer_utils.py",
)

@app.cls(
    image=whisper_kaggle_image,
    gpu="A10G",
    timeout=1800,
    volumes={"/data": kaggle_volume},
)
class WhisperKaggleEvaluator:
    """Evaluates Whisper on Kaggle medical speech dataset."""

    # Use modal.parameter() instead of __init__ (Modal deprecation fix)
    model_id: str = modal.parameter(default="openai/whisper-large-v3-turbo")
    loop_guards: bool = modal.parameter(default=False)

    @modal.enter()
    def load_model(self):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        if self.loop_guards:
            self.model, self.processor = load_whisper(self.model_id)
            return

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        print(f"Loading {self.model_id}...")
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id,
            torch_dtype=self.torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        )
        model.to(self.device)

        processor = AutoProcessor.from_pretrained(self.model_id)
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            chunk_length_s=30,
            batch_size=16,
            torch_dtype=self.torch_dtype,
            device=self.device,
        )
        print("Model loaded!")

    @modal.method()
    def evaluate_dataset(self, split: str = "validate") -> list[dict]:
        """Evaluate Whisper on Kaggle dataset."""
        import sys
        sys.path.insert(0, "/root")
        from wer_utils import load_kaggle_dataset, calculate_wer_metrics

        entries = load_kaggle_dataset(split)
        results = []

        for i, entry in enumerate(entries):
            print(f"[{i+1}/{len(entries)}] {entry['file_name']}")
            try:
                if self.loop_guards:
                    import shutil
                    import tempfile
                    with tempfile.TemporaryDirectory() as tmp:
                        copy = shutil.copy(entry["path"], tmp)
                        transcript = transcribe_with_loop_guards(self.model, self.processor, to_wav_16k(copy))
                else:
                    result = self.pipe(entry["path"], return_timestamps=True)
                    transcript = result["text"].strip()

                metrics = calculate_wer_metrics(entry["transcript"], transcript)
                print(f"  WER: {metrics['wer']:.2%}")

                results.append({
                    "name": entry["file_name"],
                    "ground_truth": entry["transcript"],
                    "transcript": transcript,
                    **metrics
                })
            except Exception as e:
                print(f"  ERROR: {e}")
                results.append({
                    "name": entry["file_name"],
                    "ground_truth": entry["transcript"],
                    "transcript": "",
                    "wer": 1.0,
                    "error": str(e)
                })

        return results


# ============================================================================
# Main Pipeline
# ============================================================================

def run_pipeline(
        database_id: str,
        output_csv: str = "results.csv",
        use_large_v3: bool = False,
        error_report_path: str = "error_analysis.txt",
        loop_guards: bool = False,
):
    """
    Run the complete Whisper WER pipeline.

    Args:
        database_id: Notion database ID
        output_csv: Path for results CSV
        use_large_v3: Use whisper-large-v3 instead of turbo (slower, more accurate)
        error_report_path: Path for detailed error analysis report
    """
    print("=" * 60)
    print("Whisper WER Pipeline")
    print("=" * 60)

    model_id = "openai/whisper-large-v3" if use_large_v3 else "openai/whisper-large-v3-turbo"
    print(f"Model: {model_id}")

    # Initialize
    print("\n[1/5] Fetching entries from Notion...")
    fetcher = NotionFetcher()
    entries = fetcher.get_entries(database_id)
    print(f"  Found {len(entries)} entries")

    if not entries:
        print("No entries found!")
        return

    wer_calc = WERCalculator()
    results = []

    # Run Modal transcription (ephemeral)
    print("\n[2/5] Starting Whisper transcription...")

    with app.run():
        transcriber = WhisperTranscriber(model_id=model_id, loop_guards=loop_guards)

        for i, entry in enumerate(entries):
            name = entry["name"]
            print(f"\n  [{i+1}/{len(entries)}] {name}")

            try:
                # Download
                print(f"    Downloading audio...")
                audio_bytes = fetcher.download_audio(entry["audio_url"])
                print(f"    Downloaded {len(audio_bytes):,} bytes")

                # Transcribe
                print(f"    Transcribing...")
                transcript = transcriber.transcribe.remote(audio_bytes)

                # Calculate WER
                metrics = wer_calc.calculate(entry["ground_truth"], transcript)
                print(f"    WER: {metrics['wer']:.4f} ({metrics['wer']*100:.2f}%)")

                results.append({
                    "name": name,
                    "ground_truth": entry["ground_truth"],
                    "transcript": transcript,
                    **metrics
                })

            except Exception as e:
                print(f"    ERROR: {e}")
                results.append({
                    "name": name,
                    "ground_truth": entry.get("ground_truth", ""),
                    "transcript": "",
                    "wer": 1.0,
                    "error": str(e)
                })

    # Calculate and save results
    return calculate_and_save_results(
        results=results,
        wer_calc=wer_calc,
        model_name=model_id,
        output_csv=output_csv,
        error_report_path=error_report_path,
    )


# ============================================================================
# Local Dataset Pipeline (PriMock57 / Fareez OSCE)
# ============================================================================

def run_local_pipeline(
        dataset_name: str,
        output_csv: str = "results.csv",
        use_large_v3: bool = False,
        loop_guards: bool = False,
        shard: tuple | None = None,
):
    """
    Run Whisper WER evaluation on a local dataset (PriMock57 or Fareez OSCE).

    shard (K, N) transcribes every N-th recording starting at the K-th, so that N
    processes, each with its own container, can share a long run.

    Args:
        dataset_name: 'primock57' or 'fareez'
        output_csv: Path for results CSV
        use_large_v3: Use whisper-large-v3 instead of turbo
    """
    import pandas as pd
    from pathlib import Path

    model_id = "openai/whisper-large-v3" if use_large_v3 else "openai/whisper-large-v3-turbo"
    model_name = "whisper-v3" if use_large_v3 else "whisper-turbo"

    # Load dataset
    if dataset_name == "primock57":
        from primock57_utils import load_primock57_dataset
        entries = load_primock57_dataset("data/primock57")
    else:
        from fareez_utils import load_fareez_dataset
        entries = load_fareez_dataset("data/fareez_osce")
    if shard:
        entries = entries[shard[0]::shard[1]]

    print("=" * 60)
    print(f"Whisper Local Dataset WER Evaluation ({dataset_name})")
    print("=" * 60)
    print(f"Model: {model_id}")
    print(f"Entries: {len(entries)}")
    print()

    wer_calc = WERCalculator()
    results = []

    with app.run():
        transcriber = WhisperTranscriber(model_id=model_id, loop_guards=loop_guards)

        for i, entry in enumerate(entries):
            print(f"\n  [{i+1}/{len(entries)}] {entry['file_name']}")
            try:
                audio_bytes = Path(entry["path"]).read_bytes()
                print(f"    Read {len(audio_bytes):,} bytes")

                transcript = transcriber.transcribe.remote(audio_bytes)

                metrics = wer_calc.calculate(entry["transcript"], transcript)
                print(f"    WER: {metrics['wer']:.4f} ({metrics['wer']*100:.2f}%)")

                results.append({
                    "name": entry["file_name"],
                    "ground_truth": entry["transcript"],
                    "transcript": transcript,
                    **metrics
                })
            except Exception as e:
                print(f"    ERROR: {e}")
                results.append({
                    "name": entry["file_name"],
                    "ground_truth": entry.get("transcript", ""),
                    "transcript": "",
                    "wer": 1.0,
                    "error": str(e)
                })

    # Save results
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)

    valid = [r for r in results if "error" not in r or not r.get("error")]
    avg_wer = sum(r["wer"] for r in valid) / len(valid) if valid else 1.0

    print(f"\n{'=' * 60}")
    print(f"RESULTS SUMMARY - {model_name} on {dataset_name}")
    print(f"{'=' * 60}")
    print(f"Entries: {len(results)} total, {len(valid)} successful")
    print(f"Average WER: {avg_wer:.4f} ({avg_wer*100:.2f}%)")
    print(f"Results saved to: {output_csv}")

    return {
        "model": model_name,
        "model_id": model_id,
        "dataset": dataset_name,
        "avg_wer": avg_wer,
        "samples": len(valid),
        "total": len(results),
        "output_csv": output_csv,
    }


# ============================================================================
# Kaggle Pipeline
# ============================================================================

def run_kaggle_pipeline(
        split: str = "validate",
        output_dir: str = ".",
        use_large_v3: bool = False,
        loop_guards: bool = False,
):
    """
    Run Whisper WER evaluation on Kaggle medical speech dataset.

    Args:
        split: Dataset split to use ('validate' or 'train')
        output_dir: Directory for output CSV files
        use_large_v3: Use whisper-large-v3 instead of turbo
    """
    import pandas as pd

    model_id = "openai/whisper-large-v3" if use_large_v3 else "openai/whisper-large-v3-turbo"
    model_name = "whisper-v3" if use_large_v3 else "whisper-turbo"

    print("=" * 60)
    print("Whisper Kaggle Dataset WER Evaluation")
    print("=" * 60)
    print(f"Model: {model_id}")
    print(f"Split: {split}")
    print()

    with app.run():
        evaluator = WhisperKaggleEvaluator(model_id=model_id, loop_guards=loop_guards)
        results = evaluator.evaluate_dataset.remote(split)

    # Save results
    output_csv = os.path.join(output_dir, f"kaggle-results-{model_name}.csv")
    df = add_normalized_wer(pd.DataFrame(results))
    df.to_csv(output_csv, index=False)

    # Calculate summary
    valid = [r for r in results if "error" not in r or not r.get("error")]
    if valid:
        avg_wer = sum(r["wer"] for r in valid) / len(valid)
    else:
        avg_wer = 1.0

    print(f"\n{'=' * 60}")
    print(f"RESULTS SUMMARY - {model_name}")
    print(f"{'=' * 60}")
    print(f"Entries: {len(results)} total, {len(valid)} successful")
    print(f"Average WER: {avg_wer:.4f} ({avg_wer*100:.2f}%)")
    print(f"Results saved to: {output_csv}")

    return {
        "model": model_name,
        "model_id": model_id,
        "avg_wer": avg_wer,
        "samples": len(valid),
        "total": len(results),
        "output_csv": output_csv,
    }


# ============================================================================
# CLI
# ============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Calculate WER using Whisper with detailed error analysis"
    )
    parser.add_argument(
        "--database-id",
        default="294a6166c4978050930fea2073e66dc2",
        help="Notion database ID (for Notion mode)",
    )
    parser.add_argument(
        "--output",
        default="results.csv",
        help="Output CSV path (for Notion mode)",
    )
    parser.add_argument(
        "--error-report",
        default="error_analysis.txt",
        help="Error analysis report path (for Notion mode)",
    )
    parser.add_argument(
        "--use-large-v3",
        action="store_true",
        help="Use whisper-large-v3 (more accurate, slower) instead of turbo",
    )
    # Kaggle mode arguments
    parser.add_argument(
        "--kaggle",
        action="store_true",
        help="Evaluate on Kaggle medical speech dataset instead of Notion",
    )
    parser.add_argument(
        "--split",
        default="validate",
        choices=["validate", "train"],
        help="Kaggle dataset split to use (default: validate)",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Output directory for Kaggle results CSV",
    )
    # Local dataset mode
    parser.add_argument(
        "--local-dataset",
        choices=["primock57", "fareez"],
        help="Use a local dataset (PriMock57 or Fareez OSCE)",
    )

    parser.add_argument(
        "--loop-guards",
        action="store_true",
        help="Decode in sequence with Whisper's temperature fallback and thresholds "
             "(all modes: institutional Notion, Kaggle, and local datasets). Without it the chunked pipeline is used, as in the first runs",
    )

    parser.add_argument("--shard", default=None,
                        help="K/N: with --local-dataset, every N-th recording starting at the K-th (K from 0). "
                             "The output file gets the suffix .shardKofN")
    parser.add_argument("--merge-shards", type=int, default=None, metavar="N",
                        help="join the N shard files of --output into --output and exit")
    args = parser.parse_args()

    if args.merge_shards:
        import pandas as pd
        parts = [f"{args.output}.shard{k}of{args.merge_shards}" for k in range(args.merge_shards)]
        df = pd.concat([pd.read_csv(part) for part in parts]).sort_values("name")
        if df.name.duplicated().any():
            raise SystemExit("a recording is in more than one shard")
        df.to_csv(args.output, index=False)
        print(f"Wrote {args.output} ({len(df)} recordings from {args.merge_shards} shards)")
        return

    shard = None
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        if not 0 <= k < n:
            raise SystemExit("--shard K/N needs 0 <= K < N")
        shard = (k, n)
        args.output = f"{args.output}.shard{k}of{n}"

    if args.local_dataset:
        run_local_pipeline(
            dataset_name=args.local_dataset,
            output_csv=args.output,
            use_large_v3=args.use_large_v3,
            loop_guards=args.loop_guards,
            shard=shard,
        )
    elif args.kaggle:
        run_kaggle_pipeline(
            split=args.split,
            output_dir=args.output_dir,
            use_large_v3=args.use_large_v3,
            loop_guards=args.loop_guards,
        )
    else:
        run_pipeline(
            database_id=args.database_id,
            output_csv=args.output,
            use_large_v3=args.use_large_v3,
            error_report_path=args.error_report,
            loop_guards=args.loop_guards,
        )


if __name__ == "__main__":
    main()
