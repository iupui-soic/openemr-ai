"""
Runs run_new_models_multi_trial.py for one small model on a Modal GPU, from its
Hugging Face weights, and brings the per-trial CSVs back.

It exists for models whose stored trials came through an API provider (Gemma 3 4B
through OpenRouter), so that they can be run with the same local code path, the
same decoding and the same saved raw answers as the other small models.

Usage:
    modal run modal_small_models.py --model gemma-3-4b --out-dir results/multi_trial
    modal run modal_small_models.py --model gemma-3-4b --trials 1 --out-dir /tmp/check

The library versions match the machine that ran the other small models
(torch 2.8.0, transformers 4.57.6). The GPU is an L40S, the same class as the
RTX 6000 Ada used there.
"""
from pathlib import Path

import modal

BASE_DIR = Path(__file__).parent
app = modal.App("elm-small-models")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", "transformers==4.57.6", "accelerate==1.13.0",
                 "sentencepiece", "protobuf", "numpy", "modal")
    .add_local_dir(str(BASE_DIR), "/root/elm",
                   ignore=["results/**", "notebooks/**", "**/__pycache__/**"])
)
cache = modal.Volume.from_name("elm-small-models-cache", create_if_missing=True)


@app.function(image=image, gpu="L40S", timeout=3 * 3600, volumes={"/cache": cache},
              secrets=[modal.Secret.from_name("huggingface")])
def run_model(model: str, trials: int = 5, first_trial: int = 1) -> dict:
    """Run the trials in the container and return {file name: CSV text}."""
    import os
    import shutil
    import subprocess
    import sys

    os.environ["HF_HOME"] = "/cache"
    work = "/tmp/elm"
    shutil.copytree("/root/elm", work, dirs_exist_ok=True)
    subprocess.run([sys.executable, "-u", "run_new_models_multi_trial.py", "--model", model,
                    "--local-weights", "--trials", str(trials), "--first-trial", str(first_trial)],
                   cwd=work, check=True)
    cache.commit()
    out = Path(work) / "results" / "multi_trial"
    return {p.name: p.read_text() for p in sorted(out.glob(f"results-{model}-trial*.csv"))}


@app.local_entrypoint()
def main(model: str, out_dir: str, trials: int = 5, first_trial: int = 1):
    files = run_model.remote(model, trials, first_trial)
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (target / name).write_text(text)
        print(f"Wrote {target / name}")
