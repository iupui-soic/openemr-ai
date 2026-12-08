"""
Runs the ELM runners with --local-weights on a Modal GPU for the models built on
Gemma 4 (MedGemma 2), which need transformers 5.15 or later, and brings the
result files back. modal_small_models.py keeps transformers 4.57.6 for the
models of 4B and below that were run with it.

MedGemma 2 26B A4B goes where the models above 4B went: the five trials, the
ablation and the prompt study, through the --local-weights path of
run_prompt_experiments_41.py (as Qwen3-32B), on one A100-80GB.

    modal run --detach modal_local_weights.py --runner multi_trial --model medgemma-2-26b-a4b \
        --out-dir results/multi_trial
    modal run --detach modal_local_weights.py --runner ablation --model medgemma-2-26b-a4b \
        --out-dir results/ablation_multi_trial               # --picks names some conditions
    modal run --detach modal_local_weights.py --runner prompts --model medgemma-2-26b-a4b \
        --out-dir results/prompts                            # --picks names some strategies

MedGemma 2 E4B goes where the models of 4B and below went: the five trials, run
by run_new_models_multi_trial.py --local-weights (as modal_small_models.py runs
it), on one L40S.

    modal run --detach modal_local_weights.py --runner small --model medgemma-2-e4b \
        --out-dir results/multi_trial                        # --first-trial resumes

The weights are cached in the Modal volume elm-hf-cache, so they download once.
Each result file is written to the volume elm-local-results when its run ends.
The first three runners skip a file that is already there, so a run that stops
part way keeps what it finished; the small runner starts at --first-trial. With
--detach the files stay in the volume:
    modal volume get elm-local-results <runner>/<model> <local dir>

The library versions are those of the stored MedGemma 2 runs (torch 2.15.0,
transformers 5.16.1, accelerate 1.16.0). The Hugging Face token comes from the
Modal secret "huggingface" (ELM_HF_SECRET names another one), whose account must
have accepted the model's terms.
"""
import os
from pathlib import Path

import modal

BASE_DIR = Path(__file__).parent
app = modal.App("elm-local-weights")

hf_cache = modal.Volume.from_name("elm-hf-cache", create_if_missing=True)
results_volume = modal.Volume.from_name("elm-local-results", create_if_missing=True)
hf_secret = modal.Secret.from_name(os.environ.get("ELM_HF_SECRET", "huggingface"))

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", "transformers==5.16.1", "accelerate==1.16.0", "sentencepiece", "protobuf",
                 "numpy", "pandas", "modal")
    # The volume keeps the model files; the download's chunk cache stays in the container.
    .env({"HF_HOME": "/hf", "HF_XET_CACHE": "/tmp/hf-xet"})
    .add_local_dir(str(BASE_DIR), "/root/elm",
                   ignore=["results/**", "notebooks/**", "**/__pycache__/**"])
)

MODEL_GPU = {"medgemma-2-26b-a4b": "A100-80GB", "medgemma-2-e4b": "L40S"}
FUNCTION_OPTIONS = dict(image=image, timeout=24 * 3600, secrets=[hf_secret],
                        volumes={"/hf": hf_cache, "/results": results_volume})


def run(runner: str, model: str, picks: list[str], trials: int, first_trial: int, batch_size: int,
        token_budget: int) -> dict:
    """Run one runner for one model in the container and return {file name: CSV text}."""
    import shutil
    import subprocess
    import sys
    import threading

    import accelerate
    import torch
    import transformers

    print(f"torch {torch.__version__}, transformers {transformers.__version__}, accelerate {accelerate.__version__}, "
          f"GPU {torch.cuda.get_device_name(0)}", flush=True)
    work = Path("/tmp/elm")
    shutil.copytree("/root/elm", work, dirs_exist_ok=True)
    out = Path("/results") / runner / model
    out.mkdir(parents=True, exist_ok=True)
    common = ["--local-weights", "--batch-size", str(batch_size), "--output-dir", str(out)]
    if runner == "multi_trial":
        command = ["run_multi_trial.py", "--model", model, "--trials", str(trials), *common]
        pattern = f"results-{model}-trial*.csv"
    elif runner == "ablation":
        command = (["run_ablation_multi_trial.py", "--model", model, "--trials", str(trials),
                    "--token-budget", str(token_budget), *common]
                   + (["--condition", *picks] if picks else []))
        pattern = f"results-{model}-*-trial*.csv"
    elif runner == "prompts":
        command = ["run_prompt_experiments_41.py", "--models", model, *common] + (["--modes", *picks] if picks else [])
        pattern = f"results-{model}-*.csv"
    elif runner == "small":
        # run_new_models_multi_trial.py writes to results/multi_trial; point that at the volume.
        link = work / "results" / "multi_trial"
        link.parent.mkdir(exist_ok=True)
        if link.is_symlink():
            link.unlink()
        link.symlink_to(out)
        command = ["run_new_models_multi_trial.py", "--model", model, "--local-weights",
                   "--trials", str(trials), "--first-trial", str(first_trial)]
        pattern = f"results-{model}-trial*.csv"
    else:
        raise ValueError(f"unknown runner {runner}")

    # Commit the results volume every two minutes, so finished files outlive a stopped run.
    stop = threading.Event()

    def commit_every_two_minutes():
        while not stop.wait(120):
            results_volume.commit()

    threading.Thread(target=commit_every_two_minutes, daemon=True).start()
    try:
        subprocess.run([sys.executable, "-u", *command], cwd=work, check=True)
    finally:
        stop.set()
        results_volume.commit()
        hf_cache.commit()
    return {p.name: p.read_text() for p in sorted(out.glob(pattern))}


# One Modal function per GPU type, with the same body.
@app.function(gpu="A100-80GB", **FUNCTION_OPTIONS)
def run_a100(runner: str, model: str, picks: list[str], trials: int, first_trial: int, batch_size: int,
             token_budget: int) -> dict:
    return run(runner, model, picks, trials, first_trial, batch_size, token_budget)


@app.function(gpu="L40S", **FUNCTION_OPTIONS)
def run_l40s(runner: str, model: str, picks: list[str], trials: int, first_trial: int, batch_size: int,
             token_budget: int) -> dict:
    return run(runner, model, picks, trials, first_trial, batch_size, token_budget)


GPU_FUNCTIONS = {"A100-80GB": run_a100, "L40S": run_l40s}


@app.local_entrypoint()
def main(runner: str, model: str, out_dir: str, picks: str = "", trials: int = 5, first_trial: int = 1,
         batch_size: int = 1, token_budget: int = 24000, gpu: str = ""):
    function = GPU_FUNCTIONS[gpu or MODEL_GPU.get(model, "A100-80GB")]
    files = function.remote(runner, model, picks.split(), trials, first_trial, batch_size, token_budget)
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (target / name).write_text(text)
        print(f"Wrote {target / name}")
