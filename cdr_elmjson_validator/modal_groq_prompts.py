"""
Runs the Groq runners of the ELM benchmark on Modal, where the Groq key is stored
as a secret, and brings the result files back. No GPU: the model runs at Groq.

    # prompt study (run_prompt_experiments_41.py)
    modal run modal_groq_prompts.py --models "gpt-oss-20b gpt-oss-120b" \
        --modes "minimal structured" --out-dir results/prompts/rerun

    # five trials of the main table (run_multi_trial.py)
    modal run modal_groq_prompts.py --runner multi_trial --models qwen3.8-27b --out-dir results/multi_trial

    # five trials of one ablation condition (run_ablation_multi_trial.py); leave --modes out for all four
    modal run modal_groq_prompts.py --runner ablation --models qwen3.8-27b --modes no_cpg \
        --out-dir results/ablation_multi_trial

    # ask again for the rows whose call failed (source "error"), see repair_error_rows.py
    modal run modal_groq_prompts.py --repair "results/ablation_multi_trial/results-qwen3.8-27b-no_cpg-trial3.csv"

Only the per-run result files come back. The summary files that the two trial
runners write stay in the container, so a run of one model does not overwrite
the summaries of the others.
"""
from pathlib import Path

import modal

BASE_DIR = Path(__file__).parent
app = modal.App("elm-groq-prompts")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("groq>=0.4.0", "modal", "numpy", "pandas")
    .add_local_dir(str(BASE_DIR), "/root/elm",
                   ignore=["results/**", "notebooks/**", "**/__pycache__/**"])
)


@app.function(image=image, timeout=4 * 3600, secrets=[modal.Secret.from_name("groq-api-key")])
def run_prompts(models: list[str], modes: list[str], runner: str = "prompts") -> dict:
    """Run the pairs in the container and return {file name: CSV text}."""
    import shutil
    import subprocess
    import sys

    work = "/tmp/elm"
    shutil.copytree("/root/elm", work, dirs_exist_ok=True)
    out = Path(work) / "out"
    if runner == "prompts":
        commands = [["run_prompt_experiments_41.py", "--models", *models, "--modes", *modes, "--output-dir", str(out)]]
        pattern = "results-*.csv"
    elif runner == "multi_trial":
        commands = [["run_multi_trial.py", "--model", m, "--output-dir", str(out)] for m in models]
        pattern = "results-*-trial*.csv"
    elif runner == "ablation":
        commands = [["run_ablation_multi_trial.py", "--model", m, "--output-dir", str(out)]
                    + (["--condition", c] if c else []) for m in models for c in (modes or [None])]
        pattern = "results-*-trial*.csv"
    elif runner == "repair":  # models: file names, modes: their CSV texts
        out.mkdir(parents=True, exist_ok=True)
        for name, text in zip(models, modes):
            (out / name).write_text(text)
        commands = [["repair_error_rows.py", *[str(out / name) for name in models]]]
        pattern = "results-*.csv"
    else:
        raise ValueError(f"unknown runner {runner}")
    for command in commands:
        subprocess.run([sys.executable, "-u", *command], cwd=work, check=True)
    return {p.name: p.read_text() for p in sorted(out.glob(pattern))}


@app.local_entrypoint()
def main(models: str = "", out_dir: str = "", modes: str = "", runner: str = "prompts", repair: str = ""):
    if repair:  # result files with failed calls; they are rewritten in place
        paths = [Path(x) for x in repair.split()]
        files = run_prompts.remote([x.name for x in paths], [x.read_text() for x in paths], "repair")
        for x in paths:
            x.write_text(files[x.name])
            print(f"Rewrote {x}")
        return
    files = run_prompts.remote(models.split(), modes.split(), runner)
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (target / name).write_text(text)
        print(f"Wrote {target / name}")
