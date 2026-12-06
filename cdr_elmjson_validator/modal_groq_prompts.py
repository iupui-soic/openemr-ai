"""
Runs run_prompt_experiments_41.py on Modal, where the Groq key is stored as a
secret, and brings the result files back. No GPU: the model runs at Groq.

    modal run modal_groq_prompts.py --models "gpt-oss-20b gpt-oss-120b" \
        --modes "minimal structured" --out-dir results/prompts/rerun
"""
from pathlib import Path

import modal

BASE_DIR = Path(__file__).parent
app = modal.App("elm-groq-prompts")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("groq>=0.4.0", "modal")
    .add_local_dir(str(BASE_DIR), "/root/elm",
                   ignore=["results/**", "notebooks/**", "**/__pycache__/**"])
)


@app.function(image=image, timeout=2 * 3600, secrets=[modal.Secret.from_name("groq-api-key")])
def run_prompts(models: list[str], modes: list[str]) -> dict:
    """Run the pairs in the container and return {file name: CSV text}."""
    import shutil
    import subprocess
    import sys

    work = "/tmp/elm"
    shutil.copytree("/root/elm", work, dirs_exist_ok=True)
    out = Path(work) / "out"
    subprocess.run([sys.executable, "-u", "run_prompt_experiments_41.py", "--models", *models,
                    "--modes", *modes, "--output-dir", str(out)], cwd=work, check=True)
    return {p.name: p.read_text() for p in sorted(out.glob("results-*.csv"))}


@app.local_entrypoint()
def main(models: str, modes: str, out_dir: str):
    files = run_prompts.remote(models.split(), modes.split())
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (target / name).write_text(text)
        print(f"Wrote {target / name}")
