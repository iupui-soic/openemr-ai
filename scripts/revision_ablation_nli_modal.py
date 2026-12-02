"""
Run the NLI stage of revision_ablation_fulltext_metrics.py on a Modal GPU.

The NLI stage scores about 300,000 sentence pairs with DeBERTa-v3-large, which needs a CUDA GPU
to finish in reasonable time. This launcher runs only that stage in a Modal container and writes
its stage file into the local --work-dir, where revision_ablation_fulltext_metrics.py reads it.

The container receives the generated summaries, the public Fareez transcripts (from the rating
packet) and the chart extracts in rag_models/data/fareez_openemr_extracts, all of which are in
this repository. Both models are self-hosted in the container. Nothing is sent to a model API.

Run from the repo root:
    modal run scripts/revision_ablation_nli_modal.py --work-dir /path/to/work-dir
"""
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
MODELS = ["pritamdeka/S-PubMedBert-MS-MARCO", "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"]

app = modal.App("ablation-fulltext-nli")


def download_models():
    from huggingface_hub import snapshot_download

    for name in MODELS:
        snapshot_download(name)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers", "pandas", "scipy", "numpy", "sentencepiece", "protobuf",
                 "huggingface_hub")
    .env({"HF_HUB_DISABLE_XET": "1"})
    .run_function(download_models)
    .add_local_dir(REPO / "scripts", remote_path="/repo/scripts", ignore=["__pycache__/**"])
    .add_local_dir(REPO / "rag_models" / "data", remote_path="/repo/rag_models/data")
    # The two files that revision_sota_metrics.load_transcripts reads when the Fareez
    # "Clean Transcripts" folder is absent.
    .add_local_file(REPO / "rag_models" / "rating_packets" / "packet_rater_1.txt",
                    remote_path="/repo/rag_models/rating_packets/packet_rater_1.txt")
    .add_local_file(REPO / "rag_models" / "rating_packets" / "ANSWER_KEY_DO_NOT_SHARE.csv",
                    remote_path="/repo/rag_models/rating_packets/ANSWER_KEY_DO_NOT_SHARE.csv")
    .add_local_dir(REPO / "rag_models" / "results" / "fareez", remote_path="/repo/rag_models/results/fareez",
                   ignore=["**/*.ipynb"])
    .add_local_dir(REPO / "rag_models" / "results" / "revision", remote_path="/repo/rag_models/results/revision")
)


@app.function(image=image, gpu="L40S", timeout=7200)
def nli_stage() -> dict:
    import glob
    import subprocess

    subprocess.run(
        ["python", "/repo/scripts/revision_ablation_fulltext_metrics.py", "--repo", "/repo",
         "--work-dir", "/work", "--stages", "nli"],
        check=True, env={**__import__("os").environ, "HF_HUB_OFFLINE": "1"},
    )
    return {Path(p).name: Path(p).read_text() for p in glob.glob("/work/nli_*.csv")}


@app.local_entrypoint()
def main(work_dir: str):
    files = nli_stage.remote()
    out = Path(work_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out / name).write_text(text)
        print(f"Wrote {out / name}")
