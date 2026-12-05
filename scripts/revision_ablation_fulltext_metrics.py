"""
Full-text automated metrics for the Fareez RAG ablation summaries.

The n=40 ablation (no retrieval, retrieval depth, embedding model, prompt and temperature) was
scored with the default BERTScore and SBERT, which read only the first 510 and 256 tokens of each
text. revision_beyond_jmir_analyses.py showed that those truncated scores do not follow the
clinician ratings (pooled rho 0.01 for default SBERT against 0.53 for full-text SBERT). So the
conclusion that the ablation cells fall within noise was reached with metrics that could not have
shown an effect. This script scores the same stored summaries again with the full-text metrics of
revision_sota_metrics.py and repeats the production-versus-cell comparison.

Scored: the production summaries of the four round-one models (results/fareez/fareez_summaries)
and every stored ablation summary (results/fareez/ablations/<cell>/<model>/<conversation>.txt).
Nothing is generated again. The functions are imported from revision_sota_metrics.py, so the
metrics are computed the same way as for the rated notes.

Comparison, for each ablation cell, model and metric: delta = production minus cell, paired by
conversation, with a bootstrap 95% interval over conversations (5,000 resamples) and a Wilcoxon
signed-rank test. This is the convention of ablation_bootstrap_ci.csv. Rows with model "all" pool
the models of a cell and resample conversations, so that the notes of one conversation stay
together. Note length is included as a metric, because length alone follows the ratings and a
metric that moves only when length moves has not shown more than that.

Outputs, in rag_models/results/fareez/ablations/:
  fareez_ablation_fulltext_metrics.csv   one row per summary
  ablation_fulltext_means.csv            mean of each metric per cell and model
  ablation_fulltext_bootstrap_ci.csv     one row per cell, model and metric

Run: python scripts/revision_ablation_fulltext_metrics.py --repo . > rag_models/results/fareez/ablations/ablation_fulltext_output.txt
Needs torch, transformers, pandas, scipy and the five models of revision_sota_metrics.py in the
local Hugging Face cache. Uses CUDA, or Apple MPS, or the CPU. Each stage is saved in --work-dir,
so a run that stops continues from the last finished stage.

The NLI stage scores about 300,000 sentence pairs with DeBERTa-v3-large. That is about 20 minutes
on a CUDA GPU and many hours on Apple MPS. Without a local CUDA GPU, run the other stages
locally with --stages bertscore,sbert,bge,pubmedbert, run the NLI stage on Modal with
revision_ablation_nli_modal.py, which writes its stage file into the same --work-dir, and then
run this script once more to write the outputs.
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import revision_sota_metrics as sm  # noqa: E402

MODELS = ["gpt-oss-120b", "gpt-oss-20b", "qwen3-32b", "medgemma-4b"]
CELLS = ["norag", "k1", "k3", "k5", "embed_clinicalbert", "embed_pubmedbert",
         "prompt_minimal", "prompt_hallucination_guarded", "temp_0.1", "temp_0.5", "temp_0.7"]
METRICS = ["bert_f1_full", "bert_p_full", "bert_r_full", "sbert_full", "bge_large_full", "pubmedbert_full",
           "nli_entail_transcript", "nli_contra_transcript", "nli_supported_frac_transcript",
           "nli_entail_inputs", "nli_contra_inputs", "nli_supported_frac_inputs",
           "scispacy_entity_recall", "medcat_entity_recall", "summary_words"]
# The metrics that followed the composite clinician rating at the note level in
# within_model_and_residual_correlations.csv, before any adjustment.
TRACKING = ["bert_f1_full", "sbert_full", "bge_large_full", "pubmedbert_full", "scispacy_entity_recall"]


def load_items(repo, convs, transcripts):
    R = f"{repo}/rag_models/results/fareez"
    items, skipped = [], []
    for cell in ["production"] + CELLS:
        for m in MODELS:
            folder = f"{R}/fareez_summaries/{m}" if cell == "production" else f"{R}/ablations/{cell}/{m}"
            if not os.path.isdir(folder):
                continue
            for c in convs:
                p = f"{folder}/{c}.txt"
                if not os.path.exists(p):
                    skipped.append((cell, m, c, "no file"))
                    continue
                s = sm.load_summary(p)
                # A failed generation is stored either as an error message or as the placeholder
                # "[No summary generated]". Neither is a note, so neither is scored.
                if not s or s.startswith("Error generating summary") or s.strip().startswith("[No summary generated"):
                    skipped.append((cell, m, c, "failed generation"))
                    continue
                items.append(dict(cell=cell, conversation=c, model=m, summary=s, reference=transcripts[c]))
    return items, skipped


def stage(work, name, n, fn):
    """Run one metric stage, or read it back if this number of summaries was already scored."""
    path = f"{work}/{name}_{n}.csv"
    if os.path.exists(path):
        print(f"[{name}] read from the work directory")
        return pd.read_csv(path)
    t0 = time.time()
    df = fn()
    assert len(df) == n, (name, len(df), n)
    df.to_csv(path, index=False)
    print(f"[{name}] finished in {time.time() - t0:.0f}s")
    return df


def paired_rows(D, cell, model_label, models, metric, rng, B):
    prod = D[(D.cell == "production") & D.model.isin(models)].set_index(["model", "conversation"])[metric]
    abl = D[(D.cell == cell) & D.model.isin(models)].set_index(["model", "conversation"])[metric]
    both = pd.concat([prod.rename("prod"), abl.rename("cell")], axis=1).dropna()
    if len(both) < 10:
        return None
    both["delta"] = both["prod"] - both["cell"]
    # Resample conversations. With one model this is the ordinary paired bootstrap. With
    # several, the notes of a conversation move together.
    per_conv = both.groupby(level="conversation")["delta"].agg(["sum", "count"])
    sums, counts = per_conv["sum"].to_numpy(), per_conv["count"].to_numpy()
    idx = rng.integers(0, len(per_conv), size=(B, len(per_conv)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    d = both["delta"].to_numpy()
    try:
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = np.nan
    return dict(cell=cell, model=model_label, metric=metric, n=len(both),
                production_mean=both["prod"].mean(), cell_mean=both["cell"].mean(),
                mean_delta=d.mean(), ci_lo=lo, ci_hi=hi, ci_excludes_zero=bool(lo > 0 or hi < 0),
                wilcoxon_p=p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--work-dir", default=None, help="where finished stages are kept; default is a folder in the system temp directory")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N summaries, to time a run")
    ap.add_argument("--stages", default="bertscore,sbert,bge,pubmedbert,nli",
                    help="stages to compute in this run; the outputs are written once all five are in --work-dir")
    ap.add_argument("--resamples", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    repo = os.path.abspath(a.repo)
    R = f"{repo}/rag_models"
    out = f"{R}/results/fareez/ablations"
    work = a.work_dir or os.path.join(os.environ.get("TMPDIR", "/tmp"), "ablation_fulltext_stages")
    os.makedirs(work, exist_ok=True)
    pd.set_option("display.width", 250)

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}; torch {torch.__version__}")

    convs = [s["file_name"] for s in json.load(open(f"{R}/data/fareez_selected_40.json"))]
    transcripts = sm.load_transcripts(repo, convs)
    charts = sm.load_charts(repo, convs)
    items, skipped = load_items(repo, convs, transcripts)
    if a.limit:
        items = items[:a.limit]
    n = len(items)
    counts = pd.Series([it["cell"] for it in items]).value_counts()
    print(f"Loaded {n} summaries: " + ", ".join(f"{c} {counts.get(c, 0)}" for c in ["production"] + CELLS))
    for s in skipped:
        print("  not scored:", *s)

    base = pd.DataFrame([dict(cell=it["cell"], model=it["model"], conversation=it["conversation"],
                              summary_words=len(it["summary"].split())) for it in items])
    stages = {
        "bertscore": lambda: sm.compute_full_bertscore(items, device),
        "sbert": lambda: sm.compute_chunked_embeddings(
            items, "sentence-transformers/all-MiniLM-L6-v2", "sbert", device,
            win_words=180, stride_words=140, max_len=256, pooling="mean", log_trunc_limit=256),
        "bge": lambda: sm.compute_chunked_embeddings(
            items, "BAAI/bge-large-en-v1.5", "bge_large", device,
            win_words=320, stride_words=240, max_len=512, pooling="cls"),
        "pubmedbert": lambda: sm.compute_chunked_embeddings(
            items, "pritamdeka/S-PubMedBert-MS-MARCO", "pubmedbert", device,
            win_words=320, stride_words=240, max_len=512, pooling="mean"),
        "nli": lambda: sm.compute_nli_faithfulness(items, charts, device),
    }
    wanted = [x.strip() for x in a.stages.split(",") if x.strip()]
    unknown = [x for x in wanted if x not in stages]
    assert not unknown, f"unknown stages {unknown}; known: {list(stages)}"
    parts = [base]
    for name, fn in stages.items():
        if name in wanted or os.path.exists(f"{work}/{name}_{n}.csv"):
            parts.append(stage(work, name, n, fn))
    missing = [name for name in stages if not os.path.exists(f"{work}/{name}_{n}.csv")]
    if missing:
        print(f"\nStages not yet in {work}: {', '.join(missing)}. No outputs written.")
        return
    D = pd.concat(parts, axis=1)

    # Entity recall was computed earlier by the Modal entity evaluator. It is joined here so that
    # the one metric that still followed the ratings after adjustment is tested the same way.
    ent_abl = pd.read_csv(f"{out}/fareez_ablation_entity_metrics.csv")
    ent_prod = pd.read_csv(f"{R}/results/revision/fareez_automated_metrics.csv")
    ent_prod = ent_prod[ent_prod.model.isin(MODELS)].assign(cell="production")
    ent = pd.concat([ent_abl, ent_prod[ent_abl.columns]], ignore_index=True)
    D = D.merge(ent, on=["cell", "model", "conversation"], how="left")
    metrics = [m for m in METRICS if m in D.columns]

    # Check against the stored scores of the rated notes, which were computed in half precision
    # on a CUDA GPU. The production summaries here are the same texts.
    stored = pd.read_csv(f"{R}/results/revision/fareez_sota_metrics.csv")
    chk = D[D.cell == "production"].merge(stored, on=["conversation", "model"], suffixes=("", "_stored"))
    print(f"\nCheck against fareez_sota_metrics.csv on {len(chk)} production summaries "
          f"(largest absolute difference, Pearson r):")
    for m in metrics:
        if f"{m}_stored" in chk:
            diff = (chk[m] - chk[f"{m}_stored"]).abs().max()
            print(f"  {m:32s} {diff:.4f}  r={np.corrcoef(chk[m], chk[f'{m}_stored'])[0, 1]:.4f}")

    if not a.limit:
        D.to_csv(f"{out}/fareez_ablation_fulltext_metrics.csv", index=False, float_format="%.6f")
        D.groupby(["cell", "model"])[metrics].mean().round(4).to_csv(f"{out}/ablation_fulltext_means.csv")

    rng = np.random.default_rng(a.seed)
    rows = []
    for cell in CELLS:
        models = [m for m in MODELS if ((D.cell == cell) & (D.model == m)).any()]
        for metric in metrics:
            for m in models:
                rows.append(paired_rows(D, cell, m, [m], metric, rng, a.resamples))
            rows.append(paired_rows(D, cell, "all", models, metric, rng, a.resamples))
    C = pd.DataFrame([r for r in rows if r])
    if not a.limit:
        C.round(6).to_csv(f"{out}/ablation_fulltext_bootstrap_ci.csv", index=False)

    per_model = C[C.model != "all"]
    print(f"\n{'=' * 100}\nPRODUCTION MINUS CELL, PER MODEL: comparisons whose bootstrap interval excludes zero\n{'=' * 100}")
    tab = per_model.groupby(["cell", "metric"]).ci_excludes_zero.agg(["sum", "count"])
    tab["text"] = tab["sum"].astype(int).astype(str) + "/" + tab["count"].astype(str)
    print(tab["text"].unstack("metric").reindex(index=CELLS, columns=metrics).to_string())
    for label, ms in (("all metrics", metrics), ("metrics that followed the ratings", TRACKING),
                      ("note length", ["summary_words"])):
        sub = per_model[per_model.metric.isin(ms)]
        print(f"{label}: {int(sub.ci_excludes_zero.sum())} of {len(sub)} per-model comparisons exclude zero")

    print(f"\n{'=' * 100}\nPRODUCTION MINUS CELL, MODELS POOLED (conversations resampled)\n"
          f"A positive delta means the production pipeline scores higher than the cell.\n{'=' * 100}")
    pooled = C[C.model == "all"]
    for cell in CELLS:
        sub = pooled[pooled.cell == cell].set_index("metric").reindex(metrics).dropna(subset=["n"])
        ns = sorted({int(v) for v in sub.n})
        note = "" if len(ns) == 1 else (f"; n={ns[0]} for " + ", ".join(m for m, r in sub.iterrows() if int(r.n) == ns[0])
                                        + ", which have no MedGemma 4B rows in this cell")
        print(f"\n{cell} (n={ns[-1]} paired summaries{note})")
        for m, r in sub.iterrows():
            mark = "*" if r.ci_excludes_zero else " "
            print(f"  {mark} {m:32s} production {r.production_mean:9.4f}  cell {r.cell_mean:9.4f}  "
                  f"delta {r.mean_delta:+9.4f} [{r.ci_lo:+9.4f}, {r.ci_hi:+9.4f}]  Wilcoxon p={r.wilcoxon_p:.4f}")

    if not a.limit:
        print(f"\nSaved fareez_ablation_fulltext_metrics.csv ({len(D)} rows), ablation_fulltext_means.csv and "
              f"ablation_fulltext_bootstrap_ci.csv ({len(C)} rows) in rag_models/results/fareez/ablations/")


if __name__ == "__main__":
    main()
