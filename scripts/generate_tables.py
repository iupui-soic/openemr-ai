"""
Generate all paper tables from saved experiment results.
Run after completing Parts 1-3 of the experiment improvement plan.

Usage:
    python scripts/generate_tables.py
"""
import pandas as pd
from pathlib import Path


def table1_asr():
    """Table 1: ASR model WER (%) across all 4 datasets."""
    print("\n" + "=" * 110)
    print("TABLE 1: ASR Model Word Error Rate (%)")
    print("=" * 110)

    wer_dir = Path("openemr_whisper_wer")

    # Collect results from all datasets
    # Institutional and Kaggle only. The PriMock57 and Fareez values of the README come from
    # scripts/revision_asr_fareez_wer.py and scripts/revision_asr_normalized_wer.py, which remove
    # the Fareez speaker labels and leave out the two unreadable references. The stored `wer`
    # column of the Fareez files was computed before that correction, so it is not averaged here.
    dataset_patterns = {
        "Institutional": "results/institutional-*.csv",
        "Kaggle": "results/kaggle-*.csv",
    }

    results = {}
    for ds_name, pattern in dataset_patterns.items():
        for csv_file in sorted(wer_dir.glob(pattern)):
            df = pd.read_csv(csv_file)
            if "wer" not in df.columns:
                continue
            # Extract model name from filename (strip redundant "results-" prefix if present)
            stem = csv_file.stem
            parts = stem.split("-", 1)
            model = parts[1] if len(parts) > 1 else stem
            if model.startswith("results-"):
                model = model[len("results-"):]
            # Exclude error rows (WER=1.0 from failed transcriptions)
            valid = df[~df["error"].notna()] if "error" in df.columns else df
            if len(valid) == 0:
                continue
            avg_wer = valid["wer"].mean() * 100
            n_ok = len(valid)
            n_total = len(df)

            if model not in results:
                results[model] = {}
            results[model][ds_name] = avg_wer
            if "wer_norm" in valid.columns:
                results[model][f"{ds_name} norm."] = valid["wer_norm"].mean() * 100
            results[model][f"{ds_name}_n"] = f"{n_ok}/{n_total}"

    if not results:
        print("  No ASR results found. Run Part 1 first.")
        return

    # Each dataset is followed by its normalized WER (Whisper English text normalizer).
    datasets = [c for ds in dataset_patterns for c in (ds, f"{ds} norm.")]
    header = f"{'Model':<25}"
    for ds in datasets:
        header += f"  {ds:<20}"
    print(header)
    print("-" * 110)

    for model in sorted(results.keys()):
        row = f"{model:<25}"
        for ds in datasets:
            val = results[model].get(ds)
            if val is not None:
                row += f"  {val:>6.2f}{'':>14}"
            else:
                row += f"  {'--':>6}{'':>14}"
        print(row)


def table2_rag():
    """Table 2: RAG summarization -- delegates to aggregated results."""
    rag_dir = Path("rag_models/results")
    agg_file = rag_dir / "aggregated_results.csv"

    if agg_file.exists():
        print("\n" + "=" * 110)
        print("TABLE 2: RAG Summarization (mean +/- SD across 3 runs)")
        print("=" * 110)
        df = pd.read_csv(agg_file, index_col=0)
        print(df.to_string())
    else:
        print("\n  TABLE 2: Run aggregate_results.py first")
        print(f"    cd rag_models && python evaluation/aggregate_results.py")


def table3_elm():
    """Table 3: ELM validation results across all models (41-case multi-trial summary)."""
    print("\n" + "=" * 110)
    print("TABLE 3: ELM JSON Validation Results (41 test cases: 16 valid + 25 invalid, 5 trials)")
    print("=" * 110)

    summary_csv = Path("cdr_elmjson_validator/results/multi_trial/multi_trial_summary.csv")
    if not summary_csv.exists():
        print("  No 41-case multi-trial summary found.")
        return

    df = pd.read_csv(summary_csv).sort_values("mean_accuracy", ascending=False)
    header = f"{'Model':<25} {'Mean Acc':<12} {'SD':<8} {'Min-Max':<16} {'Trials':<8}"
    print(header)
    print("-" * 75)
    for r in df.itertuples(index=False):
        print(f"{r.model:<25} {r.mean_accuracy*100:>6.1f}%{'':>4} {r.std_accuracy*100:>5.1f}%{'':>2} "
              f"{r.min_accuracy*100:>5.1f}-{r.max_accuracy*100:<5.1f}%{'':>3} {int(r.n_trials):<8}")


if __name__ == "__main__":
    table1_asr()
    table2_rag()
    table3_elm()
