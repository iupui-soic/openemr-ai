# ELM JSON Validation

Code and results for the CQL-CDS study: whether an LLM can tell if an ELM JSON rule correctly implements a clinical practice guideline. The result tables and findings are in the [main README](../README.md#cql-cds-elm-json-validation-clinical-decision-support-validation). The benchmark cases, error injection, metrics, limitations and the multi-trial reproduction commands are in [`test_data/BENCHMARK.md`](test_data/BENCHMARK.md).

## Running

```bash
cd cdr_elmjson_validator

# List available models and experiment modes
python run_validation.py --list-models

# Run a single model
python run_validation.py --model qwen3-32b --output results/results-qwen3-32b.csv

# Ablation mode (no CPG, no simplification, neither)
python run_validation.py --model gpt-oss-20b --ablation-mode no_cpg
python run_ablation.py --model gpt-oss-20b

# Prompt mode (cot, few-shot, structured, minimal)
python run_validation.py --model gpt-oss-20b --prompt-mode few-shot

# Prompt strategies on the 41-case benchmark (6 models x 5 strategies)
GROQ_API_KEY=your_key python run_prompt_experiments_41.py
python analyze_prompt_41.py

# Statistics on the 41 cases from the stored results: parser re-score, Wilson intervals, McNemar tests
python analyze_elm_41.py

# Older statistical analysis (31-case version)
python analyze_elm_results.py

# Groq API directly, without Modal
GROQ_API_KEY=your_key python run_experiments_direct.py --model gpt-oss-20b
```

## Files

| File | Purpose |
|---|---|
| `modal_app.py` | Modal and Groq inference with `ablation_mode` and `prompt_mode` |
| `run_validation.py` | CLI runner (`--ablation-mode`, `--prompt-mode`) |
| `elm_simplifier.py` | ELM JSON to simplified format |
| `run_multi_trial.py`, `run_new_models_multi_trial.py` | 5 trials at T=0.1 for the Groq models, and for the OpenRouter, OpenAI, Gemma 4 and local models. `--local-weights` runs a model from its Hugging Face weights, and `--first-trial` lets two processes share one model's trials |
| `modal_small_models.py` | Runs `run_new_models_multi_trial.py --local-weights` for one model on a Modal L40S and brings the trial files back (used for Gemma 3 4B) |
| `run_ablation_multi_trial.py`, `run_new_ablation_multi_trial.py` | The 4-condition ablation, 5 trials, for the same two groups |
| `run_ablation.py`, `run_experiments_direct.py`, `run_all_expanded.py` | Single-run ablation, direct Groq runner, all models on the expanded benchmark |
| `run_prompt_experiments_41.py`, `analyze_prompt_41.py` | Prompt strategies on 41 cases and their summary. `--models`, `--modes` and `--output-dir` select what is run. Each row keeps the raw answer, the stop reason and the length of the reasoning text |
| `modal_groq_prompts.py` | Runs the Groq runners on Modal, where the Groq key is a secret, and brings the files back: the prompt study, the five trials (`--runner multi_trial`) and the ablation (`--runner ablation`). Used for the GPT-OSS rerun and for Qwen3.8 27B |
| `elm_llm.py` | The model ids, request settings and the one chat call that `run_multi_trial.py`, `run_ablation_multi_trial.py` and `run_prompt_experiments_41.py` share, for Groq and for Amazon Bedrock (Kimi K3.1 Pro, Amazon Ergo 1.0, which need AWS credentials and run locally). A failed call is retried for about six minutes |
| `repair_error_rows.py` | Asks again for the rows of a result file whose call failed at the provider (source "error"), so that a rate limit is not scored as a wrong answer |
| `rescore_from_raw.py` | Parses every stored raw answer again with the current `parse_response` and rewrites the verdict columns where they differ. Reports only, unless `--write` is given |
| `run_prompt_experiments.py` | Earlier prompt runner (31 cases, through Modal) |
| `modal_gemma_gguf.py`, `run_gemma_gguf.py`, `modal_gemma_nf4.py`, `run_gemma_nf4_modal.py`, `run_small_models_local.py` | Gemma 4 runners (GGUF and NF4) and the local small-model runner |
| `create_expanded_cases.py`, `create_semantic_cases.py` | Scripts that generated the 6 parametric variants and the 8 semantic error cases |
| `analyze_elm_41.py` | 41-case statistics from the stored trial files: re-score of rows the old parser read wrongly, per-model metrics with both F1 definitions for the current and the superseded runs, Wilson intervals, exact McNemar tests |
| `analyze_elm_results.py` | Older analysis of the 31-case version: Wilson intervals, McNemar and Fisher tests, heatmap |
| `generate_figure3_heatmap.py` | Per-case heatmap |
| `test_data/` | 41 ELM JSON files, CPG markdown, `ground_truth.json`, `BENCHMARK.md` |
| `notebooks/` | Four pre-rendered notebooks: results, error analysis, ablation, prompt strategies |

## Results folders

| Folder | Contents |
|---|---|
| `results/multi_trial/` | 19 models x 5 trials x 41 cases, with `multi_trial_summary.csv` and `per_case_stability.csv` (the four Groq models). The files of the eight models of 4B and below are from the rerun of 2026-12-06 and hold the raw answer, the prompt length and whether the answer had a verdict |
| `results/ablation_multi_trial/` | 11 models x 4 conditions x 5 trials x 41 cases |
| `results/prompts/` | 6 models x 5 strategies on 41 cases, single runs (`_31cases_backup/` holds the original 31-case run). Every file is from 2026-12-06 and holds the raw answers (Qwen3-32B from its open weights, see `--local-weights`). The Llama 3.3 70B files were removed because the model could not be run again |
| `results/analysis/` | Statistical outputs and the Figure 3 heatmap, which shows the majority vote of five trials per case and was redrawn on 2026-12-06 from the rerun files |
| `results/results-*.csv`, `results/ablation/` | Single-run results from the 31-case version |

`results/analysis/` holds two generations of statistics. The files ending in `_41.csv` are written by `analyze_elm_41.py` from the 41-case trial files and are the ones the main README uses. The other files (`elm_accuracy_wilson_ci.csv`, `elm_mcnemar_pairwise.csv`, `elm_fisher_group.json` and the rest) were computed on 2026-04-05 on the 31-case version of the benchmark, before Gemma 4, Qwen3.5 35B A3B and GPT-5.4-mini were added. The Fisher test among them pools model-by-case cells as independent trials and is not used.

The main-table and ablation runs of the eight larger models that predate 2026-12-06 were scored with an earlier response parser, and their raw answers were not saved. The eight models of 4B and below and the whole prompt study were run again with the raw answers saved, and Qwen3.8 27B, Kimi K3.1 Pro and Amazon Ergo 1.0 were added on that date. `rescore_from_raw.py` re-reads every saved answer with the current parser. `test_data/BENCHMARK.md` (limitations 5 to 10) describes what that affects, the constructs the simplifier does not carry over, and the difference in how raw JSON was prepared for the ablation.

Result files that a rerun replaced (the first runs of the eight models of 4B and below, and the first GPT-OSS, Llama 3.3 70B and Qwen3-32B prompt files) are not kept in the tree. They are in the git history: commit `d2583b2` is the last that holds the first three sets, and `328e657` the Qwen3-32B files.
