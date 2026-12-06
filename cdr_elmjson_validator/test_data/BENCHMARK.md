# ELM Validation Benchmark

## Overview

This benchmark evaluates whether LLMs can verify that clinical decision support
(CDS) implementations in HL7 ELM JSON format correctly match their corresponding
Clinical Practice Guidelines (CPGs).

- **41 test cases** (16 valid, 25 invalid)
- **16 clinical domains** spanning USPSTF preventive screening plus ATS/ERS IPF
- Each test case pairs an ELM JSON file with a CPG reference document
- Ground truth labels in `ground_truth.json`
- Class distribution: 39.0% valid (16/41) / 61.0% invalid (25/41)
- Invalid cases split: **13 parametric errors** + **12 semantic logic errors**
  across 4 categories

## Test Case Construction

### Valid Cases (16)

Each valid ELM file was sourced from real CDS implementations (OpenEMR or
CDS Connect repositories) that correctly implement clinical screening
recommendations. The CPG markdown documents were extracted from the
corresponding USPSTF statements or (for IPF) the ATS/ERS/JRS/ALAT 2022 guideline.

**Clinical domains covered:**

- Cancer screening: breast, cervical, colon (OpenEMR), lung, prostate
- Infectious disease: chlamydia
- Cardiovascular: AAA
- Mental health: depression
- Substance use: alcohol, tobacco
- Musculoskeletal: osteoporosis
- Fall risk: falls prevention
- Weight: adult weight screening and follow-up
- Multi-library CQL: USPSTF statin shared logic, condition/medication count
- Pulmonary: idiopathic pulmonary fibrosis (IPF)

### Invalid Cases (25)

Invalid cases comprise two error categories that test distinct capabilities:

#### Parametric Errors (13 cases)

Constructed by modifying numeric values in correct ELM implementations to
create realistic but clinically meaningful discrepancies. This reflects the
most common real-world error mode when transcribing CPGs into CQL, as logical
nesting errors and syntax violations are typically caught by the CQL-to-ELM
compiler itself.

| Invalid Case | Error Type | Specific Mismatch |
|---|---|---|
| Hypertension-Screening | Age + time | Age >= 25 (should be 18); 6-month lookback (should be 1 year) |
| Statin-Therapy-for-CVD-Prevention | Age | Upper age 80 (should be 85) |
| Type-2-Diabetes-Diagnosis | Value | HbA1c >= 9.0% (should be >= 6.5%) |
| Colorectal-Cancer-Average-Risk | Age + time | Age >= 60 (should be 45); 2-year lookback (should be 1 year) |
| Anxiety-Screening | Time | 6-month lookback (should be 1 year) |
| HIV-Screening | Age | Age >= 30 (should be 15-65) |
| Prediabetes-Obesity-Screening | Value + time | BMI >= 35 (should be 25); 1-year lookback (should be 3 years) |
| Cervical-Cancer-Screening-WrongAge | Age | Age >= 30 (should be 21) |
| Falls-Prevention-WrongAge | Age | Age >= 75 (should be 65) |
| Alcohol-Misuse-WrongAge | Age | Age >= 25 (should be 18) |
| AAA-Screening-WrongAge | Age | Age >= 55 (should be 65) |
| Depression-Screening-WrongLookback | Time | 3-month lookback (should be 1 year) |
| Osteoporosis-WrongLookback | Time | 6-month lookback (should be 2 years) |

#### Semantic Logic Errors (12 cases, 4 categories)

Structural/logical modifications that compile correctly but implement the
wrong clinical logic. These test whether models can detect errors beyond
simple numeric mismatches, requiring understanding of Boolean operator
semantics, expression tree structure, and value set references.

**Category 1: Missing condition** — expression branch deleted from an AND chain

| Invalid Case | Specific Mismatch |
|---|---|
| AAA-Missing-SexRestriction | Male-sex restriction removed (female patients falsely qualify) |
| Depression-Missing-BipolarExclusion | NOT(bipolar diagnosis) exclusion removed |
| Tobacco-Missing-Exclusion | Prior-screening lookback removed entirely |
| Lung-Cancer-Missing-SubPopulation | Upper age limit removed (>=50 with no cap) |

**Category 2: Inverted logic** — NOT operator added or removed

| Invalid Case | Specific Mismatch |
|---|---|
| Colon-Cancer-Inverted-Procedure | Count==0 changed to Count>0 (screens patients who ALREADY had colonoscopy) |
| Falls-Inverted-Assessment | NOT removed from NOT(HasRecentAssessment) |
| IPF-Screening-WrongCT | Not-exists changed to exists for Connective Tissue Disorder exclusion |

**Category 3: Wrong nesting** — Boolean operators restructured

| Invalid Case | Specific Mismatch |
|---|---|
| Breast-Cancer-WrongOperator | AND changed to OR in inclusion criteria (female OR age>=40) |
| Depression-WrongNesting | NOT(A) AND NOT(B) changed to NOT(A AND B) (De Morgan's law violation) |
| IPF-WrongExclusionNesting | OR changed to AND in exclusion criteria (both CTD and amiodarone required to exclude) |

**Category 4: Swapped reference** — value set OID points to wrong clinical concept

| Invalid Case | Specific Mismatch |
|---|---|
| Falls-SwappedValueSet | Fall Risk Assessment VS replaced with Adult Depression Screening VS |
| Alcohol-SwappedValueSet | Alcohol Use Screening VS replaced with Tobacco Use Screening VS |

### Error Injection Methodology

- **Parametric errors**: Only numeric values modified (ages, time intervals,
  clinical thresholds). Each modification creates a clinically meaningful
  difference. Logical structure and expression nesting preserved.
- **Semantic errors**: Expression tree structure modified (Boolean operators
  swapped, expression branches deleted, NOT operators added/removed, value
  set OIDs replaced). These are valid ELM that the CQL compiler accepts but
  that implement incorrect clinical logic.
- Each invalid case uses the **same CPG file** as its source valid case —
  the error is in the ELM implementation, not the CPG reference.
- Parametric cases were generated via `create_expanded_cases.py` and verified
  manually.
- Semantic cases were generated via `create_semantic_cases.py` and verified
  manually. IPF-Screening-WrongCT was authored directly against the ATS/ERS
  guideline source.

### Class Distribution

- 39.0% positive (valid: 16/41) / 61.0% negative (invalid: 25/41)
- A naive "always valid" classifier achieves 39.0% accuracy
- A naive "always invalid" classifier achieves 61.0% accuracy
- Frontier models must substantially exceed both baselines to demonstrate
  genuine validation capability with balanced sensitivity and specificity

## File Structure

```
test_data/
├── ground_truth.json              # Labels, CPG mappings, expected errors (41 cases)
├── BENCHMARK.md                   # This file
├── AAA-Screening.json             # Valid ELM files (16)
├── AAA-Screening_CPG.md           # Corresponding CPG documents
├── AAA-Screening-WrongAge.json    # Parametric variant (reuses same CPG)
├── AAA-Missing-SexRestriction.json # Semantic variant (reuses same CPG)
├── Breast-Cancer-WrongOperator.json # Semantic logic error
├── IPF-Screening.json             # IPF valid case
├── IPF-Screening-WrongCT.json     # IPF semantic error
├── IPF-Screening_CPG.md           # IPF CPG from ATS/ERS guideline
├── ...
└── Alcohol-SwappedValueSet.json
```

## Ground Truth Schema

`ground_truth.json` contains:

```json
{
  "test_cases": {
    "<filename>.json": {
      "valid": true/false,
      "cpg_file": "<cpg_filename>.md",
      "expected_errors": ["keyword1", "keyword2"],
      "expected_warnings": [],
      "notes": "Description of what this case tests"
    }
  }
}
```

- `valid`: Whether the ELM correctly implements the CPG
- `cpg_file`: Reference CPG document for comparison
- `expected_errors`: Keywords that should appear in error explanations
  (for invalid cases). Used for error_match scoring.
- `notes`: Human-readable description. For semantic errors, includes
  the substring "semantic" for programmatic categorization.

## Evaluation Protocol

1. **Input**: ELM JSON is processed by the two-phase ELM Simplifier:
   - Phase 1: Extract age thresholds, time intervals, value set references
     as structured key-value pairs
   - Phase 2: Translate the full expression tree into human-readable logic
     summary preserving AND/OR/NOT operators, expression references, IsNull,
     Equivalent, In, temporal operators, and Query structure
   (implemented in `elm_simplifier.py::compare_format`)
2. **Prompt**: Simplified ELM + CPG presented to model with structured
   output instructions (VALID: YES/NO, ERRORS: list)
3. **Parsing**: Response parsed for VALID/ERRORS fields (supports both
   bare responses and responses wrapped in `<think>...</think>` tags)
4. **Scoring**: Binary accuracy (correct valid/invalid prediction) plus
   per-category disaggregation (parametric, semantic, valid)

### Metrics

| Metric | Definition |
|---|---|
| Accuracy | (TP + TN) / N |
| Sensitivity | TP / (TP + FN) — correctly identifies valid ELM |
| Specificity | TN / (TN + FP) — correctly identifies invalid ELM |
| F1 | 2·TP / (2·TP + FP + FN) |
| F1 (invalid as positive) | 2·TN / (2·TN + FP + FN). Reported next to F1, because a model that answers "valid" every time scores 0.56 on F1 and 0.00 here |
| Parametric accuracy | Correct / 13 parametric cases |
| Semantic accuracy | Correct / 12 semantic cases |
| Valid accuracy | Correct / 16 valid cases |

### Statistical Tests

| Test | Purpose |
|---|---|
| Wilson interval | 95% interval on a model's majority-vote accuracy over the 41 cases |
| McNemar's exact test | Paired comparison of two models, or of two conditions of one model, on the majority vote per case (Holm adjusted) |
| Multi-trial variance | Mean ± SD over 5 independent trials at T=0.1 |

The case is the unit of analysis. `analyze_elm_41.py` computes these tests from the
stored trial files and writes them to `results/analysis/*_41.csv`. An earlier
Fisher test compared groups of models by pooling every model-by-case cell as an
independent trial (for example 7 x 41 against 4 x 41). The cells are not
independent, because the same 41 cases are used for every model, so that test is
no longer used.

## Models Evaluated

### Open-Weight Frontier (8 models)

| Model | Params / Active | Infrastructure |
|---|---|---|
| Gemma 4 31B | 31B dense | Modal A100-80GB, llama.cpp, Unsloth GGUF Q4_K_M |
| Gemma 4 26B A4B | 26B / 4B active MoE | Modal A100-80GB, llama.cpp, Unsloth GGUF Q4_K_M |
| Qwen3 32B | 32B dense | Groq API |
| GPT-OSS 120B | 120B / 5.1B active MoE | Groq API |
| Qwen3.5 35B A3B | 35B / 3B active MoE | OpenRouter API |
| Llama 3.3 70B | 70B dense | Groq API |
| GPT-OSS 20B | 20B / 3.6B active MoE | Groq API |
| Qwen3.8 27B | 27B | Groq API, reasoning effort medium (added 2026-12-06) |

### Hosted Reference Models (3 models)

| Model | Infrastructure |
|---|---|
| GPT-5.4 mini | OpenAI API (reasoning_effort=low) |
| Kimi K3.1 Pro | Amazon Bedrock, no temperature setting, always reasons, 32,768-token output limit (added 2026-12-06) |
| Amazon Ergo 1.0 | Amazon Bedrock, same settings (added 2026-12-06) |

### Mid-Range (4 models, 3.8–4B)

| Model | Infrastructure |
|---|---|
| MedGemma 1.5 4B | Local RTX 6000 Ada (bfloat16) |
| Phi-3 Mini | Local RTX 6000 Ada |
| Gemma 3 4B | Modal L40S (bfloat16, from the weights). First run: OpenRouter API |
| MedGemma 4B | Local RTX 6000 Ada (bfloat16) |

### Small (4 models, 1–3B)

| Model | Infrastructure |
|---|---|
| Llama-3.2-1B | Local RTX 6000 Ada |
| Qwen-2.5-3B | Local RTX 6000 Ada |
| Llama-3.2-3B | Local RTX 6000 Ada |
| Qwen-2.5-1.5B | Local RTX 6000 Ada |

## Ablation Study Design

Four conditions tested across 8 frontier-class models (7 open-weight + 1
proprietary reference) with 5 trials per condition per model at temperature 0.1:

| Condition | ELM Input | CPG Reference |
|---|---|---|
| Full (baseline) | Simplified (both phases) | Yes |
| No CPG | Simplified (both phases) | No |
| No Simplification | Raw ELM JSON | Yes |
| Neither | Raw ELM JSON | No |

Results in `results/ablation_multi_trial/`.

The raw ELM JSON was not prepared the same way for every model. The six API
models received the full JSON. The two Gemma 4 models were run after
`build_prompt` began to shorten raw JSON with `truncate_elm_json` (24,000
characters), which reduces some definitions to a name in four of the 41 files.
The two No Simplification rows are therefore not strictly comparable between the
Gemma 4 models and the others. `truncate_elm_json` also does not hold its output
to the character budget, and at the 6,000-character setting it reduces every
definition of the USPSTF statin and the three IPF files to a name, so the API
cells of these two conditions would not be reproduced by the current code.

## Limitations

1. **Sample size and clustering**: 41 cases do not rank the eleven larger
   models. Exact McNemar tests on the majority vote separate none of the 55
   pairs (smallest P = .22). The cases are also not independent: they come
   from 23 guidelines, and 18 of the 25 invalid cases are edited copies of 11
   valid cases. No interval or test here corrects for that.
2. **Error type coverage**: 13 parametric + 12 semantic errors across 4
   semantic categories (missing condition, inverted logic, wrong nesting,
   swapped reference). Does not exhaustively test terminology binding
   errors or complex multi-library interactions.
3. **Clinical domain**: Primarily USPSTF preventive screening plus IPF;
   other CDS domains (treatment protocols, drug-drug interactions,
   dosing logic) may show different performance characteristics.
4. **Deterministic simplification**: The ELM Simplifier's two-phase
   extraction is comprehensive for standard HL7 ELM constructs but may
   miss clinical logic expressed through unusual or custom ELM extensions.

5. **Response parser**: the parser used for the first runs scored a
   "VALID: YES" answer as invalid when the ERRORS field was anything other
   than the literal "none" (for example "**None**" or "None<unused95>VALID:
   YES"), and read an answer with no "VALID:" line as valid. It affected 54 of
   the 205 MedGemma 1.5 4B rows and nine chain-of-thought rows of the prompt
   study, and no row of the eight larger models in the main table or the
   ablation. `parse_response` is corrected and `analyze_elm_41.py` re-scores
   the stored rows. The runners now save the raw answer.
   The eight models of 4B and below were run again on 2026-12-06 with the
   corrected parser and the raw answer saved, so their rows no longer depend
   on the re-score. MedGemma 4B and Qwen-2.5-3B answer "VALID: YES, ERRORS:
   None" to all 205 prompts, so their 39.0% is the always-valid baseline.
   Llama-3.2-1B gives a free-text report with no "VALID:" line in 58 of 205
   answers. Those are scored as wrong on every case, where the first run
   scored them as valid (41.5% then, 36.1% now). MedGemma 1.5 4B was 70.2% as
   first scored, 66.3% after the re-score and is 64.9% in the rerun. The
   first runs are in the git history (commit `d2583b2`), not in the tree.
   The two GPT-OSS models of the prompt study were also run again on
   2026-12-06 (`modal_groq_prompts.py`). Their first runs scored 39.0% under
   the minimal and structured prompts, with every answer read as valid. In the
   rerun those cells are 75.6% to 82.9%: under these prompts the models write
   "**VALID:** NO" or a list item "- **VALID:** **NO**", which the first
   parser could not read and scored as valid. The list-item form was added to
   `parse_response` on 2026-12-06, and `rescore_from_raw.py` applied it to
   every stored raw answer (29 verdicts: 20 in the GPT-OSS prompt files and 9
   for Llama-3.2-1B). The first prompt files are in the git history
   (commit `d2583b2`).
   Under the standard and few-shot prompts all 162 answers of the rerun that
   are not empty start the verdict line with a plain "VALID:", the form the
   first parser could read, so the artifact does not reach the GPT-OSS rows of
   the main table.
   A third fault was found on 2026-12-06 in the saved answers: after
   "VALID: YES, ERRORS: None" a model often adds an explanation in bullets,
   and the parser read those bullets as a list of errors and scored the
   answer invalid. "ERRORS: None" now ends the error list. `rescore_from_raw.py`
   applied this to every stored raw answer and changed 67 verdicts: 17 in the
   Qwen3-32B prompt files, 37 for Qwen3.8 27B (26 in its ablation files and 11
   in its prompt files, none in its main-table files), 10 for Llama-3.2-1B, 2
   in the GPT-OSS 120B minimal cell and 1 for Phi-3 Mini.
   The Qwen3-32B column of the prompt study was run again on 2026-12-06 from
   the open weights (bfloat16, two RTX 6000 Ada, `--local-weights`), because
   Groq no longer serves the model. Its first run scored 43.9% under the
   structured prompt, 70.7% under minimal and 75.6% under chain-of-thought.
   With the answers saved and read correctly all five prompts score 87.8% or
   90.2%. The Llama 3.3 70B column was removed from the prompt study: Groq no
   longer serves the model, it does not fit the local GPUs at full precision,
   and its low cells showed the same pattern.
   Raw answers are still missing for the main-table and ablation runs of the
   eight larger models that were run before 2026-12-06. Of the 615 main-table
   answers of the three models added on that date (Qwen3.8 27B, Kimi K3.1 Pro,
   Amazon Ergo 1.0), which are all saved, the three parser faults change none.
   A call that fails at the provider is stored with source "error", and
   `repair_error_rows.py` asks again for those rows only (one Qwen3.8 27B row).
6. **Simplifier omissions**: the simplifier does not carry over `With`
   relationship clauses, `sort` clauses or `Concatenate` expressions, and it
   lists every quantity, including laboratory thresholds such as 190 mg/dL,
   under "Time Intervals (Lookback Periods)". This produces some rejections
   of valid rules under the full pipeline. `Condition_and_Medication_Count`
   is rejected in 18 of 40 larger-model trials with the simplifier and 5 of
   40 without it.
7. **Three valid labels are contested by the models**: the eleven larger
   models reject `Lung-Cancer-Screening.json` in 52 of 55 trials, the USPSTF
   statin shared-logic library in 52 of 55 and `Depression_screening.json`
   in 27 of 55. In each, the guideline's inclusion text states a criterion
   that the ELM does not implement (pack-years and years since quitting, a
   10-year risk threshold, a qualifying encounter). For the lung cancer and
   depression cases the guideline file's own decision-logic block omits the
   same criterion and matches the ELM. These three files account for 131 of
   the 276 false negatives of the eleven larger models. The labels are
   unchanged.
8. **Prompt exemplars and guideline text**: the two few-shot exemplars are
   test cases (`Falls-Prevention-Screening` and `Hypertension-Screening`).
   All four models already classified both correctly under the standard
   prompt. `Osteoporosis-Screening_CPG.md` holds an HTML comment that
   describes what the ELM checks, and it is sent to the model with the
   guideline.
9. **Decoding**: the Groq, OpenRouter and local models ran at temperature
   0.1. The local models of 4B and below also ran with top-p 0.95 and no
   fixed seed. The two Gemma 4 GGUF models ran at temperature 0.1 and top-p
   0.95 with no fixed seed. GPT-5.4 mini was called with no temperature
   setting. Qwen3.8 27B ran at Groq at temperature 0.1 with reasoning effort
   "medium" (it does not reason there unless asked to), and 19 of its 1,230
   answers were cut at the limit of 4,096 tokens. Kimi K3.1 Pro and Amazon
   Ergo 1.0 ran through Amazon Bedrock with no temperature (the field is
   refused), always reason, and had a limit of 32,768 output tokens, so their
   five trials differ only by the provider's own sampling.
10. **Prompt length for the local models**: the first runs of the models of
   4B and below cut every prompt at 4,096 tokens, from the end. One prompt is
   longer (the USPSTF statin shared-logic library, 4,110 to 5,428 tokens by
   tokenizer), so those models did not see its answer format, and continued
   the rule text in place of answering. The old parser read that as "valid",
   which is the label. The rerun of 2026-12-06 sends the whole prompt, and
   Llama-3.2-3B, both MedGemma models, Qwen-2.5-3B and Gemma 3 4B call the
   rule valid in all five trials, Qwen-2.5-1.5B calls it invalid in all five,
   and Llama-3.2-1B gives no verdict in four. Phi-3 Mini has a context of
   4,096 tokens, so its prompt is still cut, and its five answers to this
   case have no verdict and are scored as wrong. Each row of the rerun
   records the prompt length and whether it was cut.

## Reproducibility

All frontier, proprietary, and mid-range model results are means over
**5 independent trials** to quantify stochastic variance (temperature 0.1, except GPT-5.4 mini, see limitation 9).
Multi-trial protocol (see `run_multi_trial.py` and `run_new_models_multi_trial.py`)
was applied uniformly across all 16 open-weight models and the three hosted
reference models (GPT-5.4 mini, Kimi K3.1 Pro and Amazon Ergo 1.0, see limitation 9 for
the ones that take no temperature).

Scripts:

- `run_multi_trial.py`: 5-trial multi-trial for the Groq-hosted frontier
  models (GPT-OSS 20B/120B, Llama 3.3 70B, Qwen3-32B, Qwen3.8 27B) and the two
  Bedrock models (Kimi K3.1 Pro, Amazon Ergo 1.0). `elm_llm.py` holds the model
  ids and request settings that the three runners share
- `run_ablation_multi_trial.py`: 4-condition × 5-trial ablation for the
  same models
- `run_new_models_multi_trial.py`: 5-trial multi-trial for Gemma 4 models,
  Qwen3.5, GPT-5.4 mini, MedGemma, and local small models
- `run_new_ablation_multi_trial.py`: 4-condition × 5-trial ablation for
  Gemma 4, Qwen3.5, and GPT-5.4 mini
- `create_expanded_cases.py`: regenerate parametric error cases
- `create_semantic_cases.py`: regenerate semantic error cases (categories
  1-4 excluding the original 3 and IPF-WrongCT)

Raw per-trial CSVs and summaries:

- `results/multi_trial/`: multi-trial results for all models
- `results/ablation_multi_trial/`: ablation results for 8 models
- `results/multi_trial/multi_trial_summary.csv`: aggregate statistics
- `results/multi_trial/per_case_stability.csv`: per-case stability across trials

## Reproducing Results

```bash
# Multi-trial for Groq frontier models (5 trials x 4 models x 41 cases)
GROQ_API_KEY=xxx python run_multi_trial.py

# Ablation for Groq frontier models (5 trials x 4 cond x 4 models x 41 cases)
GROQ_API_KEY=xxx python run_ablation_multi_trial.py

# Multi-trial for Gemma 4, Qwen3.5, GPT-5.4 mini, mid-range, small
HF_TOKEN=xxx OPENROUTER_API_KEY=xxx OPENAI_API_KEY=xxx \
    python run_new_models_multi_trial.py --model gemma-4-26b-a4b
#   ...repeat --model for each model, or omit --model to run all

# The models of 4B and below, from their weights on a local GPU
HF_TOKEN=xxx python run_new_models_multi_trial.py --model medgemma-1.5-4b
# Gemma 3 4B from its weights on a Modal GPU, with the same runner
modal run modal_small_models.py --model gemma-3-4b --out-dir results/multi_trial

# Ablation for new frontier models
HF_TOKEN=xxx OPENROUTER_API_KEY=xxx OPENAI_API_KEY=xxx \
    python run_new_ablation_multi_trial.py --model gemma-4-26b-a4b
```

## Analysis Notebooks

Pre-rendered Jupyter notebooks with all analysis outputs:

| Notebook | Contents |
|---|---|
| [`01_elm_validation_results.ipynb`](../notebooks/01_elm_validation_results.ipynb) | Main results across 16 models with per-category disaggregation, Fisher test, McNemar pairwise. The Fisher test is superseded by `analyze_elm_41.py` (see Statistical Tests) |
| [`02_error_analysis.ipynb`](../notebooks/02_error_analysis.ipynb) | Heatmap, case difficulty, error disaggregation, qualitative examples |
| [`03_ablation_study.ipynb`](../notebooks/03_ablation_study.ipynb) | Component contribution analysis across 8 frontier models |
| [`04_prompt_engineering.ipynb`](../notebooks/04_prompt_engineering.ipynb) | Prompt strategy comparison, rendered before the GPT-OSS rerun of 2026-12-06 and before the Llama 3.3 70B files were removed, so its stored output is out of date |
