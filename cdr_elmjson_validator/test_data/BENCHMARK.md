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

**Category 1: Missing condition**: expression branch deleted from an AND chain

| Invalid Case | Specific Mismatch |
|---|---|
| AAA-Missing-SexRestriction | Male-sex restriction removed (female patients falsely qualify) |
| Depression-Missing-BipolarExclusion | NOT(bipolar diagnosis) exclusion removed |
| Tobacco-Missing-Exclusion | Prior-screening lookback removed entirely |
| Lung-Cancer-Missing-SubPopulation | Upper age limit removed (>=50 with no cap) |

**Category 2: Inverted logic**: NOT operator added or removed

| Invalid Case | Specific Mismatch |
|---|---|
| Colon-Cancer-Inverted-Procedure | Count==0 changed to Count>0 (screens patients who ALREADY had colonoscopy) |
| Falls-Inverted-Assessment | NOT removed from NOT(HasRecentAssessment) |
| IPF-Screening-WrongCT | Not-exists changed to exists for Connective Tissue Disorder exclusion |

**Category 3: Wrong nesting**: Boolean operators restructured

| Invalid Case | Specific Mismatch |
|---|---|
| Breast-Cancer-WrongOperator | AND changed to OR in inclusion criteria (female OR age>=40) |
| Depression-WrongNesting | NOT(A) AND NOT(B) changed to NOT(A AND B) (De Morgan's law violation) |
| IPF-WrongExclusionNesting | OR changed to AND in exclusion criteria (both CTD and amiodarone required to exclude) |

**Category 4: Swapped reference**: value set OID points to wrong clinical concept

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
- Each invalid case uses the **same CPG file** as its source valid case.
  The error is in the ELM implementation, not the CPG reference.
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
| Sensitivity | TP / (TP + FN), correctly identifies valid ELM |
| Specificity | TN / (TN + FP), correctly identifies invalid ELM |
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
stored trial files and writes them to `results/analysis/*_41.csv`.

## Models Evaluated

### Open-Weight Frontier (9 models)

| Model | Params / Active | Infrastructure |
|---|---|---|
| Gemma 4 31B | 31B dense | Modal A100-80GB, llama.cpp, Unsloth GGUF Q4_K_M |
| Gemma 4 26B A4B | 26B / 4B active MoE | Modal A100-80GB, llama.cpp, Unsloth GGUF Q4_K_M |
| MedGemma 2 26B A4B | 26B / 4B active MoE | Modal A100-80GB, transformers bfloat16, thinking off |
| Qwen3 32B | 32B dense | Groq API |
| GPT-OSS 120B | 120B / 5.1B active MoE | Groq API |
| Qwen3.5 35B A3B | 35B / 3B active MoE | OpenRouter API |
| Llama 3.3 70B | 70B dense | Groq API |
| GPT-OSS 20B | 20B / 3.6B active MoE | Groq API |
| Qwen3.8 27B | 27B | Groq API, reasoning effort medium |

### Hosted Reference Models (3 models)

| Model | Infrastructure |
|---|---|
| GPT-5.4 mini | OpenAI API (reasoning_effort=low) |
| Kimi K3.1 Pro | Amazon Bedrock, no temperature setting, always reasons, 32,768-token output limit |
| Amazon Ergo 1.0 | Amazon Bedrock, same settings |

### Mid-Range (5 models, 3.8–4B)

| Model | Infrastructure |
|---|---|
| MedGemma 2 E4B | Modal L40S (bfloat16), thinking off, 4B effective parameters |
| MedGemma 1.5 4B | Local RTX 6000 Ada (bfloat16) |
| Phi-3 Mini | Local RTX 6000 Ada |
| Gemma 3 4B | Modal L40S (bfloat16) |
| MedGemma 4B | Local RTX 6000 Ada (bfloat16) |

### Small (4 models, 1–3B)

| Model | Infrastructure |
|---|---|
| Llama-3.2-1B | Local RTX 6000 Ada |
| Qwen-2.5-3B | Local RTX 6000 Ada |
| Llama-3.2-3B | Local RTX 6000 Ada |
| Qwen-2.5-1.5B | Local RTX 6000 Ada |

## Ablation Study Design

Four conditions tested across the 12 larger models (9 open-weight and 3 hosted
reference models) with 5 trials per condition per model:

| Condition | ELM Input | CPG Reference |
|---|---|---|
| Full (baseline) | Simplified (both phases) | Yes |
| No CPG | Simplified (both phases) | No |
| No Simplification | Raw ELM JSON | Yes |
| Neither | Raw ELM JSON | No |

Results in `results/ablation_multi_trial/`.

The raw ELM JSON was not prepared the same way for every model. The nine API
models and MedGemma 2 26B A4B, run from its weights, received the full JSON. The two Gemma 4 models received it shortened by
`truncate_elm_json` (24,000 characters), which reduces some definitions to a
name in four of the 41 files. The two No Simplification rows are therefore not
strictly comparable between the Gemma 4 models and the others. `truncate_elm_json`
has since been corrected to hold its output to the character budget, so the
current code shortens more than those runs did and does not reproduce the
Gemma 4 cells of these two conditions.

## Limitations

1. **Sample size and clustering**: 41 cases do not rank the twelve larger
   models. Exact McNemar tests on the majority vote separate none of the 66
   pairs (smallest P = .06). The cases are also not independent: they come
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

5. **Response parsing and raw answers**: the verdict is read from the "VALID:" line, also
   when it is written in Markdown or as a list item, and "ERRORS: None" ends
   the error list, so an explanation in bullets after it is not read as
   errors. An answer with no verdict (empty, cut at the token limit, or free
   text) and a call that failed at the provider are scored as wrong on their
   case. Answers with no verdict in the main table: 58 of 205 for
   Llama-3.2-1B, 5 for Phi-3 Mini and 1 for MedGemma 1.5 4B. MedGemma 4B and
   Qwen-2.5-3B answer "VALID: YES, ERRORS: None" to all 205 prompts, so their
   39.0% is the always-valid baseline.
   Raw answers are stored for the nine models of 4B and below, for
   Qwen3.8 27B, Kimi K3.1 Pro, Amazon Ergo 1.0 and MedGemma 2 26B A4B, and
   for the whole prompt study, and `rescore_from_raw.py` re-reads them with
   the current parser.
   The main-table and ablation runs of the other eight larger models were
   scored with an earlier parser and have no stored answer, so they cannot be
   read again. That parser misread Markdown verdicts and explanations in
   bullets. Under the standard prompt the stored answers of the two GPT-OSS
   models use neither form.
6. **Simplifier omissions**: the simplifier does not carry over `With`
   relationship clauses, `sort` clauses or `Concatenate` expressions, and it
   lists every quantity, including laboratory thresholds such as 190 mg/dL,
   under "Time Intervals (Lookback Periods)". This produces some rejections
   of valid rules under the full pipeline. `Condition_and_Medication_Count`
   is rejected in 19 of 60 larger-model trials with the simplifier and 5 of
   60 without it.
7. **Three valid labels are contested by the models**: the twelve larger
   models reject `Lung-Cancer-Screening.json` in 57 of 60 trials, the USPSTF
   statin shared-logic library in 52 of 60 and `Depression_screening.json`
   in 27 of 60. In each, the guideline's inclusion text states a criterion
   that the ELM does not implement (pack-years and years since quitting, a
   10-year risk threshold, a qualifying encounter). For the lung cancer and
   depression cases the guideline file's own decision-logic block omits the
   same criterion and matches the ELM. These three files account for 136 of
   the 281 false negatives of the twelve larger models. The labels are
   unchanged.
8. **Prompt exemplars and guideline text**: the two few-shot exemplars are
   test cases (`Falls-Prevention-Screening` and `Hypertension-Screening`).
   All seven models of the prompt study classify both correctly under the
   standard prompt. `Osteoporosis-Screening_CPG.md` holds an HTML comment that
   describes what the ELM checks, and it is sent to the model with the
   guideline.
9. **Decoding**: the Groq, OpenRouter and local models ran at temperature
   0.1. The models of 4B and below and the two Gemma 4 GGUF models also ran
   with top-p 0.95 and no fixed seed. GPT-5.4 mini was called with no
   temperature setting. Qwen3.8 27B ran at Groq with reasoning effort
   "medium" (it does not reason there unless asked to), and 21 of its 1,230
   answers were cut at the limit of 4,096 tokens. 19 of its answers have no
   verdict. Kimi K3.1 Pro and Amazon Ergo 1.0 ran through Amazon Bedrock,
   which refuses a temperature for them. They always reason and had a limit
   of 32,768 output tokens, and no answer was cut. MedGemma 2 26B A4B and
   E4B ran from their bfloat16 weights at temperature 0.1 and top-p 0.95,
   with thinking off (their chat template's default, and the mode of Gemma 4
   26B A4B and of the other models of 4B and below). E4B's runner sets no
   seed. The 26B's runner seeds the generator with 0 when it loads the model
   (`load_local`), so its five trials are successive draws from one run, and
   its prompt-study standard run, the first draw of its own run, repeats
   main-table trial 1.
   None of the 1,230 answers of MedGemma 2 26B A4B was cut at the limit of
   4,096 tokens. 18 of them, all under the structured checklist, give the
   verdict on a "VERDICT:" line instead of the "VALID:" line and are scored
   as answers with no verdict.
10. **Prompt length for the local models**: one prompt is longer than 4,096
   tokens (the USPSTF statin shared-logic library, 4,110 to 5,428 tokens by
   tokenizer). Phi-3 Mini has a context of 4,096 tokens, so that prompt is
   cut and its five answers to this case have no verdict. The other models
   receive it whole. Each row records the prompt length and whether it was
   cut.

## Reproducibility

All frontier, proprietary, and mid-range model results are means over
**5 independent trials** to quantify stochastic variance (settings in limitation 9).
Multi-trial protocol (see `run_multi_trial.py` and `run_new_models_multi_trial.py`)
was applied uniformly across all 18 open-weight models and the three hosted
reference models (GPT-5.4 mini, Kimi K3.1 Pro and Amazon Ergo 1.0).

Scripts:

- `run_multi_trial.py`: 5-trial multi-trial for the Groq-hosted frontier
  models (GPT-OSS 20B/120B, Llama 3.3 70B, Qwen3-32B, Qwen3.8 27B) and the two
  Bedrock models (Kimi K3.1 Pro, Amazon Ergo 1.0). `elm_llm.py` holds the model
  ids and request settings that the three runners share. With `--local-weights`
  it runs MedGemma 2 26B A4B from its weights
- `run_ablation_multi_trial.py`: 4-condition × 5-trial ablation for the
  same models
- `run_new_models_multi_trial.py`: 5-trial multi-trial for Gemma 4 models,
  Qwen3.5, GPT-5.4 mini, MedGemma, and local small models
- `modal_local_weights.py`: runs MedGemma 2 26B A4B (A100-80GB) and E4B
  (L40S) on Modal with transformers 5.16.1
- `run_new_ablation_multi_trial.py`: 4-condition × 5-trial ablation for
  Gemma 4, Qwen3.5, and GPT-5.4 mini
- `create_expanded_cases.py`: regenerate parametric error cases
- `create_semantic_cases.py`: regenerate semantic error cases (categories
  1-4 excluding the original 3 and IPF-WrongCT)

Raw per-trial CSVs and summaries:

- `results/multi_trial/`: multi-trial results for all models
- `results/ablation_multi_trial/`: ablation results for the 12 larger models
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

# MedGemma 2 from its weights on Modal GPUs (transformers 5.16.1): 26B A4B on an
# A100-80GB through --local-weights, E4B on an L40S with run_new_models_multi_trial.py
modal run modal_local_weights.py --runner multi_trial --model medgemma-2-26b-a4b --out-dir results/multi_trial
modal run modal_local_weights.py --runner ablation --model medgemma-2-26b-a4b --out-dir results/ablation_multi_trial
modal run modal_local_weights.py --runner prompts --model medgemma-2-26b-a4b --out-dir results/prompts
modal run modal_local_weights.py --runner small --model medgemma-2-e4b --out-dir results/multi_trial

# Ablation for new frontier models
HF_TOKEN=xxx OPENROUTER_API_KEY=xxx OPENAI_API_KEY=xxx \
    python run_new_ablation_multi_trial.py --model gemma-4-26b-a4b
```

## Analysis Notebooks

Pre-rendered Jupyter notebooks with all analysis outputs:

| Notebook | Contents |
|---|---|
| [`01_elm_validation_results.ipynb`](../notebooks/01_elm_validation_results.ipynb) | Main results with per-category disaggregation and pairwise McNemar tests |
| [`02_error_analysis.ipynb`](../notebooks/02_error_analysis.ipynb) | Heatmap, case difficulty, error disaggregation, qualitative examples |
| [`03_ablation_study.ipynb`](../notebooks/03_ablation_study.ipynb) | Component contribution analysis |
| [`04_prompt_engineering.ipynb`](../notebooks/04_prompt_engineering.ipynb) | Prompt strategy comparison for the seven models of the prompt study, from the current files |

The stored output of notebooks 01 to 03 does not include Qwen3.8 27B, Kimi K3.1 Pro, Amazon Ergo 1.0 or MedGemma 2. The stored output of notebook 01 also shows the small models before their raw answers were saved and scored (for example Llama-3.2-1B at 41.5%, now 35.6%), and it uses a Fisher test between size groups that the tables here do not report. The tables in this file and in the README are the current results.
