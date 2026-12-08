# openemr-ai

Artificial Intelligence tooling for OpenEMR. This branch holds the research experiments; the deployed SMART on FHIR application lives on [`main`](../../tree/main). The experiments span three separate research areas, each with its own code and data. Results from one area should not be read as part of another.

| Research area | Focus | Code | Data |
|---|---|---|---|
| **1. Ambient listening and summarization** | Conversation-to-transcript ASR, retrieval-augmented SOAP note generation, and blinded physician evaluation | `openemr_whisper_wer/`, `rag_models/`, `smart-ambient-listening/`, `scripts/revision_*` | Institutional IU recordings, Kaggle Medical Speech, PriMock57, Fareez OSCE, MIMIC-IV schemas/charts |
| **2. CQL clinical decision support (CQL-CDS)** | Validating compiled ELM JSON rules against clinical practice guidelines (CPGs) | `cdr_elmjson_validator/` | 41 hand-curated ELM JSON rules from published guidelines (no patient data) |
| **3. Automated coding** | Multi-label CPT and ICD-10-CM coding of clinical notes | `coding_bench/` | MDACE Profee annotations over MIMIC-III notes |

### Data used in ambient listening and summarization

- **ASR benchmarks:** 6 institutional doctor-patient conversations (IU Indianapolis), 385 short single-speaker utterances ([Kaggle Medical Speech](https://www.kaggle.com/datasets/paultimothymooney/medical-speech-transcription-and-intent), `validate` split), 57 mock primary care consultations ([PriMock57](https://github.com/babylonhealth/primock57), ~9 h), and 272 simulated OSCE interviews ([Fareez et al.](https://springernature.figshare.com/collections/5545842), 51.9 h; 270 scored after excluding 2 UTF-16-corrupt transcripts `RES0002`/`RES0054`).
- **Note schema index (built once offline):** Structure-only outlines (section, test, and diagnosis names; no clinical values or narrative) extracted from 1,000 MIMIC-IV notes with a locally hosted MedGemma 27B. Not redistributed here.
- **SOAP note evaluations:** (a) 6 institutional cases with transcripts, OpenEMR chart extracts, and manually written reference SOAP notes; (b) 40 Fareez OSCE conversations using gold speaker-labelled transcripts paired with condition-matched, MIMIC-IV-derived charts from the OpenEMR training instance (11,030 patients: MIMIC-IV-derived records, Synthea records, and the 6 institutional records). The 40 charts used here (`rag_models/data/fareez_openemr_extracts`) are MIMIC-IV records with a Synthea layer added and matched by age, sex, diagnosis and LOINC codes.

---

## Ambient listening: ASR Model Evaluation (Word Error Rate)

Twelve ASR models evaluated on four clinical speech datasets (MedGemma 2 E4B on two so far). The main metric is WER after text normalization, with confidence intervals and pairwise tests on the two datasets whose transcripts are stored (PriMock57 and Fareez OSCE). Run commands, per-model settings and the WER with only case and punctuation removed, which also covers Whisper Edge, are in [`openemr_whisper_wer/README.md`](openemr_whisper_wer/README.md); per-file CSVs live in `openemr_whisper_wer/results/`.

### WER (%) after text normalization

Whisper `EnglishTextNormalizer` applied identically to every reference and transcript (`scripts/revision_asr_normalized_wer.py`; all 12 models complete `57/57` PriMock57 and `270/270` Fareez files). Fareez speaker labels (`D:`/`P:`) are stripped from all references. Intervals are 10,000-resample percentile bootstraps over files (BCa intervals in `rag_models/results/revision/asr_normalized_wer_summary.csv`). The Institutional and Kaggle columns are means of the normalized score stored per file at run time (`wer_norm` in `openemr_whisper_wer/results/`), because those result files keep scores only (one Kaggle file also keeps its text); with six recordings, a difference of about half a point on the Institutional set is within run-to-run variation. Bold = lowest in column.

| Model | Institutional (n=6) | Kaggle (n=385) | PriMock57 (n=57) | 95% CI | Fareez OSCE (n=270) | 95% CI |
|-------|:-------------------:|:--------------:|:----------------:|:------:|:-------------------:|:------:|
| Ishiki ASR 1.0 | 4.91 | **10.05** | **11.62** | 11.01–12.25 | **8.49** | 8.21–8.77 |
| Qwen3-ASR-1.7B | 5.32 | 12.75 | 11.64 | 10.56–13.10 | 10.26 § | 8.83–12.85 |
| Parakeet TDT 1.1B | 5.79 | 15.29 | 12.85 | 12.12–13.58 | 9.86 | 9.61–10.11 |
| Parakeet TDT 0.6B v2 | 5.16 | 14.06 | 13.45 | 12.64–14.28 | 10.01 | 9.75–10.27 |
| Whisper Large v3 | 5.08 | 14.08 | 14.14 | 13.30–15.01 | 9.62 | 9.38–9.87 |
| Whisper Large v3 Turbo | 5.55 | 13.71 | 14.34 | 13.42–15.26 | 9.87 | 9.62–10.13 |
| Groq Whisper v3 Turbo | 5.41 | 13.69 | 14.66 | 13.81–15.52 | 10.28 | 10.02–10.54 |
| Granite Speech 5.0 2B | 5.97 | 13.59 | 15.14 | 14.23–16.09 | 10.86 | 10.60–11.11 |
| Voxtral Mini 3B | **4.80** | 14.75 | 15.83 † | 13.73–18.58 | 10.15 | 9.89–10.42 |
| Canary 1B-v2 | 6.40 | 14.89 | 17.30 | 15.84–19.02 | 12.49 | 11.98–13.05 |
| MedGemma 2 E4B ‡ | Not run | Not run | 17.90 | 16.61–19.28 | 13.13 | 12.69–13.62 |
| MedASR | 38.58 | 38.07 | 65.98 | 62.99–68.91 | 41.56 | 39.72–43.41 |

- § One Fareez recording (`MSK0008`) loops (`333.1%` WER; median across 270 files is `8.84%`, BCa CI `8.96–15.83%`).
- † Two PriMock57 recordings make Voxtral loop. Normalization removes most of the repeated text (worst file `63.2%`, median `14.64%`; other 55 files average `14.11%`), so this table understates that failure: with only case and punctuation removed the two files score `300.6%` and `126.9%`.
- ‡ MedGemma 2 E4B has not been run on Institutional or Kaggle yet; the `evaluate-medgemma-2-e4b` job of the WER workflow runs both. No file is above 100% WER (median `17.43%` and `12.55%`). On Fareez it writes a stray `ate]` 297 times in 151 transcripts, and in `MSK0009`, `MSK0020` and `RES0087` the normalizer drops the text between a stray `[` and the next `]` as a bracketed note: with that text kept, the worst file, `MSK0020`, scores `13.0%` instead of `38.2%`, and the Fareez mean would be `12.93%`.
- **Why normalized:** number format, contractions and fillers are not recognition errors. With only case and punctuation removed the order follows each model's output style: Ishiki ASR 1.0, which writes `"3"` and `"i have"`, is 11th of 12 on Fareez there and 1st here. That table is in [`openemr_whisper_wer/README.md`](openemr_whisper_wer/README.md#wer--with-case-and-punctuation-removed).

### Speed, GPU memory, and marginal cost

Measured transcription throughput (compute time only; Modal prices of 2026-11-26):

| Model | GPU | Speed (× real time) | Peak GPU memory | GPU cost / audio hr |
|-------|-----|:-------------------:|:---------------:|:-------------------:|
| Parakeet TDT 0.6B v2 | Local RTX 6000 Ada (Fareez) | 652× (1.05 s/file) | <9 GiB | <$0.01 (L40S / A10 rate) |
| Parakeet TDT 1.1B | Local RTX 6000 Ada (Fareez) | 278× (2.46 s/file) | <9 GiB | <$0.01 (L40S / A10 rate) |
| Granite Speech 5.0 2B | A10G (batched) | 59–74× | 7.3 GiB | ~$0.02 |
| Ishiki ASR 1.0 | L40S (batched) | 53–58× | 34.5 GiB | ~$0.04 |
| Qwen3-ASR-1.7B | A10G (batched) | 18–20× | 20.6 GiB | ~$0.06 |
| Voxtral Mini 3B | Local RTX 6000 Ada (1/file) | 19–26× (25.9 s/file) | Not recorded | $0.07–$0.10 (L40S rate) |

### Key ASR findings

- **Ishiki ASR 1.0 has the lowest normalized WER on three of the four datasets:** on Kaggle it is `2.7 pp` below the next model (`10.05%` vs `12.75%` for Qwen3-ASR-1.7B), and on the six Institutional recordings it is second (`4.91%` vs `4.80%` for Voxtral Mini 3B, within run-to-run variation). On Fareez it is Holm-separated from every other model (`8.49%`; `1.1 pp` below Whisper Large v3, 95% CI `1.0` to `1.3`), and on PriMock57 it is tied with Qwen3-ASR-1.7B (`11.62%` vs `11.64%`, 95% CI of the difference `-1.2` to `+0.7 pp`).
- **Pairwise significance (66 pairs/dataset):** Paired bootstrap separates `57/66` pairs on PriMock57 (`53` after Holm; `55` BCa) and `54/66` on Fareez (`49` after Holm; `53` BCa). On Fareez, Whisper Large v3 (`9.62%`), Parakeet TDT 1.1B (`9.86%`), Whisper Large v3 Turbo (`9.87%`), Parakeet TDT 0.6B v2 (`10.01%`), and Voxtral Mini 3B (`10.15%`) cluster within `0.53 pp` and adjacent pairs are not separated after Holm adjustment.
- **Deployed stack & cost (`scripts/revision_cost.py`):** Production runs **Parakeet TDT 1.1B** on a Modal A10G (`smart-ambient-listening/transcription-service/modal_asr.py`) plus **GPT-OSS-20B** on Groq. Marginal compute cost per 11.4-min encounter is **about $0.002 to $0.003** compute-only (**about $0.04** for an isolated encounter including Modal's `120 s` scaledown idle window; **about $0.015** compute-only with Voxtral Mini 3B on L40S).
- **Medical dictation ASR fails on dialogues:** MedASR has the highest WER on every dataset (`38.07%` to `65.98%`).

---

## Ambient listening: SOAP Note Generation and Blinded Clinician Evaluation

A retrieval-augmented pipeline identifies the primary condition from the transcript, retrieves the top-2 MIMIC-IV note outlines (`all-MiniLM-L6-v2`, ChromaDB), and generates a SOAP note from the transcript, OpenEMR chart extract, and retrieved outlines. Pipeline details and full LLM judge results are in [`rag_models/README.md`](rag_models/README.md); statistical scripts are listed in [`scripts/README.md`](scripts/README.md).

On the **six institutional cases** (7 models × 3 runs against written reference notes), model means span SBERT `0.507–0.820` and BERTScore F1 `0.819–0.876` (full-precision bfloat16 MedGemma 27B is within `0.013` of 4-bit on every metric).

### Fareez OSCE Experiment (40 Conversations x 6 Models, 239 Rated Notes)

40 Fareez conversations (20 RES, 10 MSK, 5 GAS, 4 CAR, 1 DER) paired with condition-matched OpenEMR charts using identical pre-detected conditions (Llama 3.3 70B). Three physician fellows (GI, IR, ER) blindly rated 239 notes (717 ratings; failed `MSK0037` MedGemma 4B excluded) across 6 PDQI-9/QNOTE 5-point dimensions in two rounds (Round 1: 4 models, 159 notes; Round 2: Qwen3.8 27B and LLaMA 4 Scout, 80 notes, plus 15 repeated Round-1 notes per rater).

#### Clinician Rating Results (Mean (SD), 5-point Likert)

| Model | Round | Infra / Avg Time | Accuracy | Completeness | Organization | Conciseness | Clinical Utility | Overall Quality | Composite |
|-------|:-----:|------------------|----------|--------------|--------------|-------------|------------------|-----------------|-----------|
| GPT-OSS 120B | 1 | Groq (5.4s) | 2.70 (0.90) | 4.14 (0.57) | 5.00 (0.00) | 3.64 (0.99) | 3.54 (0.88) | 3.44 (0.86) | 3.74 |
| GPT-OSS 20B | 1 | Groq (2.9s) | 2.62 (0.92) | 3.92 (0.64) | 5.00 (0.00) | 3.92 (0.78) | 3.47 (0.85) | 3.35 (0.86) | 3.71 |
| Qwen3 32B | 1 | Groq (4.3s) | 2.50 (0.90) | 3.83 (0.62) | 4.94 (0.27) | 3.70 (0.71) | 3.42 (0.91) | 3.29 (0.90) | 3.61 |
| MedGemma 4B-IT | 1 | Modal A10G (45.2s) | 2.41 (0.79) | 3.02 (0.68) | 3.98 (1.02) | 3.39 (1.21) | 2.66 (0.81) | 2.55 (0.90) | 3.00 |
| Qwen3.8 27B | 2 | Groq (8.9s) | 2.85 (0.83) | 4.22 (0.46) | 4.88 (0.33) | 3.28 (0.68) | 3.67 (0.80) | 3.54 (0.68) | 3.74 |
| LLaMA 4 Scout | 2 | Bedrock (5.5s) | 2.10 (0.59) | 3.11 (0.46) | 3.67 (0.92) | 3.21 (0.73) | 2.58 (0.57) | 2.52 (0.53) | 2.86 |

- **Primary comparisons are within-round:** 266 of 270 repeated Round-1 scores in Round 2 were identical (90/90 for two raters), so repeats do not calibrate inter-round drift; pooled six-model tests are exploratory.
  - **Round 1 (Friedman, 39 complete blocks):** Significant differences on organization (`W=0.94`), completeness (`W=0.74`), clinical utility (`W=0.42`), overall quality (`W=0.39`; all `P<.001`), and conciseness (`W=0.12, P=.002`), with MedGemma 4B lowest; no difference on accuracy (`W=0.04, P=.16`).
  - **Round 2 (paired Wilcoxon, 40 blocks):** Qwen3.8 27B beat LLaMA 4 Scout on five dimensions (`+0.75` to `+1.21`, adjusted `P<.001`) and not conciseness (`+0.07, P=.69`).
  - **Exploratory pooled (6 models):** `P<.001` on all six dimensions; the four top composites (`3.61–3.74`) are not separated from each other, and all exceed MedGemma 4B (`3.00`) and LLaMA 4 Scout (`2.86`).
- **Cumulative link mixed models (`scripts/revision_clmm_note_effect.R`):** Adding a note random intercept lowers model LR $\chi^2$ by `19%–55%` in 14 of the 15 comparable fits and leaves round-1 accuracy unchanged (`P=.039`, note variance zero); round-2 conciseness stays non-significant (`P=.52`), and round-1 organization is unestimable due to complete separation at 5/5. Across 346 converged metric-by-dimension fits, CI widths increase by `1.3–1.4×` (`9` lose `P<.05`, `9` gain it). `Rater × model` interactions are significant on most dimensions (`P<.001`).
- **Accuracy is the weakest dimension (`2.10–2.85` of 5)** across all models, so clinician review remains essential.
- **Preference vs. fact & inter-rater agreement (239 notes):** Gwet's AC2 is `0.71–0.93` and Krippendorff's alpha is `0.04–0.51`. Organization, conciseness, clinical utility, and overall quality reflect clinician documentation preferences ([Cohen et al., 2019](https://doi.org/10.1007/s11606-019-05025-3); [Overhage et al., 2024](https://doi.org/10.1055/s-0044-1782228)); on accuracy, alpha rose from `0.10` in Round 1 (no model separation) to `0.47` in Round 2 (all three raters independently preferred Qwen3.8 27B, each `P<.001`).

#### Automated Metrics (40 Conversations, transcript as reference)

| Model | BLEU | ROUGE-L | SBERT (default) | BERTScore F1 | MedCAT Recall | Avg Words |
|-------|------|---------|-----------------|--------------|---------------|-----------|
| Qwen3.8 27B | 0.025 | 0.143 | 0.504 | 0.803 | 0.489 | 927 |
| GPT-OSS 120B | 0.011 | 0.115 | 0.511 | 0.799 | 0.429 | 1,005 |
| GPT-OSS 20B | 0.009 | 0.118 | 0.529 | 0.799 | 0.396 | 756 |
| Qwen3 32B | 0.015 | 0.129 | 0.491 | 0.802 | 0.404 | 831 |
| MedGemma 4B-IT | 0.011 | 0.145 | 0.506 | 0.801 | 0.306 | 565 |
| LLaMA 4 Scout | 0.014 | 0.147 | 0.534 | 0.807 | 0.359 | 529 |

- **Overlap & default embeddings do not track clinician quality:** LLaMA 4 Scout scored highest on BERTScore F1, default SBERT, and ROUGE-L while ranking lowest clinically. Across 239 notes, BERTScore F1 (`rho = -0.05`, 95% CI `-0.22` to `0.11`) and default SBERT (`rho = 0.02`, truncated at 256 tokens) do not correlate with the composite; full-text chunked SBERT reaches `rho = 0.53` (`0.09` after adjusting for model, conversation, and length).
- **Entity recall tracks omission between models, not factual accuracy:** MedCAT entity recall correlates with completeness (`rho = 0.54`, 95% CI `0.43–0.65`; `0.36` length-adjusted; `0.24`, 95% CI `0.09–0.38` after removing model, conversation, and length; scispaCy recall `0.32`), but weakly with accuracy (`rho = 0.26`; `0.17` length-adjusted, `-0.02` to `0.34`). Sentence-level NLI measures have `rho` between `-0.08` and `-0.01` with rated accuracy; no automated metric here measures clinical accuracy.

#### LLM Judge & Unrated Models

Gemini 4 Neon (selected via alternative annotator test on 95 screening notes; held-out advantage probability `0.733` vs `0.833` for a fellow, passing on `3/6` dimensions unclustered and `2/6` clustered on 24 conversations) scored all 239 rated notes plus **Amazon Ergo 1.0** and **Kimi K3.1 Pro** (40 notes each; unrated by clinicians). It scored Ergo (`4.58`, `4.85` with a 1,000-word limit) and Kimi (`4.66`) above Qwen3.8 27B (`4.02`), and both retained more MedCAT terms (`0.548`, `0.572` vs `0.489`) in longer notes (`1,382`, `1,412` vs `927` words). Because Gemini 4 Neon's accuracy scores correlate weakly with the fellows (`rho = 0.26`), its model-level offset ranges from `-0.38` to `+0.66` across rated models (splitting along the Round 1/2 boundary), and its scores depend on thinking level, neither factual accuracy nor true clinical margin is established without clinician rating. **MedGemma 2** (run from its weights, 40 notes per size, unrated by clinicians) scored `3.95` at 26B A4B, not separated from Qwen3.8 27B (`-0.07`, 95% CI `-0.21` to `0.06`), and `3.59` at E4B, both above MedGemma 4B (`2.44`; `+1.50` and `+1.15`, higher in `39/39` conversations), with MedCAT recall `0.413` and `0.420` against `0.306` for MedGemma 4B and `0.489` for Qwen3.8 27B. Full table and caveats: [`rag_models/README.md#llm-judge`](rag_models/README.md#llm-judge).

### RAG Ablation Replication on Fareez n=40

- **Institutional 6-case ablation (against written reference notes):** Disabling retrieval lowered mean MedCAT recall (`-0.020` to `-0.060`), ROUGE-L (`-0.005` to `-0.050`), and BERTScore F1 (`-0.020` to `-0.060`) across all 7 models, though stored CSVs contain per-model means only (no intervals).
- **Fareez n=40 replication (`rag_models/results/fareez/ablations/`, 1,354 summaries against transcripts):** Retrieval (no-RAG, `k ∈ {1, 3, 5}`, ClinicalBERT/PubMedBERT embeddings) showed no effect even on untruncated full-text metrics (`7/90` pooled comparisons excluded zero vs ~4.5 expected by chance; no-RAG vs production full-text SBERT `+0.012`, MedCAT recall `+0.006`, NLI support `-0.006`, all CIs crossing zero). Prompt wording drove large length-linked shifts (hallucination-guarded: 615 words, `0.61` NLI support vs `881` words / `0.43` production; minimal: 1,049 words / `0.31` support). Neither ablation includes clinician ratings, so the clinical effect of schema retrieval remains open.

---

## CQL-CDS: ELM JSON Validation (Clinical Decision Support Validation)

Evaluates whether LLMs can verify compiled Expression Logical Model (ELM) JSON rules against published clinical practice guidelines (CPGs). A deterministic **ELM Simplifier** extracts key parameters and logic trees (~20 lines from 500+ JSON lines) before comparison with the CPG. Benchmark design and limitations: [`BENCHMARK.md`](cdr_elmjson_validator/test_data/BENCHMARK.md); runners: [`cdr_elmjson_validator/README.md`](cdr_elmjson_validator/README.md).

**Benchmark:** 41 curated ELM JSON cases across 23 guidelines: 16 valid, 25 invalid (13 parametric, 12 semantic logic errors). Always-valid baseline = `39.0%`; always-invalid baseline = `61.0%`.

### Results (41 Test Cases, 21 Models × 5 Trials)

Means over 5 trials (`T=0.1` for Groq, OpenRouter, GGUF, and local bfloat16 models; provider default sampling for GPT-5.4-mini, Kimi K3.1 Pro, and Amazon Ergo 1.0, which reject temperature; output limit 32,768 tokens for Bedrock models, 1,024 for the two Gemma 4 GGUF models and 4,096 elsewhere). `Sens.`/`Spec.`/`F1` treat valid as positive; `F1 (inv.)` treats defective rules as positive.

| Model | Params / Serving | Accuracy | ±SD | Sens. | Spec. | F1 | F1 (inv.) | Param | Semantic |
|-------|------------------|----------|-----|-------|-------|----|-----------|-------|----------|
| **MedGemma 2 26B A4B** | 26B / 4B MoE (Modal A100 bf16) | **92.7%** | 0.0 | 0.94 | 0.92 | **0.91** | **0.94** | 100% | 83% |
| **Qwen3 32B** | 32B (Groq fp16) | 90.7% | 2.0 | 0.88 | 0.93 | 0.88 | 0.92 | 100% | 85% |
| **Qwen3.8 27B** | 27B (Groq, medium reasoning) | 87.8% | 1.7 | 0.69 | 1.00 | 0.81 | 0.91 | 100% | 100% |
| Kimi K3.1 Pro | Hosted (Bedrock) | 87.8% | 1.7 | 0.69 | 1.00 | 0.81 | 0.91 | 100% | 100% |
| Amazon Ergo 1.0 | Hosted (Bedrock) | 87.3% | 4.7 | 0.68 | 1.00 | 0.80 | 0.91 | 100% | 100% |
| **GPT-OSS 120B** | 120B / 5.1B MoE (Groq MXFP4) | 85.9% | 2.0 | 0.64 | 1.00 | 0.78 | 0.90 | 100% | 100% |
| **Qwen3.5 35B A3B** | 35B / 3B MoE (OpenRouter) | 85.4% | 3.4 | 0.69 | 0.96 | 0.78 | 0.89 | 100% | 92% |
| **Llama 3.3 70B** | 70B (Groq fp16) | 83.4% | 1.1 | 0.88 | 0.81 | 0.80 | 0.86 | 100% | 60% |
| **Gemma 4 31B** | 31B (Modal GGUF Q4_K_M) | 82.9% | 0.0 | 0.69 | 0.92 | 0.76 | 0.87 | 85% | 100% |
| GPT-5.4-mini | Proprietary (OpenAI) | 81.0% | 3.2 | 0.51 | 1.00 | 0.67 | 0.87 | 100% | 100% |
| **Gemma 4 26B A4B** | 26B / 4B MoE (Modal GGUF Q4_K_M) | 80.5% | 0.0 | 0.62 | 0.92 | 0.71 | 0.85 | 100% | 83% |
| **GPT-OSS 20B** | 20B / 3.6B MoE (Groq MXFP4) | 79.5% | 4.1 | 0.60 | 0.92 | 0.70 | 0.84 | 92% | 92% |
| MedGemma 2 E4B | 4B effective (Modal L40S bf16) | 78.0% | 0.0 | 1.00 | 0.64 | 0.78 | 0.78 | 100% | 25% |
| MedGemma 1.5 4B | 4B (local bf16) | 64.9% | 1.3 | 0.93 | 0.47 | 0.67 | 0.62 | 69% | 23% |
| Gemma 3 4B | 4B (Modal L40S bf16) | 48.8% | 0.0 | 1.00 | 0.16 | 0.60 | 0.28 | 31% | 0% |
| Phi-3 Mini | 3.8B (local bf16) | 46.8% | 1.1 | 0.94 | 0.17 | 0.58 | 0.28 | 31% | 2% |
| Llama-3.2-3B | 3B (local bf16) | 40.0% | 1.3 | 1.00 | 0.02 | 0.57 | 0.03 | 2% | 2% |
| MedGemma 4B | 4B (local bf16) | 39.0% | 0.0 | 1.00 | 0.00 | 0.56 | 0.00 | 0% | 0% |
| Qwen-2.5-3B | 3B (local bf16) | 39.0% | 0.0 | 1.00 | 0.00 | 0.56 | 0.00 | 0% | 0% |
| Llama-3.2-1B | 1B (local bf16) | 35.6% | 2.8 | 0.33 | 0.38 | 0.28 | 0.42 | 43% | 32% |
| Qwen-2.5-1.5B | 1.5B (local bf16) | 32.7% | 1.3 | 0.81 | 0.02 | 0.49 | 0.03 | 3% | 0% |

- **Statistical precision (`cdr_elmjson_validator/analyze_elm_41.py`):** Each case is `2.4 pp`; a 95% Wilson CI for `37/41` (`90.2%`) spans `77.5%–96.1%`, and exact McNemar tests on majority votes separate **0 of 66** pairs among the 12 larger models (`79.5%–92.7%`). Cases share 23 guidelines (18 invalid cases are mutations of 11 valid cases), and three valid cases (`Lung-Cancer-Screening`, `USPSTFStatin`, `Depression_screening`) have contested labels accounting for `136/281` false negatives among the 12 larger models ([`BENCHMARK.md`](cdr_elmjson_validator/test_data/BENCHMARK.md)).
- **Small models (≤4B):** MedGemma 2 E4B (`78.0%`, majority-vote Wilson CI `63.3%–88.0%`) and MedGemma 1.5 4B (`64.9%`, `50.5%–78.4%`) exceed the `61.0%` baseline; MedGemma 4B and Qwen-2.5-3B answer valid on all 205 prompts, and Llama-3.2-1B omits a verdict line in 58/205 answers (scored wrong).

### Ablation Study (12 Larger Models × 4 Conditions × 5 Trials)

| Condition | MedGemma 2 26B | Amazon Ergo 1.0 | Qwen3.8 27B | Qwen3-32B | Kimi K3.1 Pro | Llama 70B | Qwen3.5 35B | GPT-OSS 120B | Gemma 4 31B | GPT-5.4-mini | Gemma 4 26B | GPT-OSS 20B |
|-----------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Full (simplified+CPG) | **92.7±0.0** | **89.3±2.2** | **88.8±2.8** | **88.3±2.7** | **87.8±2.4** | **84.9±1.1** | **83.9±3.3** | **83.9±2.8** | **82.9±0.0** | **82.9±2.4** | 80.5±0.0 | **80.0±2.0** |
| No CPG | 55.1 (Δ-38) | 70.2 (Δ-19) | 61.5 (Δ-27) | 60.0 (Δ-28) | 65.9 (Δ-22) | 51.7 (Δ-33) | 51.7 (Δ-32) | 62.4 (Δ-21) | 61.0 (Δ-22) | 69.3 (Δ-14) | 53.7 (Δ-27) | 62.4 (Δ-18) |
| No Simplification | 82.9 (Δ-10) | 78.5 (Δ-11) | 80.5 (Δ-8) | 83.9 (Δ-4) | 86.8 (Δ-1) | 82.9 (Δ-2) | 77.1 (Δ-7) | 80.5 (Δ-3) | 68.3 (Δ-15) | 75.1 (Δ-8) | **82.4 (Δ+2)** | 70.7 (Δ-9) |
| Neither | 46.3 (Δ-46) | 76.6 (Δ-13) | 70.2 (Δ-19) | 62.4 (Δ-26) | 76.6 (Δ-11) | 45.9 (Δ-39) | 40.0 (Δ-44) | 68.8 (Δ-15) | 68.3 (Δ-15) | 71.2 (Δ-12) | 53.7 (Δ-27) | 58.0 (Δ-22) |

- **CPG context is the dominant component:** Removing it drops accuracy by `14–38 pp` across all 12 models (McNemar `P<.05` in `8/12`, `4/12` after Holm: Qwen3-32B, Llama 3.3 70B, Qwen3.5 35B A3B, MedGemma 2 26B A4B).
- **Simplifier effect is modest and context-dependent:** Removing simplification (`No Simplification`) is not statistically significant in any model (`0/12`, exact McNemar `P=.07` to `1.0`). With CPG context, it improves most models (`+1` to `+15 pp`, except Gemma 4 26B A4B `-2 pp`; Gemma 4 models truncate raw JSON to 24,000 chars while API models and MedGemma 2 26B A4B receive full untruncated JSON). Without CPG context, raw untruncated ELM JSON outperforms simplified ELM on the three long-context models added on 2026-12-06 (`+6.4` to `+10.7 pp`: Kimi `76.6%` vs `65.9%`, Qwen3.8 `70.2%` vs `61.5%`, Ergo `76.6%` vs `70.2%`), because the simplifier omits `With`/`sort`/`Concatenate` clauses and ValueSet metadata. MedGemma 2 26B A4B, which also receives the untruncated JSON, scores lower with it (`46.3%` vs `55.1%`).

### Prompt Strategy Comparison (41 Test Cases, 7 Models × 5 Strategies)

Single-run accuracy (`results/analysis/prompt_accuracy_41.csv`; Qwen3-32B run from bfloat16 weights on local RTX 6000 Ada, MedGemma 2 26B A4B from bfloat16 weights on a Modal A100). Bold = best or tied-best per model.

| Strategy | Qwen3-32B | GPT-OSS-120B | GPT-OSS-20B | Qwen3.8 27B | Kimi K3.1 Pro | Amazon Ergo 1.0 | MedGemma 2 26B A4B |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Few-shot (2 exemplars) | **90.2** | **87.8** | 85.4 | **95.1** | **95.1** | **92.7** | **92.7** |
| Standard (direct comparison) | 87.8 | **87.8** | 78.0 | 85.4 | 85.4 | **92.7** | **92.7** |
| Chain-of-thought | **90.2** | 82.9 | **90.2** | 87.8 | 85.4 | 85.4 | **92.7** |
| Structured checklist | **90.2** | 85.4 | 82.9 | 85.4 | 82.9 | 85.4 | 51.2 |
| Minimal | **90.2** | 82.9 | 78.0 | 82.9 | 87.8 | 85.4 | **92.7** |

- **No prompt strategy significantly beats standard** for any of the seven models (exact McNemar `P=.125` to `1.0` in 27 of the 28 comparisons, `78.0%–95.1%` in 34 of the 35 cells). Few-shot includes two test cases (`Falls-Prevention-Screening`, `Hypertension-Screening`) as exemplars. The 4,096-token limit left 5 GPT-OSS-20B answers empty and cut 6 Qwen3.8 27B answers, 5 of them before a verdict (scored wrong); Bedrock models (32,768 cap) and MedGemma 2 26B A4B had none.
- **The one significant difference is a loss:** MedGemma 2 26B A4B with the structured checklist (`51.2%` vs `92.7%` standard, Holm-adjusted `P<.001`). 18 of its 41 answers give the verdict on a "VERDICT:" line ("VERDICT: VALID", "VERDICT: NO") in place of the requested "VALID: YES or NO" line, and they are scored as answers with no verdict.

---

## Automated CPT and ICD-10 Coding

Multi-label coding on MDACE Profee: 312 MIMIC-III notes over 61 CPT codes and 578 notes over 673 ICD-10-CM codes, comparing hosted LLMs against self-hosted quantized models. Gold-candidate rows are a recall ceiling (precision ~1.000); `full` rows offer the benchmark's full label space (<1% of either real code system) and must not be compared against gold rows.

### Best model per condition

<!-- coding-bench-summary:start -->

<!-- Generated by coding_bench/bench/reporting.py. Edits between these markers are overwritten; CI fails if the committed copy is stale. -->

| Task | Candidates | Best model | n | Micro F1 [95% CI] | Latency |
|---|---|---|---:|---|---:|
| cpt | full | Qwen3.6 27B, Claude Sonnet 5 (tied) | 312 | 0.845 [0.802, 0.887] | 4.2s |
| icd10 | full | Qwen3.6 27B, Qwen3.8 27B, Claude Sonnet 5 (tied) | 578 | 0.528 [0.512, 0.542] | 11.9s |
| cpt | gold | BGE-small (embed match), Claude Sonnet 5, Qwen3.6 27B, GPT-OSS 120B (tied) | 312 | 0.958 [0.941, 0.973] | 0.3s |
| icd10 | gold | Qwen3.6 27B, Claude Sonnet 5 (tied) | 578 | 0.815 [0.801, 0.829] | 6.6s |

Models marked tied are each not separated from the first named by a paired bootstrap over the notes they share, so the place of the first named model is resampling noise and not a result. The interval, n and latency in such a row describe the first named model only.

Tied with the first named model does not mean tied with each other. By the same test Claude Sonnet 5 is ahead of Qwen3.6 27B (cpt, gold); Claude Sonnet 5 is ahead of GPT-OSS 120B (cpt, gold).

<!-- coding-bench-summary:end -->

**Full board & methodology:** [`coding_bench/results/LEADERBOARD.md`](coding_bench/results/LEADERBOARD.md) and [`coding_bench/README.md`](coding_bench/README.md) (CI fails if the board or table above is stale). Key caveats: note-level bootstrap CIs widen `1.1–2.1×` when resampled by admission (49 CPT / 52 ICD-10 admissions); full-candidate runs average `0.15–0.21` false-positive CPT codes and `1.7–3.0` false-positive ICD-10 codes per note; Muse gold rows cover only the first 150 notes.

---

## Running the Experiments

| Area | Documentation |
|---|---|
| ASR word error rate | [`openemr_whisper_wer/README.md`](openemr_whisper_wer/README.md) |
| SOAP notes: pipeline & LLM judge | [`rag_models/README.md`](rag_models/README.md) |
| SOAP notes: rating, metric & judge stats | [`scripts/README.md`](scripts/README.md) |
| ELM JSON validation | [`cdr_elmjson_validator/README.md`](cdr_elmjson_validator/README.md) |
| CPT and ICD-10 coding | [`coding_bench/README.md`](coding_bench/README.md) |

**Prerequisites:** Python 3.11+, Modal account for cloud GPU runs, `git-lfs`, `ffmpeg`, and service keys as needed (`MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET`, `GROQ_API_KEY`, `AWS_*`/Bedrock credentials, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, `NOTION_API_KEY`, `HF_TOKEN`, `KAGGLE_USERNAME`/`KAGGLE_KEY`). Coding Bench runs on pushes to `coding_bench/**`; ASR, RAG, and ELM workflows run by manual dispatch.

## Citation

> Purkayastha S, Pulavarthy LP, Kodali V, Uddin SA, Jones J, Fulton CR. *Open-source ambient clinical documentation with blinded physician evaluation: an OpenEMR-integrated framework.* 2026.

```bibtex
@article{purkayastha2026openemr,
  title  = {Open-source ambient clinical documentation with blinded physician evaluation: an OpenEMR-integrated framework},
  author = {Purkayastha, Saptarshi and Pulavarthy, Lalitha Pranathi and Kodali, Vishnupriya and Uddin, Sheikh Azam and Jones, Josette and Fulton, Cathy R.},
  year   = {2026},
  url    = {https://github.com/iupui-soic/openemr-ai}
}
```

This citation covers the ambient listening and summarization study; the CQL-CDS and automated coding studies are separate.

**Corresponding author:** Saptarshi Purkayastha, PhD, Department of Biomedical Engineering and Informatics, Luddy School of Informatics, Computing, and Engineering, Indiana University Indianapolis; Regenstrief Institute. `saptpurk@iu.edu`.

**Funding:** STEM Education Innovation and Research Institute (SEIRI) Seed Grant, Indiana University Indianapolis (2025–2027, PI: S. Purkayastha).

## License

MPL-2.0. See [LICENSE](LICENSE).
