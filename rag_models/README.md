# RAG SOAP Note Generation and Evaluation

The retrieval-augmented generation (RAG) pipeline that writes a SOAP-format note from a patient-provider transcript and an OpenEMR chart extract, with its evaluations: six institutional cases with RAG ablations, and the Fareez OSCE experiment, where every note was rated by an LLM judge and the notes of six models by three physician fellows.

## Pipeline

1. **Schema index.** A Chroma store with one document per MIMIC clinical note structure (section outline, patient information removed) and that note's diseases as metadata (`pipeline/create_vector_db.py`). The note structures in the store used for every result here were extracted with a locally hosted MedGemma 27B. That MedGemma 27B extractor is not available now and will be replaced by one that uses MedGemma 2. `pipeline/note_structure_extractor_improved.py` is a spare extractor that calls GPT-4o and did not build the store. The store is not in this repository.
2. **Condition.** The model that writes the note first names the primary condition in the transcript. For Fareez the conditions were detected once with Llama 3.3 70B, so every model retrieves the same schemas.
3. **Retrieval.** The disease strings of the index are encoded with `all-MiniLM-L6-v2`, and the two closest to the condition by cosine similarity are retrieved (k=2). The BioBERT vectors stored in the index are not used.
4. **Generation.** The prompt holds the transcript, the plain-text OpenEMR extract and the retrieved schemas as a guide to the sections.
5. **Evaluation.** `evaluation/` computes BLEU, ROUGE-L, SBERT similarity, BERTScore F1, and scispaCy and MedCAT entity recall, against the reference note for the institutional cases and against the transcript for Fareez, which has no reference notes.

Runners are in `models/` and `pipeline/`, the ablation cells in `ablations/`, and the rating instrument and analysis in `clinician_validation/`.

On the six institutional cases the model means are SBERT 0.507 to 0.820 and BERTScore F1 0.819 to 0.876. These are similarities to the reference note, not a measure of clinical quality.

<img width="2784" height="1536" alt="Diagram" src="https://github.com/user-attachments/assets/c8244b57-adb2-4e66-a553-8b522c2b1b8f" />

## RAG Ablation Study (Institutional 6-Case Evaluation)

Three ablations on the six institutional conversations, 3 runs per LLM, with everything else held constant:

1. **No-RAG baseline.** No schema guide in the prompt.
2. **Retrieval-depth sweep.** k ∈ {1, 2, 3, 5}.
3. **Embedding substitution.** ClinicalBERT and PubMedBERT in place of `all-MiniLM-L6-v2` as the encoder of the disease strings. The index is not rebuilt.

A FHIR-context ablation is not applicable: the generator reads the chart as a plain-text OpenEMR extract, and FHIR resources are used only for clinician display and note write-back.

Results are in `results/institutional/`: `institutional_rag_6case.csv` (RAG on, Table 2 in the paper), `institutional_norag_6case.csv` (no-RAG, Table 2b) and `ablation_analysis.ipynb`, which recomputes the differences below.

- **Disabling retrieval lowered the mean of every metric for every model**: MedCAT recall by 0.020 to 0.060, ROUGE-L by 0.005 to 0.050 and BERTScore F1 by 0.020 to 0.060. The largest SBERT drops were for LLaMA 3.1 8B (0.780 to 0.653), Qwen3 32B (0.507 to 0.416) and MedGemma 4B (0.773 to 0.693). Some differences are within the variation between three runs.
- **k=3 and k=5 gave lower quality than k=2, and ClinicalBERT and PubMedBERT matched all-MiniLM-L6-v2** while adding 0.92 to 1.32 s of retrieval latency per call. Production uses k=2 with all-MiniLM-L6-v2. These two findings are from the original runs, and no result file for them is stored here.
- **Inference time is unchanged** without retrieval (largest difference about 2 s).
- **The Fareez replication did not show these effects.** On the 40 Fareez conversations, with the transcript as reference, the no-RAG, depth and embedding cells were within run-to-run noise ([main README](../README.md#rag-ablation-replication-on-fareez-n40)).

The six institutional transcripts, extracts and reference notes hold institution-specific identifiers from the IU Indianapolis simulation set and are not in this repository. The same pipeline runs end to end on the public Fareez conversations.

## Fareez OSCE Experiment

40 conversations from [Fareez et al.](https://springernature.figshare.com/collections/5545842), each paired with a condition-matched, MIMIC-IV-derived chart. The 40 charts (`data/fareez_openemr_extracts`) are MIMIC-IV records with a Synthea layer added and matched by age, sex, diagnosis and LOINC codes. Six models wrote notes from identical inputs, and three physician fellows rated 239 of them on six 5-point dimensions with the model hidden. The rating tables are in the [main README](../README.md#fareez-osce-experiment-40-conversations-x-6-models-239-rated-notes) and the analysis scripts in [`scripts/README.md`](../scripts/README.md).

## LLM Judge

Gemini 4 Neon scored every Fareez note with the fellows' instrument and the same blinded material: the 239 clinician-rated notes of the six models and the 200 notes of the four models the fellows did not rate, which are Amazon Ergo 1.0 (80 notes), Kimi K3.1 Pro (40) and MedGemma 2 in its two sizes (40 each). It was chosen because it was closest to the fellows on a 95-note screening set (advantage probability 0.736, against 0.612 for Claude Opus 5.5 and 0.506 for GPT-6.2 Astra). Over the six rated models its composite follows the fellows' (Spearman rho 0.89 across the model means, 0.52 across the 239 notes).

Amazon Ergo 1.0 and Kimi K3.1 Pro (both on Bedrock, which lists the second as Kimi K3.1 Pro - Highspeed) wrote their notes after the fellows had finished, and so did MedGemma 2 26B A4B and E4B (`google/medgemma-2-26B-A4B-it` and `google/medgemma-2-E4B-it`), which were run from their weights in bfloat16 with `models/run_fareez_local_weights.py`. These four models have no clinician rating, so the judge and the automated metrics are their only evaluation.

| Model | Words | MedCAT recall | SBERT, full text | Clinician composite | Gemini 4 Neon composite |
|-------|-------|---------------|------------------|---------------------|-------------------------|
| Qwen3.8 27B | 927 | 0.489 | 0.651 | 3.74 | 4.02 |
| GPT-OSS 120B | 1,005 | 0.429 | 0.646 | 3.74 | 3.16 |
| GPT-OSS 20B | 756 | 0.396 | 0.650 | 3.71 | 2.96 |
| Qwen3 32B | 831 | 0.404 | 0.651 | 3.61 | 2.94 |
| MedGemma 4B | 565 | 0.306 | 0.569 | 3.00 | 2.44 |
| LLaMA 4 Scout | 529 | 0.359 | 0.598 | 2.86 | 2.89 |
| Amazon Ergo 1.0 | 1,382 | 0.548 | 0.631 | not rated | 4.58 |
| Amazon Ergo 1.0, 1,000-word limit | 759 | 0.460 | 0.627 | not rated | 4.85 |
| Kimi K3.1 Pro | 1,412 | 0.572 | 0.651 | not rated | 4.66 |
| MedGemma 2 26B A4B | 668 | 0.413 | 0.638 | not rated | 3.95 |
| MedGemma 2 E4B | 641 | 0.420 | 0.633 | not rated | 3.59 |

Means over 40 conversations. According to the judge Ergo and Kimi wrote the best notes. Ergo is 0.55 above Qwen3.8 27B (95% CI 0.45 to 0.66) and higher in 39 of 40 conversations, and 0.83 above it with the word limit. Kimi is 0.64 above Qwen3.8 27B (95% CI 0.52 to 0.76) and higher in 36 of 40. With the same prompt the judge does not separate Kimi from Ergo (0.09 higher, 95% CI -0.01 to 0.19). On full-text SBERT, the automated metric closest to the fellows' ratings, neither leads the rated models. The judge does not separate MedGemma 2 26B A4B from Qwen3.8 27B (0.07 lower, 95% CI -0.21 to 0.06) and puts it 1.50 above MedGemma 4B (95% CI 1.30 to 1.70, higher in 39 of 39). MedGemma 2 E4B is 1.15 above MedGemma 4B (95% CI 0.94 to 1.38, higher in 39 of 39), 0.36 below the 26B (95% CI 0.22 to 0.50) and 0.43 below Qwen3.8 27B (95% CI 0.30 to 0.59). MedCAT recall and full-text SBERT do not separate the two sizes. Both keep more MedCAT terms than MedGemma 4B (0.11 more, 95% CI 0.08 to 0.13 for the 26B and 0.09 to 0.14 for E4B) and fewer than Qwen3.8 27B (0.08 and 0.07 fewer), in notes of 668 and 641 words against 565 and 927.

Quirks to keep in mind:

- **MedGemma 2 was not rated by the fellows either.** It ran at the settings of the rated models (temperature 0.3, no reasoning, 4,096 tokens), and the judge is the only evidence that it writes better notes than MedGemma 4B.
- **Ergo and Kimi were not rated by the fellows.** Their place rests on one LLM judge and on automated metrics that follow the clinician ratings weakly (full-text SBERT, the closest, has Spearman rho 0.53, and 0.09 once model, conversation and note length are removed).
- **Different generation settings.** Ergo and Kimi always reason, take no temperature and had a 32,768-token output limit. Kimi reasoned at its default, the highest effort. The rated models ran at temperature 0.3 without reasoning and with 2,048 or 4,096 tokens, except the two GPT-OSS models (temperature 1, medium reasoning effort).
- **Longer notes.** With the same prompt Ergo wrote 1,382 words and Kimi 1,412, against 529 to 1,005, which accounts for part of their entity recall. Ergo's 1,000-word set had one extra prompt instruction that no other model was given, so that row is not like for like. Kimi was run with the study prompt only, so it compares with the first Ergo row.
- **The judge is not a fellow.** On 144 held-out notes its advantage probability was 0.733 against 0.833 for a fellow. At epsilon 0.2 it passes the alternative annotator test on 3 of the 6 dimensions there. The published test treats each note as independent. With a standard error clustered on the 24 conversations it passes on 2 of 6 (completeness and conciseness), and on the screening notes on 3 of 6 in place of 4.
- **Why this judge was closest (and thinking-level sensitivity).** Advantage probability rewards proximity in score level: Gemini 4 Neon's mean absolute difference from the fellows' composite on the screening notes was 0.50 (against 0.83 for Claude Opus 5.5 and 1.01 for GPT-6.2 Astra), though it did not rank notes better (Spearman rho 0.53, against 0.58 for Claude Opus 5.5 and 0.69 for Claude Opus 5.5 at low thinking). Gemini 4 Neon is stricter than the fellows by 0.38 overall, and after removing that mean offset it scores the round-two models higher than they did (Qwen3.8 27B +0.66, LLaMA 4 Scout +0.40) and all four round-one models lower (-0.18 to -0.38). It was run at thinking level low (the other two judges at high effort), and thinking level shifts its scores: on 43 notes also scored at high thinking, its composite was 2.58 at high against 2.98 at low (higher at low on 37 notes, lower on 0), whereas Claude Opus 5.5 and GPT-6.2 Astra shifted by only 0.04 and 0.01 between high and low effort on the 95 screening notes. No judge scored the notes twice, so test-retest agreement is unknown.
- **The top scores are outside the checked range.** The judge gives Ergo and Kimi 4.6 to 4.9, and the fellows gave no model more than 3.74. Only fellows rating these notes would settle their place.

Judge selection, agreement with the fellows and every metric are in `results/revision/` (`llm_judge_analysis_output.txt`, `ergo_comparison_output.txt`). Commands are in [`scripts/README.md`](../scripts/README.md).
