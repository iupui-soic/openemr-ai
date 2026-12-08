# Rating, metric, ASR and cost analyses

Run every script from the repo root. Outputs go to `rag_models/results/revision/`.
The failed generation (MedGemma-4B, MSK0037) is excluded everywhere: 159 notes, 477 ratings, 39 complete conversation blocks in round one.
Round two adds 80 notes and 240 ratings (LLaMA-4-Scout and Qwen3.8-27B): 239 notes and 717 ratings in all. The round-two rating files in
`rag_models/rating_packets_round2/` hold scores only. Each round-two packet also contains 15 unmarked notes from round one.

| Script | Computes | Output files |
|---|---|---|
| `revision_rating_analyses.py` | Round-one ratings: model means, Friedman and pairwise Wilcoxon tests, score distributions by rater, agreement, mixed models, specialty subanalyses, keyword flags, power sensitivity, length correlations | `rating_analyses_output.txt` |
| `revision_asr_fareez_wer.py` | Fareez word error rate with speaker labels removed from the reference for every ASR model | `fareez_wer_labels_removed.csv`, `asr_fareez_wer_output.txt` |
| `revision_fareez_metrics.py` | BLEU, ROUGE-L, BERTScore and sentence-embedding similarity per note, against the source transcript | `fareez_automated_metrics.csv` |
| `revision_entity_metrics.py` | MedCAT and scispaCy entity recall, precision and F1 per note | adds entity columns to `fareez_automated_metrics.csv`, `entity_metrics_output.txt` |
| `revision_metric_vs_clinician.py` | Note-level association of each automated metric with the ratings, length-adjusted, with between-model tests and mixed models (round one) | `metric_clinician_correlations.csv`, `metric_between_model_tests.csv`, `metric_by_model.csv`, `metric_clmm_odds_ratios.csv`, `metric_vs_clinician_output.txt` |
| `revision_retrieval_similarity.py` | Retrieval similarity per conversation and its correlation with the ratings | `retrieval_similarity_by_conversation.csv`, `retrieval_similarity_vs_ratings.csv`, `retrieval_similarity_output.txt` |
| `revision_clmm_crossed.R` | Mixed models with rater as a random effect (sensitivity analysis) | `clmm_crossed.csv`, `clmm_crossed_output.txt` |
| `revision_clmm_note_effect.R` | Mixed models with a random intercept for the note as well as the conversation, since three fellows rate each note: model effect within each round and over six models, the odds ratio per SD of each automated metric, and a test of the rater-by-model interaction. Each fit is repeated without the note intercept, which reproduces the Python fits. A fit with a singular Hessian is reported as not estimable | `clmm_note_effect_models.csv`, `clmm_note_effect_metrics.csv`, `clmm_note_effect_interactions.csv`, `clmm_note_effect_output.txt` |
| `revision_cost.py` | Marginal compute cost per encounter and self-hosted total cost of ownership. ASR time is the measured time per Fareez file of Parakeet TDT 1.1B (the deployed model) and of Voxtral Mini 3B, with and without the 120 s that a Modal container stays up after a request. LLM output tokens are the visible answer only, without reasoning tokens | `cost_model.csv`, `cost_output.txt` |
| `revision_round2_metrics.py` | Automated metrics for the two models added in rating round two | `fareez_round2_metrics.csv` |
| `revision_round2_analysis.py` | Merged ratings of both rounds; note-level metric versus rating correlations and mixed models for six models | `round2_ratings_long.csv`, `round2_model_means.csv`, `round2_metric_clinician_correlations.csv`, `round2_metric_clmm_odds_ratios.csv`, `round2_analysis_output.txt` |
| `revision_six_model_analysis.py` | Six-model ratings, repeated-note comparison, Friedman and pairwise tests, mixed models over the six models (no round term), agreement, per-rater results, between-model metric tests | `six_model_output.txt`, `six_model_table.csv`, `six_model_pairwise.csv`, `six_model_clmm.csv` |
| `revision_sota_metrics.py` | Per note, on the full text: untruncated BERTScore precision, recall and F1; chunked embedding similarity with all-MiniLM-L6-v2, BGE-large and S-PubMedBERT; sentence-level NLI entailment and contradiction against the transcript and against the transcript plus chart; and the share of tokens that the default 510-token and 256-token limits discard | `fareez_sota_metrics.csv` |
| `revision_round_stratified_analysis.py` | Model comparisons within each rating round (round one: Friedman, pairwise Wilcoxon and mixed models over four models; round two: paired Wilcoxon and mixed models over two models), tests within each rater, and correlations and mixed-model odds ratios of all 22 automated metrics with the ratings, within each round and pooled | `stratified_model_summary.csv`, `stratified_pairwise.csv`, `stratified_clmm.csv`, `stratified_metric_by_model.csv`, `stratified_metric_tests.csv`, `stratified_metric_correlations.csv`, `stratified_metric_clmm.csv`, `stratified_analysis_output.txt` |
| `revision_beyond_jmir_analyses.py` | SBERT coverage vs. chunk-pooling vs. window-overlap ablation (all-MiniLM-L6-v2), encounter-paired selection agreement with word-count baseline (Rounds 1 and 2), within-model and residualized correlations with the composite, accuracy and completeness (4,000 encounter-clustered bootstraps; `--only residuals` runs this part alone, without a GPU), and 11-model Fareez common-subset ASR WER | `sbert_truncation_control.csv`, `paired_selection_agreement.csv`, `within_model_and_residual_correlations.csv`, `fareez_wer_all11_common.csv` |
| `revision_asr_normalized_wer.py` | WER after the Whisper English text normalizer for all 11 ASR models on PriMock57 and Fareez, from the stored transcripts, with the case-and-punctuation WER beside it, a percentile and a BCa bootstrap interval per model, the median and worst file, and a paired bootstrap between every pair of models with Holm-adjusted P values | `asr_normalized_wer_per_file.csv`, `asr_normalized_wer_summary.csv`, `asr_normalized_wer_pairwise.csv`, `asr_normalized_wer_output.txt` |
| `revision_asr_voxtral_cap.py` | Which Voxtral Mini 3B transcripts stop before the recording ends or end in a loop, and the WER of every model on the recordings where they do not | `asr_voxtral_cap_files.csv`, `asr_voxtral_cap_subset.csv`, `asr_voxtral_cap_output.txt` |
| `revision_ablation_fulltext_metrics.py` | The full-text metrics of `revision_sota_metrics.py` for the 1,513 stored production and ablation summaries of the Fareez n=40 RAG ablation, and the production-versus-cell comparison per model and with models pooled (paired bootstrap over conversations and Wilcoxon), with entity recall and note length tested the same way | in `rag_models/results/fareez/ablations/`: `fareez_ablation_fulltext_metrics.csv`, `ablation_fulltext_means.csv`, `ablation_fulltext_bootstrap_ci.csv`, `ablation_fulltext_output.txt` |
| `revision_ablation_nli_modal.py` | Runs the NLI stage of the script above on a Modal GPU and writes its stage file into the local work directory | a stage file in `--work-dir` |
| `revision_ergo_comparison.py` | Automated metrics of the models the clinicians did not rate, beside the six rated models: Amazon Ergo 1.0 with the study prompt (`amazon-ergo`) and with a 1,000-word limit added to it (`amazon-ergo-1000w`, see `rag_models/models/run_fareez_round2_bedrock.py --word-limit`), Kimi K3.1 Pro with the study prompt (`kimi-k3.1-pro`), and MedGemma 2 26B A4B and E4B with the study prompt (`medgemma-2-26b-a4b`, `medgemma-2-e4b`, see `rag_models/models/run_fareez_local_weights.py`). Mean by model, rank among the six rated models and itself, paired differences over conversations from each rated model and from the unrated models named before it, and the correlation of each metric with the clinician composite on the rated notes | `ergo_metric_means.csv`, `ergo_metric_paired_differences.csv`, `ergo_comparison_output.txt`. Its inputs (`fareez_ergo_metrics.csv` and `fareez_ergo_sota_metrics.csv`, and the same for `ergo_1000w`, `kimi`, `medgemma2_26b` and `medgemma2_e4b`) are written by `revision_round2_metrics.py` and `revision_sota_metrics.py` with `--models <model> --out` |
| `revision_llm_judge.py` | Scores of an LLM judge for the rated notes and, with `--extra-models`, the 40 notes of each model the clinicians did not rate (Amazon Ergo with and without the word limit, Kimi K3.1 Pro, MedGemma 2 26B A4B and E4B). The judge is given the clinician rating instrument and, per note, the transcript, the OpenEMR extract and the note as in the rating packet, with the model hidden. Judges: Claude Opus 5.5, GPT-6.2 Astra and Gemini 4 Neon, each through the API of its own vendor. With `--screen` a judge rates only the 16 screening conversations (a random sample stratified by specialty, seed 2026) | `llm_judge_scores.csv`, `llm_judge_runs.csv`, `llm_judge_screening_set.csv`, and the answers as returned in `llm_judge/raw_{judge}_pass{n}.jsonl` |
| `revision_llm_judge_analysis.py` | Each judge against the three raters: the alternative annotator test, correlation and agreement with the ratings, paired selection, model means, the choice of the closest judge on the screening conversations with a check of that judge on the 24 held-out conversations, test-retest agreement, and the chosen judge's scores for the unrated models. The alternative annotator test is reported twice: as published, with each note as an independent instance, and with a standard error clustered on the conversation (the `clustered` columns) | `llm_judge_alt_test.csv`, `llm_judge_agreement.csv`, `llm_judge_paired_selection.csv`, `llm_judge_model_means.csv`, `llm_judge_unrated_model_differences.csv`, `llm_judge_analysis_output.txt` |

`ratings_long.csv` is the merged round-one rating file (one row per rating, with a `failed_generation` flag). `revision_rating_analyses.py` writes it and the R script reads it.

## Order

```
python scripts/revision_rating_analyses.py --repo .
python scripts/revision_asr_fareez_wer.py --repo .
python scripts/revision_fareez_metrics.py --repo .
python scripts/revision_entity_metrics.py --repo .          # runs the entity evaluator on Modal
python scripts/revision_metric_vs_clinician.py --repo .
python scripts/revision_retrieval_similarity.py --repo . --chroma /path/to/chroma_schema_improved
Rscript scripts/revision_clmm_crossed.R
Rscript scripts/revision_clmm_note_effect.R > rag_models/results/revision/clmm_note_effect_output.txt   # R 4.6 with ordinal 2026.7; about 5 minutes on 12 cores; run after revision_round2_analysis.py and revision_sota_metrics.py
python scripts/revision_cost.py --repo .
python scripts/revision_round2_metrics.py --repo . --models qwen3.8-27b llama-4-scout   # runs the entity evaluator on Modal
python scripts/revision_round2_analysis.py --repo .
python scripts/revision_six_model_analysis.py --repo .       # reads round2_ratings_long.csv; about 15 minutes
python scripts/revision_sota_metrics.py --repo .             # one GPU; about 9 minutes
python scripts/revision_round_stratified_analysis.py --repo . > rag_models/results/revision/stratified_analysis_output.txt   # reads fareez_sota_metrics.csv; about 7 minutes
python scripts/revision_asr_normalized_wer.py --repo . > rag_models/results/revision/asr_normalized_wer_output.txt   # needs jiwer and whisper-normalizer; about 1 minute
python scripts/revision_asr_voxtral_cap.py --repo . > rag_models/results/revision/asr_voxtral_cap_output.txt   # same packages; about 1 minute
python scripts/revision_ablation_fulltext_metrics.py --repo . > rag_models/results/fareez/ablations/ablation_fulltext_output.txt   # one CUDA GPU, about 1 hour; see below without one
python scripts/revision_round2_metrics.py --repo . --models amazon-ergo --out fareez_ergo_metrics.csv   # Amazon Ergo, not rated; runs the entity evaluator on Modal
python scripts/revision_sota_metrics.py --repo . --models amazon-ergo --out fareez_ergo_sota_metrics.csv --transcripts packet   # one GPU; about 3 minutes
python scripts/revision_round2_metrics.py --repo . --models amazon-ergo-1000w --out fareez_ergo_1000w_metrics.csv   # Amazon Ergo with a 1,000-word limit added to the prompt
python scripts/revision_sota_metrics.py --repo . --models amazon-ergo-1000w --out fareez_ergo_1000w_sota_metrics.csv --transcripts packet
python scripts/revision_round2_metrics.py --repo . --models kimi-k3.1-pro --out fareez_kimi_metrics.csv   # Kimi K3.1 Pro, not rated
python scripts/revision_sota_metrics.py --repo . --models kimi-k3.1-pro --out fareez_kimi_sota_metrics.csv --transcripts packet
python scripts/revision_round2_metrics.py --repo . --models medgemma-2-26b-a4b --out fareez_medgemma2_26b_metrics.csv   # MedGemma 2 26B A4B, not rated
python scripts/revision_sota_metrics.py --repo . --models medgemma-2-26b-a4b --out fareez_medgemma2_26b_sota_metrics.csv --transcripts packet
python scripts/revision_round2_metrics.py --repo . --models medgemma-2-e4b --out fareez_medgemma2_e4b_metrics.csv   # MedGemma 2 E4B, not rated
python scripts/revision_sota_metrics.py --repo . --models medgemma-2-e4b --out fareez_medgemma2_e4b_sota_metrics.csv --transcripts packet
python scripts/revision_ergo_comparison.py --repo . --models amazon-ergo amazon-ergo-1000w kimi-k3.1-pro medgemma-2-26b-a4b medgemma-2-e4b --basic fareez_ergo_metrics.csv fareez_ergo_1000w_metrics.csv fareez_kimi_metrics.csv fareez_medgemma2_26b_metrics.csv fareez_medgemma2_e4b_metrics.csv --sota fareez_ergo_sota_metrics.csv fareez_ergo_1000w_sota_metrics.csv fareez_kimi_sota_metrics.csv fareez_medgemma2_26b_sota_metrics.csv fareez_medgemma2_e4b_sota_metrics.csv > rag_models/results/revision/ergo_comparison_output.txt
python scripts/revision_llm_judge.py --repo . --judge claude-opus-5-5 --screen   # once per judge: also gpt-6.2-astra and gemini-4-neon
python scripts/revision_llm_judge.py --repo . --judge claude-opus-5-5 --effort low --screen   # also gpt-6.2-astra: the same judge at low effort, stored as {judge}-low
python scripts/revision_llm_judge_analysis.py --repo .       # section 6 names the judge closest to the clinicians on the screening notes
python scripts/revision_llm_judge.py --repo . --judge gemini-4-neon --extra-models amazon-ergo amazon-ergo-1000w kimi-k3.1-pro medgemma-2-26b-a4b medgemma-2-e4b   # the chosen judge: the held-out notes and the notes of the unrated models
python scripts/revision_llm_judge_analysis.py --repo . > rag_models/results/revision/llm_judge_analysis_output.txt
```

Without a local CUDA GPU, `revision_ablation_fulltext_metrics.py` runs in three steps that share one work directory. The
stored files were computed this way: the BERTScore and embedding stages on Apple MPS in full precision (about 15 minutes),
and the NLI stage on a Modal L40S in half precision (42 minutes).

```
python scripts/revision_ablation_fulltext_metrics.py --repo . --work-dir WORK --stages bertscore,sbert,bge,pubmedbert
modal run scripts/revision_ablation_nli_modal.py --work-dir WORK
python scripts/revision_ablation_fulltext_metrics.py --repo . --work-dir WORK > rag_models/results/fareez/ablations/ablation_fulltext_output.txt
```

## Requirements

- Python: numpy, pandas, scipy for the rating, ASR, correlation, and cost scripts. The metric script also needs nltk,
  rouge-score, bert-score, and sentence-transformers. The retrieval script needs chromadb and sentence-transformers.
  The entity script needs modal and a Modal account.
- `revision_sota_metrics.py` needs torch and transformers and one GPU. It loads its models from the local Hugging Face
  cache only, so download them first: `roberta-large`, `sentence-transformers/all-MiniLM-L6-v2`, `BAAI/bge-large-en-v1.5`,
  `pritamdeka/S-PubMedBert-MS-MARCO`, and `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`. The stored file was
  computed in half precision on an RTX 3090 (24 GB) with torch 2.8.0 and transformers 4.57.6. It reads the transcripts from
  the "Clean Transcripts" folder or, if that is absent, from the round-one rating packet. The stored file was computed from
  the rating packet. The two sources hold the same words with different line spacing, which changes the RoBERTa token
  count, so the untruncated BERTScore differs by up to 0.005 per note between them. `--transcripts packet` reproduces the
  stored BERTScore and embedding columns exactly, and the NLI columns to within 0.0005.
- The rating scripts (`revision_rating_analyses.py`, `revision_round2_analysis.py`, `revision_six_model_analysis.py`,
  `revision_round_stratified_analysis.py`) and `revision_llm_judge_analysis.py` give the same results with a newer numpy,
  scipy or pandas, except that a few values that depend on tie handling or on the optimizer differ in the second or third
  decimal. Gwet's AC2 uses the five points of the scale, and an odds ratio under separation is printed as not estimable.
- `revision_llm_judge.py` needs Python 3.10 or later with the packages `anthropic`, `openai` and `google-genai`, and the key of
  each judge's vendor in the environment or in `rag_models/.env`: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`.
  `--dry` builds the prompts and prints their sizes without calling a model. The analysis script needs only numpy, pandas,
  scipy and krippendorff. A judge reads 9,000 to 16,000 tokens per note and its reasoning is billed as output, so the cost is
  in the reading and not in the scores: about $0.04 per note for Claude Opus 5.5 and GPT-6.2 Astra with the transcript cached,
  and about $0.06 for Gemini 4 Neon at thinking level low, which gave no cache hit. The stored run compared the three judges
  on the 95 rated notes of the screening conversations and ran only the chosen judge on the rest. `llm_judge_runs.csv` has the
  token counts and the cost at list prices. `llm_judge/sensitivity_gemini-4-neon-thinking-high.jsonl`
  holds 43 notes that Gemini 4 Neon also scored at thinking level high. It is the source of the thinking-level comparison in
  [`rag_models/README.md`](../rag_models/README.md#llm-judge) (composite 2.58 at high against 2.98 at low on the same notes).
  Its name does not start with `raw_`, so the judge script leaves it out of `llm_judge_scores.csv` and the analysis does
  not count it as a fourth judge.
- R: package `ordinal` (the crossed model was fitted with ordinal 2026.7.26 on R 4.5.3).
- Transcripts: the Fareez "Clean Transcripts" folder under `openemr_whisper_wer/data/fareez_osce/Data/`, or, if that is
  absent, the reference text stored in `openemr_whisper_wer/results/fareez-groq.csv`.
- Schema library: the Chroma store is derived from credentialed MIMIC-IV notes and is not in git. Keep it outside the
  repo and pass its path with `--chroma`. The retrieval script reads only the diagnosis-list metadata.

## Data handling

No script sends MIMIC-IV text or schema library content to an external model API. The entity evaluator runs
self-hosted scispaCy and MedCAT models in a Modal container and receives only the generated notes and the public Fareez transcripts.
`revision_ablation_nli_modal.py` runs self-hosted retrieval and NLI models in a Modal container. It receives the generated
notes, the Fareez transcripts and the chart extracts in `rag_models/data/fareez_openemr_extracts`, which are in this repository.
Those 40 extracts are MIMIC-IV records with a Synthea layer added and matched by age, sex, diagnosis and LOINC codes.

`revision_llm_judge.py` is the one script here that calls an external model API. For each note it sends the Fareez transcript,
the chart extract from `rag_models/data/fareez_openemr_extracts` and the generated note to the API of the judge's vendor
(Anthropic, OpenAI or Google). It sends no schema library content and no clinician rating.

New scripts write the column `sbert_similarity`. Older files keep `sbert_coherence`; it is the same quantity.

## Full-precision MedGemma-27B

`rag_models/models/medgemma_27b_modal.py` runs `google/medgemma-27b-text-it` in bfloat16 on a Modal A100-80GB over the six
institutional cases. Three passes are in `rag_models/results/institutional/medgemma-27b/run{1,2,3}/`. The 4-bit run is the `medgemma-27b-4bit` row of
`rag_models/results/institutional/institutional_rag_6case.csv`.
