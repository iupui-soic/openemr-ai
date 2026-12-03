# RAG SOAP Note Generation and Evaluation

This folder holds the retrieval-augmented generation (RAG) pipeline that writes a SOAP-format clinical note from a patient-provider transcript and an OpenEMR chart extract, and the evaluations of its notes:

- six institutional cases scored against human-written reference notes, with RAG ablations;
- the Fareez OSCE experiment, in which three physician fellows rated the notes of six models on 40 conversations;
- Amazon Ergo 1.0 on the same 40 conversations, which the fellows did not rate, compared through automated metrics and an LLM judge.

## Pipeline

Every model goes through the same steps.

1. **Schema index.** `pipeline/create_vector_db.py` builds a Chroma store with one document per MIMIC clinical note structure and that note's diseases as metadata. A local instance of MedGemma 27B extracted each structure and removed all patient health information. The store is not in this repository.
2. **Condition.** For the institutional cases, the model that writes the note first names the primary condition in the transcript (at most 20 tokens). For Fareez, the conditions were detected once with Llama 3.3 70B (`pipeline/detect_conditions.py`, stored in `data/fareez_selected_40.json`), so every model retrieves the same schemas.
3. **Retrieval.** The disease strings of the index are encoded with `all-MiniLM-L6-v2`, and the two note structures closest to the detected condition by cosine similarity are retrieved (k=2). The BioBERT vectors stored in the Chroma index are not used at retrieval.
4. **Generation.** The prompt (`SUMMARY_PROMPT_TEMPLATE` in the Fareez runners) holds the transcript, the plain-text OpenEMR extract and the retrieved schemas as a guide to the sections. It asks for narrative prose, prefers the transcript where it conflicts with the chart, and forbids content that is absent from the inputs.
5. **Evaluation.** `evaluation/` computes BLEU, ROUGE-L, SBERT similarity, BERTScore F1, and scispaCy and MedCAT entity recall. The institutional cases are scored against the reference note. The Fareez conversations have no reference note, so the transcript is the reference there.

| Code | Use |
|------|-----|
| `models/*_modal.py` | One runner per model for the institutional cases (three runs each) |
| `models/run_fareez_local.py`, `pipeline/run_fareez_summaries.py` | Fareez notes, round one (Groq models, and MedGemma 4B on Modal) |
| `models/build_fareez_prompts.py`, `models/run_fareez_round2_groq.py`, `models/run_fareez_round2_bedrock.py` | Fareez notes of round two and of Amazon Ergo, from the rebuilt round-one prompts |
| `ablations/` | No-RAG, retrieval depth, embedding, temperature and prompt cells on Fareez |
| `clinician_validation/` | Rating instrument, rating packets and rating analysis |

On the six institutional cases the model means are SBERT 0.507 to 0.820 (0.77 or higher for six of the seven models) and BERTScore F1 0.819 to 0.876 (`results/institutional/institutional_rag_6case.csv`). These are similarities to the reference note, not a measure of clinical quality: on the Fareez notes the default SBERT and BERTScore did not follow the clinician ratings.

<img width="2784" height="1536" alt="Diagram" src="https://github.com/user-attachments/assets/c8244b57-adb2-4e66-a553-8b522c2b1b8f" />

## RAG Ablation Study (Institutional 6-Case Evaluation)

Three ablations were run on the six institutional conversations with every other component held constant, each over 3 independent runs per LLM.

### Design

1. **No-RAG baseline.** Schema retrieval is disabled, so the prompt has no schema guide.
2. **Retrieval-depth sweep.** k ∈ {1, 2, 3, 5} schemas.
3. **Embedding-model substitution.** ClinicalBERT and PubMedBERT replace `all-MiniLM-L6-v2` as the encoder of the disease strings. The Chroma index is not rebuilt, because its stored vectors are not used at retrieval.

`ablations/` holds the configurable runners that repeat these cells on the 40 Fareez conversations (`--mode norag`, `--mode k`, `--mode embed`). There the no-RAG prompt keeps the transcript and the OpenEMR extract.

A **FHIR-context ablation is not applicable**: the generator reads the chart as a plain-text OpenEMR extract, and FHIR resources are used only for clinician display and note write-back. An ablation that removes the chart extract was not run.

### Results

Files in `results/institutional/`:

- `institutional_rag_6case.csv`: RAG on (k=2, all-MiniLM-L6-v2). Table 2 in the paper.
- `institutional_norag_6case.csv`: no-RAG baseline. Table 2b in the paper.
- `ablation_analysis.ipynb`: recomputes the RAG against no-RAG differences quoted below. It reads the two files under their earlier names (`table2_rag_6case.csv`, `table2b_norag_6case.csv`).

The retrieval-depth and embedding findings below are from the original runs. No result file for them is stored here.

### Key findings

- **Disabling retrieval lowered the mean of every metric for every model.** MedCAT recall fell by 0.020 to 0.060, ROUGE-L by 0.005 to 0.050 and BERTScore F1 by 0.020 to 0.060. Some differences are within the variation between three runs (GPT-OSS 120B BLEU went from 0.071 to 0.069). The largest SBERT drops were for LLaMA 3.1 8B (0.780 to 0.653), Qwen3 32B (0.507 to 0.416) and MedGemma 4B (0.773 to 0.693).
- **k=3 and k=5 gave lower quality than k=2.** A higher k pulled in loosely related schemas, and the model blended template language of the wrong organ system. Production setting: **k=2**.
- **ClinicalBERT and PubMedBERT matched all-MiniLM-L6-v2 on retrieval quality** and added 0.92 to 1.32 s of retrieval latency per call. Production embedding: **all-MiniLM-L6-v2**.
- **Inference time is unchanged** when retrieval is disabled (largest difference about 2 s), so generation dominates latency.
- **The Fareez replication did not show these effects.** On the 40 Fareez conversations, with the transcript as reference, the no-RAG, retrieval-depth and embedding cells were within run-to-run noise (`results/fareez/ablations/`, summarized in the [main README](../README.md#rag-ablation-replication-on-fareez-n40)). The six cases have reference notes and remain the more sensitive test. Neither set has a clinician-rated no-RAG arm.

### Reproducing end-to-end

The six institutional transcripts, OpenEMR extracts and reference notes hold institution-specific identifiers from the IU Indianapolis simulation set and are **not** in this repository, so the files in `results/institutional/` are the record of that evaluation. The same pipeline runs end to end on the public Fareez conversations.

## Fareez OSCE Experiment

40 conversations from [Fareez et al.](https://springernature.figshare.com/collections/5545842) (20 RES, 10 MSK, 5 GAS, 4 CAR, 1 DER), each paired with a condition-matched, MIMIC-IV-derived chart (`data/fareez_openemr_extracts/`). Six models wrote notes from identical inputs (`results/fareez/fareez_summaries/<model>/`). Three physician fellows rated 239 notes on six 5-point dimensions with the model hidden (`clinician_validation/clinician_rating_instrument.md`), in two rounds.

The rating tables and automated metrics of the six models are in the [main README](../README.md#fareez-osce-experiment-40-conversations-x-6-models-239-rated-notes). Every analysis script, its command and its output file are listed in [`scripts/README.md`](../scripts/README.md).

## Amazon Ergo 1.0 (Not Rated by the Clinicians)

Amazon Ergo 1.0 (`us.amazon.ergo-1.0` on Bedrock) wrote notes for the same 40 conversations from the same prompts (`models/run_fareez_round2_bedrock.py`). Two sets are stored: `amazon-ergo`, from the unchanged prompt, and `amazon-ergo-1000w`, from the prompt with one added instruction to keep the summary within 1,000 words.

| Model | Words | MedCAT recall | MedCAT precision | SBERT, full text | NLI supported | Clinician composite |
|-------|-------|---------------|------------------|------------------|---------------|---------------------|
| Qwen3.8 27B | 927 | 0.489 | 0.262 | 0.651 | 0.656 | 3.74 |
| GPT-OSS 120B | 1,005 | 0.429 | 0.192 | 0.646 | 0.401 | 3.74 |
| GPT-OSS 20B | 756 | 0.396 | 0.228 | 0.650 | 0.466 | 3.71 |
| Qwen3 32B | 831 | 0.404 | 0.260 | 0.651 | 0.550 | 3.61 |
| MedGemma 4B | 565 | 0.306 | 0.404 | 0.569 | 0.733 | 3.00 |
| LLaMA 4 Scout | 529 | 0.359 | 0.366 | 0.598 | 0.689 | 2.86 |
| Amazon Ergo 1.0 | 1,382 | 0.548 | 0.225 | 0.631 | 0.605 | not rated |
| Amazon Ergo 1.0, 1,000-word limit | 759 | 0.460 | 0.275 | 0.627 | 0.651 | not rated |

Means over 40 conversations with the transcript as reference. NLI supported is the share of note sentences that the transcript supports.

- **Unchanged prompt.** Ergo wrote the longest notes, with the highest entity recall and the second-lowest entity precision.
- **With the limit.** No note exceeds 1,000 words. Recall falls below Qwen3.8 27B (difference -0.029, 95% CI -0.048 to -0.009) and precision rises.
- **Full-text SBERT similarity** follows the clinician composite most closely of these metrics (Spearman rho 0.53 over the rated notes). On it both Ergo sets are below four of the six rated models.

Taken together, the automated metrics place Ergo among the better rated models and show no clear lead. Every metric, its rank and the paired differences are in `results/revision/ergo_comparison_output.txt`.

### How Ergo differs from the rated models

These differences limit what the comparison shows.

- **No clinician rating.** Ergo was added after the fellows had rated the six models. Its place rests on automated metrics, which follow the clinician ratings weakly, and on the LLM judge below.
- **Generation settings.** Ergo does not accept a temperature and always reasons before it answers, with an output limit of 32,768 tokens that includes the reasoning. The rated models ran at temperature 0.3 without reasoning and with a limit of 2,048 or 4,096 tokens, except the two GPT-OSS models (temperature 1, medium reasoning effort, 4,096 tokens).
- **Note length.** The prompt sets no length, and Ergo's notes are 37% longer than those of the longest rated model. Its entity recall fell from 0.548 to 0.460 when the notes were shortened, so part of its recall lead is length.
- **The 1,000-word set used a different prompt.** No rated model was given the word limit, so that row is not a like-for-like comparison.

## LLM Judge

Because the fellows did not rate Ergo, an LLM judge rated the notes with the fellows' instrument (`scripts/revision_llm_judge.py`). A judge is given what a rater was given: the transcript, the chart extract and the note, with the model hidden. It returns the six 1-to-5 scores and never sees a clinician rating.

### Choosing the judge

Three models, two of them at two reasoning settings, were compared on a screening set of 16 conversations (95 rated notes), a random sample stratified by specialty and drawn before any judge was compared with the fellows. The criterion is the advantage probability of the alternative annotator test ([Calderon et al., ACL 2025](https://doi.org/10.18653/v1/2025.acl-long.782)): the share of notes on which the judge is at least as close to the other two fellows as the left-out fellow is, pooled over the six dimensions.

| Judge (reasoning setting) | Advantage probability (95% CI) | Left-out fellow | Dimensions passed | Composite rho | Judge minus fellows | Pairs agree |
|---------------------------|--------------------------------|-----------------|-------------------|---------------|---------------------|-------------|
| Gemini 4 Neon (thinking low) | 0.736 (0.697 to 0.773) | 0.799 | 4 of 6 | 0.53 | -0.32 | 0.73 |
| Claude Opus 5.5 (effort high) | 0.612 (0.580 to 0.645) | 0.852 | 1 of 6 | 0.58 | -0.82 | 0.71 |
| Claude Opus 5.5 (effort low) | 0.595 (0.555 to 0.629) | 0.858 | 0 of 6 | 0.69 | -0.86 | 0.73 |
| GPT-6.2 Astra (effort high) | 0.506 (0.463 to 0.549) | 0.887 | 0 of 6 | 0.41 | -1.00 | 0.59 |
| GPT-6.2 Astra (effort low) | 0.509 (0.467 to 0.554) | 0.889 | 0 of 6 | 0.43 | -0.99 | 0.61 |

Dimensions passed: at epsilon 0.2. Composite rho: Spearman correlation with the clinician composite. Judge minus fellows: mean difference in composite. Pairs agree: of two notes of one conversation, how often the judge prefers the note the fellows preferred (the rule "the longer note is better" scores 0.72).

Gemini 4 Neon was closest to the fellows (0.124 above Claude Opus 5.5, 95% CI 0.082 to 0.171) and went on to rate all 239 notes and both Ergo sets. On the 24 held-out conversations (144 notes), which had no part in the choice, its advantage probability was 0.733 (0.700 to 0.763) against 0.833 for a fellow. It passed on 3 of 6 dimensions, and its pair agreement was 0.79 against 0.65 for the longer-note rule.

Over all 239 notes, the mean quadratic-weighted kappa between Gemini and a fellow, beside the mean between two fellows, is 0.22 and 0.25 for accuracy, 0.51 and 0.50 for completeness, 0.51 and 0.59 for organization, 0.32 and 0.30 for conciseness, 0.44 and 0.48 for clinical utility, and 0.42 and 0.49 for overall quality.

### Scores of Gemini 4 Neon by model

| Model | Accuracy | Completeness | Organization | Conciseness | Clinical utility | Overall quality | Composite | Clinician composite |
|-------|----------|--------------|--------------|-------------|------------------|-----------------|-----------|---------------------|
| Qwen3.8 27B | 3.50 | 4.25 | 4.70 | 3.85 | 3.95 | 3.88 | 4.02 | 3.74 |
| GPT-OSS 120B | 2.08 | 3.78 | 4.53 | 3.10 | 2.82 | 2.68 | 3.16 | 3.74 |
| GPT-OSS 20B | 2.05 | 3.15 | 4.20 | 3.25 | 2.58 | 2.52 | 2.96 | 3.71 |
| Qwen3 32B | 2.22 | 3.42 | 3.88 | 2.45 | 2.98 | 2.68 | 2.94 | 3.61 |
| MedGemma 4B | 2.26 | 2.31 | 3.03 | 2.85 | 2.13 | 2.10 | 2.44 | 3.00 |
| LLaMA 4 Scout | 2.88 | 2.98 | 3.00 | 3.00 | 2.82 | 2.68 | 2.89 | 2.86 |
| Amazon Ergo 1.0 | 4.82 | 5.00 | 5.00 | 3.45 | 4.80 | 4.38 | 4.58 | not rated |
| Amazon Ergo 1.0, 1,000-word limit | 4.82 | 4.92 | 5.00 | 4.53 | 4.97 | 4.88 | 4.85 | not rated |

- **According to this judge Ergo wrote the best notes.** Its composite is 0.55 above Qwen3.8 27B (95% CI 0.45 to 0.66) and higher in 39 of 40 conversations, and 1.4 to 2.1 above the other five models. Claude Opus 5.5, on the 14 conversations where it rated Ergo, puts it 0.61 above Qwen3.8 27B (0.39 to 0.82).
- **The word limit raised the judge's scores.** The composite is 0.28 higher than with the unchanged prompt (0.21 to 0.35). Conciseness rises by 1.07 and overall quality by 0.50, accuracy is unchanged, and completeness goes from 5.00 to 4.92. With the limit Ergo is above Qwen3.8 27B in all 40 conversations (0.83, 0.74 to 0.93).

### Limits of the judge

- **It does not replace a fellow.** On the held-out notes Gemini was further from the fellows than a fellow was (0.733 against 0.833), and it is stricter than they are by 0.38 on the composite.
- **It favours the round-two models.** After its mean difference is removed, it scores Qwen3.8 27B 0.66 and LLaMA 4 Scout 0.40 higher than the fellows did, and the four round-one models 0.18 to 0.38 lower. A judge that leans toward newer models may lean toward Ergo too.
- **Ergo's scores are outside the range that was checked.** They are near the top of the scale (4.8 to 5.0 on five dimensions with the limit), and the fellows gave no model a composite above 3.74. The automated metrics do not show the same lead. Only fellows rating Ergo notes would settle its place.
- **One pass, one setting.** Each judge rated each note once, so there is no test-retest estimate. Gemini ran at its low thinking level to limit cost. Claude Opus 5.5 at low effort had the highest composite rho on the screening notes (0.69), which was seen after the choice.

Scores, runs and analyses are in `results/revision/` (`llm_judge_*.csv`, `llm_judge_analysis_output.txt`). The runs in `llm_judge_runs.csv` cost about $37 at list prices. Commands are in [`scripts/README.md`](../scripts/README.md).
