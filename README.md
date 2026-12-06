# openemr-ai

Artificial Intelligence tooling for OpenEMR. This branch holds the research experiments. The deployed SMART on FHIR application is described on the [`main`](../../tree/main) branch. The experiments fall into three separate research areas. Each has its own code and its own data, and results from one area should not be read as part of another.

| Research area | What it studies | Code | Data |
|---|---|---|---|
| **1. Ambient listening and summarization** | Patient-provider conversation to transcript (ASR), transcript to SOAP note (retrieval-augmented LLM), and blinded clinician rating of the notes | `openemr_whisper_wer/`, `rag_models/`, `smart-ambient-listening/`, `scripts/revision_*` | See the data table below |
| **2. CQL clinical decision support (CQL-CDS)** | Whether LLMs can tell if an ELM JSON rule correctly implements a clinical practice guideline | `cdr_elmjson_validator/` | 41 hand-curated ELM JSON cases built from published guidelines. No patient data |
| **3. Automated coding** | Multi-label CPT and ICD-10-CM coding of clinical notes | `coding_bench/` | MDACE Profee annotations over MIMIC-III notes |

### Data used in the ambient listening and summarization work

| Experiment | Data | What is used |
|---|---|---|
| ASR word error rate | Six institutional conversations recorded at IU Indianapolis | Audio and reference transcripts |
| ASR word error rate | Kaggle Medical Speech, Transcription, and Intent | Short single-speaker utterances |
| ASR word error rate | PriMock57 | 57 mock primary care consultations, audio |
| ASR word error rate | Fareez OSCE | 272 simulated interviews, audio |
| Note schema library, built once offline | 1,000 MIMIC-IV notes | Structure-only outlines (section, test and diagnosis names, with no values, dates or narrative), extracted with a locally hosted MedGemma-27B. Not redistributed here |
| Seven-model reference-based note evaluation | Six institutional cases | Transcript, OpenEMR chart extract and a manually written reference SOAP note |
| Blinded clinician evaluation and automated metrics | 40 of the 272 Fareez OSCE conversations | Gold speaker-labelled transcript (not ASR output), a paired chart from the OpenEMR training instance (a de-identified MIMIC-IV-derived record, matched on condition) and two retrieved note outlines |
| RAG ablations | The six institutional cases and the 40 Fareez conversations | Same inputs with one factor changed |

MIMIC-IV has two roles: its notes supply the structure of the generated note, and MIMIC-IV-derived records in the OpenEMR training instance supply the chart paired with each Fareez conversation. The conversations themselves come from the institutional recordings and from Fareez OSCE. The OpenEMR training instance holds 11,030 patients: MIMIC-IV-derived records, Synthea-generated records added on top, and the six institutional case records.

## Ambient listening: ASR Model Evaluation (Word Error Rate)

Eleven ASR models, and stored Whisper Edge transcripts, on four datasets:

1. **Institutional**: 6 simulated doctor-patient conversations recorded at IU Indianapolis
2. **Kaggle**: [Medical Speech, Transcription, and Intent](https://www.kaggle.com/datasets/paultimothymooney/medical-speech-transcription-and-intent) (385 short utterances, `validate` split)
3. **PriMock57**: 57 mock primary care consultations from [PriMock57](https://github.com/babylonhealth/primock57) (about 9 hours, real clinicians, stereo doctor and patient channels mixed)
4. **Fareez OSCE**: 272 simulated OSCE interviews from [Fareez et al.](https://springernature.figshare.com/collections/5545842) (51.9 hours, 5 specialties, mono)

Run commands, the provenance of every value and run-to-run variation are in [`openemr_whisper_wer/README.md`](openemr_whisper_wer/README.md). Per-file results are in `openemr_whisper_wer/results/`, and the [WER evaluation workflow](../../actions/workflows/wer-evaluation.yml) commits the institutional and Kaggle scores there on each run.

### WER (%) with case and punctuation removed

Bold = lowest in that column.

| Model | GPU used | Institutional (n=6) | Kaggle (n=385) | PriMock57 (n=57) | Fareez OSCE (n=270) |
|-------|----------|:-------------------:|:--------------:|:----------------:|:--------------------:|
| Voxtral Mini 3B (Mistral)          | L40S ‖                | **6.51** ¶ | 15.20     | 25.63 ◊        | 12.94 ◊             |
| Qwen3-ASR-1.7B (Alibaba)           | A10G                  | 7.24      | 13.22      | **14.66**      | 14.55               |
| Granite Speech 5.0 2B (IBM) #      | A10G                  | 7.58      | 14.41      | 19.75          | 13.54               |
| Parakeet TDT 1.1B (NVIDIA)         | A100, A10G for Kaggle | 8.30      | 16.28      | 17.06          | 14.19 †             |
| Parakeet TDT 0.6B v2 (NVIDIA)      | A10G ‖                | Not run   | 14.57      | 18.16          | **12.51** †         |
| Groq Whisper v3 Turbo              | None (Groq API)       | 8.48      | 15.05      | 18.87          | 13.61               |
| Canary 1B-v2 (NVIDIA)              | A10G                  | 8.58      | 15.05      | 21.54          | 15.25               |
| Whisper Edge                       | Not recorded          | 9.93      | 35.01      | Not run        | Not run             |
| Whisper Large v3 Turbo (OpenAI)    | A100, A10G for Kaggle | 13.88     | 14.20 ¤    | 18.69 ¤        | 13.39 ¤             |
| Ishiki ASR 1.0 (Ishiki Labs) §     | L40S                  | 15.06     | **10.98**  | 22.17          | 20.83               |
| Whisper Large v3 (OpenAI)          | A100, A10G for Kaggle | 17.11 ‡   | 14.85 ¤    | 18.36 ¤        | 13.47 ¤             |
| MedASR (Google)                    | A10G                  | 43.94     | 39.25      | 64.59          | 43.95               |

- † 250 of 270 files. 20 long recordings failed with GPU out-of-memory errors.
- ‡ One recording (`gerd`) scored 54.65% with 360 inserted words and no deletions, a repetition loop. The other five average 9.61%. Earlier versions of this table gave 13.26%, which a bug in `whisper_wer.py` had produced with Whisper Large v3 Turbo.
- ¶ Earlier versions gave 5.71%. That run (`run_voxtral_institutional.py`) scored Voxtral against the Whisper Edge transcripts instead of the reference transcripts. It is now scored against the reference like every other model, and its transcripts from the earlier run score 6.63% against the same reference.
- ‖ The GPU of the Modal runs. Voxtral Mini 3B's PriMock57 and Fareez values and Parakeet TDT 0.6B v2's PriMock57 value are from local scripts on an RTX 6000 Ada (48 GB, the same class of GPU as an L40S). Parakeet TDT 0.6B v2's Fareez value is from the Modal run on a 40 GB A100.
- ◊ From a rerun on 2026-12-06. The first transcripts were made with a limit of 2,048 new tokens per recording, which cut 14 of the 57 PriMock57 transcripts and 28 of the 270 Fareez transcripts short. The limit now scales with the length of the recording. All 28 Fareez transcripts are complete, and the Fareez value fell from 13.87 to 12.94. On PriMock57 12 of the 14 are complete and score lower. The other two are recordings where the model stops transcribing and loops, as it did under the old limit: in one it writes "um" 2,327 times, and in the other the doctor asks the patient to start counting and the transcript counts upward to the limit. The longer limit makes both loops longer (300.6% and 126.9%), so the PriMock57 mean went from 25.15 to 25.63. The median is 19.35, and on the other 55 recordings the mean is 18.79, sixth of the eleven models on those files. Of the 285 transcripts that were complete before, 282 are word for word the same. The first transcripts are no longer in the tree (git history, commit `d2583b2`), and the comparison is in `rag_models/results/revision/asr_voxtral_cap_output.txt`.
- ¤ From reruns on 2026-12-06 that decode each recording in sequence with the loop guards of the model card and the language set to English (`whisper_wer.py --loop-guards`). The first runs cut each recording into 30 s chunks, decoded the chunks in batches and let the model guess the language. Their files are no longer in the tree. They are in the git history (commit `d2583b2` holds the first Whisper Large v3 Turbo files and `6d35c44` the first Whisper Large v3 files).
  - **Whisper Large v3 Turbo** first scored 23.88 on Kaggle, 21.00 on PriMock57 and 19.03 on Fareez. On Fareez those transcripts had 32,231 inserted words against 11,173 now, 15 of the 270 files scored above 30% and none does now, and 263 files score lower. On Kaggle one 12-word utterance scored 3,666.7% (432 inserted words, a repetition loop). It now scores 150%, and the median over the 385 files is 7.14% in both runs.
  - **Whisper Large v3** first scored 19.35 on Kaggle, 22.28 on PriMock57 and 17.80 on the 83 Fareez files it completed before a Modal billing limit stopped the run. It now has all 270 Fareez files. On those 83 files it scores 13.29 (81 lower, 2 higher, 8,499 inserted words then and 3,095 now). On PriMock57 the worst recording went from 71.4% to 27.0% and the inserted words from 5,235 to 1,320. On Kaggle 30 utterances scored 90% or more in the first run and 6 do now, and the median is 5.88% in both.
  - **The language setting matters on Kaggle.** A first pass of the rerun did not set the language, and Whisper Large v3 answered 23 accented utterances in Malay, Hindi or Punjabi (Turbo 3), each scored at about 100%. That pass gave 21.98 for Whisper Large v3 and 14.91 for Turbo. The first runs did not set the language either, and their Kaggle files hold no text, so the same cause is likely there and cannot be checked. On PriMock57 and Fareez the setting changed no Turbo transcript.
  - Both reruns are within 0.9 points of Groq Whisper v3 Turbo, the Turbo model through the Groq API, on all three datasets (15.05, 18.87 and 13.61). The institutional values of both models are from the first runs: those recordings are reached only by the WER workflow, which has not been run again.
- § Ishiki ASR 1.0 is seven open speech models in one 13.3 B-parameter checkpoint, with a router that merges their outputs. It returns text that is already normalized, for example "i have" for "I've" and "3" for "three". This table removes only case and punctuation, so it counts each of those rewrites as an error. The next table scores it like for like.
- \# Granite Speech cuts long recordings at quiet points into pieces of at most 100 s.
- **Fareez references.** The "D:" and "P:" speaker labels are removed from every reference, and two references with text-encoding errors are excluded, which leaves 270 of 272 files. Earlier versions removed the labels for Voxtral only, which inflated the WER of every other model. Those values (for example 14.50% for Voxtral) are superseded.
- **Six recordings are few.** Repeated runs moved Granite Speech between 7.06 and 7.66 on the institutional set, so a difference of about half a point between two models there is within run-to-run variation.

### WER (%) after text normalization

WER after the Whisper English text normalizer is applied to both the reference and the transcript (numbers as digits, contractions expanded, fillers such as "um" dropped). Normalization changes every model's WER, so these values are not comparable with the table above. Every model was scored again from the stored transcripts (`scripts/revision_asr_normalized_wer.py`). The interval is a bootstrap over files. "Rank" is the model's rank in the table above, then its rank after normalization.

| Model | PriMock57 (n=57) | 95% CI | Rank | Fareez OSCE | 95% CI | Files | Rank §§ |
|-------|:----------------:|:------:|:----:|:-----------:|:------:|:-----:|:-------:|
| Ishiki ASR 1.0 | **11.62** | 11.01 to 12.25 | 9 → 1 | **8.49** | 8.20 to 8.77 | 270 | 10 → 1 |
| Qwen3-ASR-1.7B | 11.64 | 10.56 to 13.10 | 1 → 2 | 10.26 †† | 8.83 to 12.85 | 270 | 8 → 7 |
| Parakeet TDT 1.1B | 12.85 | 12.12 to 13.58 | 2 → 3 | 11.04 | 10.72 to 11.37 | 250 | 7 → 9 |
| Parakeet TDT 0.6B v2 | 13.45 | 12.64 to 14.28 | 3 → 4 | 9.79 | 9.52 to 10.06 | 250 | 1 → 3 |
| Whisper Large v3 ¤ | 14.14 | 13.30 to 15.01 | 4 → 5 | 9.63 | 9.38 to 9.88 | 270 | 4 → 2 |
| Whisper Large v3 Turbo ¤ | 14.34 | 13.42 to 15.26 | 5 → 6 | 9.88 | 9.62 to 10.13 | 270 | 3 → 4 |
| Groq Whisper v3 Turbo | 14.66 | 13.81 to 15.52 | 6 → 7 | 10.28 | 10.02 to 10.54 | 270 | 6 → 6 |
| Granite Speech 5.0 2B | 15.14 | 14.23 to 16.09 | 7 → 8 | 10.86 | 10.60 to 11.12 | 270 | 5 → 8 |
| Voxtral Mini 3B ◊ | 15.83 ‡‡ | 13.73 to 18.58 | 10 → 9 | 10.15 | 9.89 to 10.41 | 270 | 2 → 5 |
| Canary 1B-v2 | 17.30 | 15.84 to 19.02 | 8 → 10 | 12.49 | 11.98 to 13.04 | 270 | 9 → 10 |
| MedASR | 65.98 | 62.99 to 68.91 | 11 → 11 | 41.56 | 39.72 to 43.40 | 270 | 11 → 11 |

- §§ Fareez ranks use the 250 files that all eleven models completed, so they can differ from the order of the means, which use every file a model completed.
- †† One recording (`MSK0008`) scored 333%: 5,559 transcribed words for a reference of 1,417 words, a repetition loop. It accounts for the wide interval. The median over files is 8.84. The intervals in this table are percentile bootstrap intervals. A bias-corrected (BCa) interval, which allows for that one file, is 8.97 to 16.04 for this cell. For the other cells it is within 0.4 points of the percentile interval, except on PriMock57 for Qwen3-ASR-1.7B (10.75 to 13.86) and Voxtral Mini 3B (14.09 to 19.88). Both are in `asr_normalized_wer_summary.csv`.
- ‡‡ The worst recording scored 63.2%, and the median over files is 14.64. The two looping recordings (◊ above) weigh much less here than in the first table, because the normalizer drops "um" and merges the run of counted numbers into one token: they score 63.0% and 63.2% here against 300.6% and 126.9% there. On the other 55 recordings Voxtral scores 14.11, fifth of eleven.

The institutional and Kaggle result files of the WER workflow hold scores only, with no text, so only three models have a normalized score there: Ishiki ASR 1.0 (4.91 and 10.05), Qwen3-ASR-1.7B (5.32 and 12.75) and Granite Speech 5.0 2B (5.97 and 13.59). Two other sets of transcripts are stored and have not been scored this way: Parakeet TDT 0.6B v2 on Kaggle and Whisper Edge.

### GPU and cost

Four models recorded how fast they ran on the PriMock57 and Fareez recordings (8.6 and 51.9 hours of audio). Cost is at Modal's on-demand prices of 2026-11-26.

| Model | GPU | Speed (times real time) | Peak GPU memory | GPU cost per hour of audio |
|-------|-----|:-----------------------:|:---------------:|:--------------------------:|
| Granite Speech 5.0 2B     | A10G | 59 to 74 | 7.3 GiB      | about $0.02      |
| Ishiki ASR 1.0            | L40S | 53 to 58 | 34.5 GiB     | about $0.04      |
| Qwen3-ASR-1.7B            | A10G | 18 to 20 | 20.6 GiB     | about $0.06      |
| Voxtral Mini 3B           | Local RTX 6000 Ada | 19 to 26 | Not recorded | $0.07 to $0.10 at the L40S price |

These figures count transcription time only. Starting a container, loading the model and idle time add to the bill. Voxtral was timed one recording at a time and the other three in batches, so the speeds are not like for like. Its figures are from a timing pass on 2026-12-06 with one process on each GPU and the token limit scaled to the recording (`openemr_whisper_wer/results/voxtral-mini-timing.csv`). That pass gave the same 329 transcripts as the rerun (◊ above). The first run, with the 2,048-token limit, gave 21 to 27. Ishiki ASR 1.0's weights alone are 24.8 GiB, so it does not fit a 24 GB GPU.

### Key findings

- **No model is best on every dataset when only case and punctuation are removed.** Voxtral Mini 3B is lowest on the institutional recordings (6.51%), Ishiki ASR 1.0 on Kaggle (10.98%), Qwen3-ASR-1.7B on PriMock57 (14.66%) and Parakeet TDT 0.6B v2 on Fareez OSCE (12.51% on the 250 files it completed, which are the files that all eleven models completed, and it is first on them).
- **The ranking depends on the text normalization.** After the Whisper normalizer, Ishiki ASR 1.0 is lowest on PriMock57 (11.62%) and on Fareez (8.49%), having ranked 9th and 10th before it, because its output is already normalized. On Fareez a paired bootstrap over files separates it from every other model, also after Holm adjustment (1.14 points below Whisper Large v3, 95% CI 0.99 to 1.29). On PriMock57 it is not separated from Qwen3-ASR-1.7B (difference 0.01 points, 95% CI -1.24 to 0.74).
- **Most differences between models are larger than the file-to-file variation.** The paired bootstrap separates 48 of 55 model pairs on PriMock57 and 44 of 55 on Fareez, and 44 and 43 after Holm adjustment over the 55 pairs. On PriMock57 the adjustment removes four pairs: three that are adjacent in the ranking (Qwen3-ASR-1.7B and Parakeet TDT 1.1B, Whisper Large v3 Turbo and Groq Whisper v3 Turbo, Groq Whisper v3 Turbo and Granite Speech 5.0 2B), and Qwen3-ASR-1.7B and Parakeet TDT 0.6B v2. On Fareez it removes Whisper Large v3 and Parakeet TDT 0.6B v2. All 55 comparisons per dataset are in `rag_models/results/revision/asr_normalized_wer_*`.
- **The deployed transcription service runs Parakeet TDT 1.1B** on an A10G GPU (`smart-ambient-listening/transcription-service/modal_asr.py`). Any benchmarked model can be substituted without changes elsewhere.
- **Parakeet TDT 0.6B v2** has lower Fareez WER than its 1.1B parent (12.51% against 14.19% on the same 250 files; 9.79% against 11.04% after normalization) at about half the parameter count. On PriMock57 the 1.1B model is lower (17.06% against 18.16%).
- **Voxtral Mini 3B** takes about 26 s per Fareez file on an L40S-class GPU, against 1 to 3 s for the Parakeet models. On Fareez, where every transcript is now complete, it is second on the 250 common files with case and punctuation removed (12.93%) and fifth after normalization (10.14%). On PriMock57 it has the highest WER of the general-purpose models with case and punctuation removed (25.63%), and that is two recordings where it loops (◊ above): on the other 55 it is sixth of eleven (18.79%). After normalization, which removes most of what the two loops add, it is ninth (15.83%).
- **How a long recording is decoded matters as much as the model.** Decoded in 30 s chunks, as in the first runs, Whisper Large v3 Turbo scored 19.03% on Fareez and Whisper Large v3 22.28% on PriMock57. Decoded in sequence with the model card's loop guards, the same weights score 13.39% and 18.36% (¤ above), and on the files all eleven models completed the two Whisper models are third and fourth on Fareez and fourth and fifth on PriMock57 with case and punctuation removed. After normalization Whisper Large v3 is second on Fareez (9.63%), behind Ishiki ASR 1.0, and it is not separated from Parakeet TDT 0.6B v2 after Holm adjustment (0.18 points lower, 95% CI 0.05 to 0.30).
- **Whisper Large v3 and its Turbo distillation are close.** On PriMock57 they are not separated after normalization (14.14% against 14.34%, difference 0.19 points, 95% CI -0.08 to 0.48). On Fareez Large v3 is 0.25 points lower after normalization (95% CI 0.16 to 0.33) and 0.08 points higher with only case and punctuation removed. On Kaggle Turbo is lower (14.20% against 14.85%). The decoding time of the reruns was not recorded.
- **Every value is a mean of per-file WER**, so a few files can move it a long way: two looping recordings add 6.8 points to Voxtral Mini 3B on PriMock57 (◊ above). The corpus-level WER, all errors over all reference words, is in the `wer_norm_pooled` column of `asr_normalized_wer_summary.csv`. On PriMock57 and Fareez it changes no model's normalized rank by more than one place.
- **Groq Whisper v3 Turbo** completed every file and is within 4.3 percentage points of the lowest WER on every dataset.
- **MedASR**, a Conformer pre-trained for medical dictation, has the highest WER on every dataset (39.25% to 64.59%), and it is the one model that normalization does not help on PriMock57 (64.59 to 65.98).

## Ambient listening: SOAP Note Generation and Blinded Clinician Evaluation

A retrieval-augmented pipeline writes a SOAP-format note from a doctor-patient transcript and an OpenEMR chart extract. The model first names the primary condition, the two closest note outlines are retrieved from a ChromaDB index of MIMIC-IV note structures (`all-MiniLM-L6-v2`, k=2), and the outlines guide the sections of the generated note. Pipeline details, the LLM judge study and its quirks are in [`rag_models/README.md`](rag_models/README.md). The analysis scripts and their outputs are listed in [`scripts/README.md`](scripts/README.md).

There are two evaluations:

- **Six institutional cases, seven models, against a written reference note.** MedGemma 4B-IT, MedGemma 27B (4-bit), Llama 3.1 8B and Qwen3 32B on a Modal A10G, and GPT-OSS 20B, GPT-OSS 120B and Llama 4 Scout through the Groq API, three runs each. Model means are SBERT 0.507 to 0.820 and BERTScore F1 0.819 to 0.876. These are similarities to the reference note, not a measure of clinical quality. Full-precision MedGemma 27B (bfloat16, A100-80GB, three passes) is within 0.013 of the 4-bit run on every metric (`rag_models/results/institutional/medgemma-27b/`).
- **40 Fareez conversations, six models, rated blind by three physician fellows.** This is the main experiment and the rest of this section.

### Fareez OSCE Experiment (40 Conversations x 6 Models, 239 Rated Notes)

**Dataset**: 40 conversations from [Fareez et al.](https://springernature.figshare.com/collections/5545842) across 5 specialties (20 RES, 10 MSK, 5 GAS, 4 CAR, 1 DER). Each is paired with a condition-matched, MIMIC-IV-derived chart from the OpenEMR training instance. The reference for automated metrics is the transcript, because Fareez has no reference notes.

**Design**: All models use the same pre-detected conditions (Llama 3.3 70B) for schema retrieval, so the generating model is the only variable.

| Model | Size | Infrastructure | Summaries | Avg Time | Avg Chars |
|-------|------|----------------|-----------|----------|-----------|
| GPT-OSS 120B | 120B | Groq (reasoning API) | 40/40 | 5.4s | 7,072 |
| Qwen3 32B | 32B | Groq API | 40/40 | 4.3s | 5,568 |
| GPT-OSS 20B | 20B | Groq (reasoning API) | 40/40 | 2.9s | 5,275 |
| MedGemma 4B-IT | 4B | Modal (A10G GPU) | 39/40 | 44.5s | 2,741 |
| Qwen3.8 27B (round two) | 27B | Groq API | 40/40 | 8.9s | 6,290 |
| LLaMA 4 Scout (round two) | 17B | Amazon Bedrock | 40/40 | 5.5s | 3,421 |

**Clinician evaluation**: 3 physician fellows (GI, IR, ER) independently rated the notes on 6 dimensions with 5-point Likert scales adapted from PDQI-9 and QNOTE, with the model hidden. Round one covered four models (159 notes, 477 ratings; the one failed MedGemma 4B generation, MSK0037, is excluded). Round two, several months later, added Qwen3.8 27B and LLaMA 4 Scout (80 notes, 240 ratings) and repeated 15 unmarked round-one notes per rater. The total is 239 notes and 717 ratings.

#### Clinician Rating Results (Mean (SD), 5-point Likert)

| Model | Round | Ratings | Accuracy | Completeness | Organization | Conciseness | Clinical Utility | Overall Quality | Composite |
|-------|:-----:|---------|----------|--------------|--------------|-------------|------------------|-----------------|-----------|
| GPT-OSS 120B | 1 | 120 | 2.70 (0.90) | 4.14 (0.57) | 5.00 (0.00) | 3.64 (0.99) | 3.54 (0.88) | 3.44 (0.86) | 3.74 |
| GPT-OSS 20B | 1 | 120 | 2.62 (0.92) | 3.92 (0.64) | 5.00 (0.00) | 3.92 (0.78) | 3.47 (0.85) | 3.35 (0.86) | 3.71 |
| Qwen3 32B | 1 | 120 | 2.50 (0.90) | 3.83 (0.62) | 4.94 (0.27) | 3.70 (0.71) | 3.42 (0.91) | 3.29 (0.90) | 3.61 |
| MedGemma 4B | 1 | 117 | 2.41 (0.79) | 3.02 (0.68) | 3.98 (1.02) | 3.39 (1.21) | 2.66 (0.81) | 2.55 (0.90) | 3.00 |
| Qwen3.8 27B | 2 | 120 | 2.85 (0.83) | 4.22 (0.46) | 4.88 (0.33) | 3.28 (0.68) | 3.67 (0.80) | 3.54 (0.68) | 3.74 |
| LLaMA 4 Scout | 2 | 120 | 2.10 (0.59) | 3.11 (0.46) | 3.67 (0.92) | 3.21 (0.73) | 2.58 (0.57) | 2.52 (0.53) | 2.86 |

How to read this table:

- **Compare models within a round, not across rounds.** Of the 270 repeated scores in round two, 266 were identical to round one (all 90 for two of the three raters). That is more than independent re-rating would give at the agreement levels below, so the repeats are not treated as a check of whether the raters became stricter or more lenient between rounds. The primary comparisons are within each round (`scripts/revision_round_stratified_analysis.py`), and the six-model pooled analysis is exploratory.
- **Round one (four models, Friedman test over 39 complete conversations):** the models differed on organization (W=0.94), completeness (W=0.74), clinical utility (W=0.42) and overall quality (W=0.39), all P<.001, and on conciseness (W=0.12, P=.002). They did not differ on accuracy (W=0.04, P=.16).
- **Round two (two models, paired Wilcoxon over 40 conversations):** Qwen3.8 27B was rated above LLaMA 4 Scout on five dimensions (differences of 0.75 to 1.21 points, each adjusted P<.001) and not on conciseness (+0.07, P=.69).
- **Pooled over both rounds (exploratory):** Friedman over six models gives P<.001 on all six dimensions (organization W=0.88, completeness 0.77, clinical utility 0.52, overall quality 0.51, conciseness 0.32, accuracy 0.26). The four highest composites (3.61 to 3.74) are not separated from each other, and MedGemma 4B (3.00) and LLaMA 4 Scout (2.86) are below them.
- **Mixed models that allow for three ratings of one note agree.** Cumulative link mixed models with a random intercept for the note as well as the conversation (`scripts/revision_clmm_note_effect.R`) give the same result for every comparison above: the model effect is significant wherever the tests above find it (round-one accuracy P=.04 in the mixed model, where the Friedman test gives P=.16) and not for round-two conciseness (P=.52). The note intercept lowers the test statistics by 19% to 55%. Round-one organization cannot be fitted, because both GPT-OSS models scored 5 on every rating. For the automated metrics the odds-ratio intervals become a median of 1.3 to 1.4 times as wide, and of 374 metric-by-dimension fits 10 lose P<.05 and 9 gain it.
- **Accuracy was the weakest dimension for every model** (2.10 to 2.85 of 5), so generated notes need physician review.
- **Agreement between raters** (239 notes): Gwet's AC2 was 0.71 to 0.93 across dimensions and Krippendorff's alpha 0.04 to 0.51. AC2 is high partly because scores cluster in a narrow range. Alpha shows that the raters agreed much less on which notes were better. Per-round and pairwise values are in `rag_models/results/revision/six_model_output.txt`.

#### Preference and Fact

The six dimensions are not one kind of judgment, and the composite averages over both kinds.

- **Organization, conciseness, clinical utility and overall quality are preferences.** Clinicians document differently even within one specialty. In primary care, more of the variation in what is documented and in the time spent documenting lies between individual physicians than between practices or health systems ([Cohen et al., 2019](https://doi.org/10.1007/s11606-019-05025-3); [Overhage et al., 2024](https://doi.org/10.1055/s-0044-1782228)). The raters here differed in the same way on what a good note looks like, so disagreement between them on these dimensions is read as variation in practice and not rater error. A result on them means "these three fellows preferred", and the three come from different specialties (GI, IR, ER).
- **Completeness and accuracy are closer to fact.** Completeness asks whether clinically relevant content of the transcript is missing. Accuracy, as the instrument defines it, asks whether the note is factually consistent with the transcript and the chart. Both can in principle be checked against the sources.
- **The low agreement on accuracy is not only a matter of taste.** In round one, where the four models did not differ on accuracy, alpha for accuracy was 0.10. In round two, where the two models did differ, it was 0.47, and each of the three raters separately rated Qwen3.8 27B above LLaMA 4 Scout on accuracy (+1.15, +0.55 and +0.55, each P<.001). The raters converged when there was a difference to find. A Likert score for accuracy is still a coarse instrument, because each rater catches a different subset of the errors in a note.

Claims in this README are therefore made on single dimensions where possible, and the composite is a summary.

#### Automated Metrics (40 Conversations, transcript as reference)

| Model | BLEU | ROUGE-L | SBERT Similarity | BERTScore F1 | MedCAT Entity Recall | Avg Words |
|-------|------|---------|------------------|--------------|----------------------|-----------|
| Qwen3.8 27B | 0.025 | 0.143 | 0.504 | 0.803 | 0.489 | 927 |
| GPT-OSS 120B | 0.011 | 0.115 | 0.511 | 0.799 | 0.429 | 1,005 |
| GPT-OSS 20B | 0.009 | 0.118 | 0.529 | 0.799 | 0.396 | 756 |
| Qwen3 32B | 0.015 | 0.129 | 0.491 | 0.802 | 0.404 | 831 |
| MedGemma 4B | 0.011 | 0.145 | 0.506 | 0.801 | 0.306 | 565 |
| LLaMA 4 Scout | 0.014 | 0.147 | 0.534 | 0.807 | 0.359 | 529 |

What these metrics do and do not measure (Spearman rho over the 239 rated notes, from `rag_models/results/revision/stratified_metric_correlations.csv`):

- **Overlap and default embedding metrics did not follow the ratings.** LLaMA 4 Scout had the highest BERTScore F1, SBERT similarity and ROUGE-L and the lowest composite rating. At the note level BERTScore F1 was unrelated to the composite (rho -0.06, 95% CI -0.22 to 0.10).
- **Part of that is truncation.** The default BERTScore and SBERT read only the first 510 and 256 tokens of each text. Default SBERT had rho 0.01 with the composite and full-text SBERT 0.53.
- **Entity recall measures omission.** MedCAT entity recall followed rated completeness (rho 0.54, 95% CI 0.43 to 0.65; 0.36 after adjusting for note length). It counts the clinical terms of the transcript that reappear in the note, which is what completeness asks.
- **Most of that association is between models.** The models that kept more terms were the models rated more complete. Among the notes of one model, MedCAT recall had rho -0.11 to 0.27 with rated completeness. With model, conversation and note length all removed it was 0.25 (95% CI 0.09 to 0.38), and scispaCy entity recall 0.32 (0.19 to 0.44). Full-text SBERT and the composite fall from 0.53 to 0.09 (-0.07 to 0.26) under the same adjustment. So these metrics separate models much better than they rank the notes of one model (`rag_models/results/revision/within_model_and_residual_correlations.csv`).
- **Entity recall does not measure error.** Its association with rated accuracy was 0.26, and 0.17 after adjusting for note length (95% CI -0.02 to 0.34). A note that reverses a negation or adds a finding that was never stated keeps or raises its recall. Entity precision and F1 favored the shortest notes.
- **No metric here is a usable measure of accuracy.** The NLI measures, which were built for it (the share of note sentences supported or contradicted by the transcript, with and without the chart), had rho between -0.08 and -0.01 with rated accuracy. The highest of the 22 metrics was full-text SBERT at 0.38.

So an automated score can say which model kept more of the conversation's clinical content, and less reliably which of one model's notes did. It cannot say whether the note is right, and it cannot say which note a clinician would prefer.

#### LLM Judge and Two Unrated Models

Gemini 4 Neon scored all 359 notes with the fellows' instrument and the same blinded material. Three judges were compared with the alternative annotator test on a 95-note screening set drawn beforehand. That test compares a judge with a left-out fellow and not with the fellows' mean, which matters when the fellows themselves differ. Gemini 4 Neon was closest, and on the 144 held-out notes its advantage probability was 0.733 against 0.833 for a fellow. It was closest because its scores sit nearer the fellows' level (mean absolute difference from their composite 0.50 on the screening notes, against 0.83 for Claude Opus 5.5 and 1.01 for GPT-6.2 Astra). It was not better at ranking notes: its rho with the fellows' composite was 0.53, against 0.58 for Claude Opus 5.5. On the held-out notes it passes the test (epsilon 0.2) on 3 of the 6 dimensions, and on 2 of 6, completeness and conciseness, when the standard error allows for the notes being grouped in 24 conversations. Gemini 4 Neon was run at thinking level low, and the other two judges at high effort. For Gemini the setting moves the scores: on the 43 notes it also scored at thinking level high, its composite was 2.58 at high and 2.98 at low, higher at low for 37 notes and lower for none. Claude Opus 5.5 and GPT-6.2 Astra moved by 0.03 and 0.01 between high and low effort on the 95 screening notes. Gemini was closest because of the level of its scores, so which judge is closest depends on this setting, and the high level was not run on the whole screening set. No judge scored the notes twice, so test-retest agreement of the judge is not known.

Amazon Ergo 1.0 and Kimi K3.1 Pro wrote notes after the fellows had finished, so no clinician rated them.

- **Term retention, measured.** MedCAT recall was 0.548 for Ergo and 0.572 for Kimi against 0.489 for Qwen3.8 27B, in notes of 1,382 and 1,412 words against 927. With a 1,000-word limit added to its prompt, Ergo wrote 759 words with recall 0.460. Their lead on recall therefore depends on length.
- **Preference, according to one judge.** The judge's composite was 4.58 for Ergo and 4.66 for Kimi against 4.02 for Qwen3.8 27B, higher than Qwen3.8 27B in 39 and 36 of 40 conversations. It scored the 759-word Ergo notes higher still (4.85), so length does not explain its preference.
- **Accuracy, not established.** The judge gave Ergo and Kimi 4.82 and 4.95 on accuracy. Its accuracy scores had rho 0.26 with the fellows' over the rated notes, and no automated metric measures accuracy (above). Only a check of these notes against their sources would settle it.
- **The size of the margin is not established.** Relative to the fellows, the judge is more favourable to some models than to others by -0.38 to +0.66 points, which is wider than Ergo's 0.55 margin over Qwen3.8 27B. The margin over the four round-one models (1.41 to 2.13) is beyond that range.
- **The judge splits along the round boundary.** It is more favourable than the fellows to both round-two models (Qwen3.8 27B +0.66, LLaMA 4 Scout +0.40) and less favourable to all four round-one models (-0.18 to -0.38). Either the fellows were stricter in round two or the judge favours those two models. These data cannot tell which, and it is a second reason not to compare models across rounds.
- **Different generation settings.** Ergo and Kimi always reason, take no temperature and had a 32,768-token output limit. The 1,000-word Ergo set had a prompt instruction that no other model was given.

The table of all nine model rows, the judge selection and the remaining quirks are in [`rag_models/README.md`](rag_models/README.md#llm-judge).

### RAG Ablation (Institutional 6-Case)

Three ablations on the six institutional conversations, 3 runs per LLM: no retrieval, retrieval depth k ∈ {1, 2, 3, 5}, and ClinicalBERT or PubMedBERT in place of all-MiniLM-L6-v2.

- **Without retrieval the mean of every metric fell for all seven models**, against the written reference notes: MedCAT recall by 0.020 to 0.060, ROUGE-L by 0.005 to 0.050 and BERTScore F1 by 0.020 to 0.060.
- **These differences have no intervals.** The stored files ([`institutional_rag_6case.csv`](rag_models/results/institutional/institutional_rag_6case.csv), [`institutional_norag_6case.csv`](rag_models/results/institutional/institutional_norag_6case.csv)) hold one mean per model over six cases and three runs, with no per-case or per-run values, and some differences are within three-run variance (for example GPT-OSS 120B BLEU 0.071 against 0.069). [`ablation_analysis.ipynb`](rag_models/results/institutional/ablation_analysis.ipynb) recomputes the differences from those two files.
- **k=3 and k=5 gave lower scores than k=2, and ClinicalBERT and PubMedBERT matched all-MiniLM-L6-v2 at higher latency.** These two findings are from the original runs, and no result file for them is stored in this repository.

### RAG Ablation Replication on Fareez n=40

The ablation was repeated on the 40 Fareez conversations with the four round-one models, plus temperature and prompt variants for GPT-OSS 120B and GPT-OSS 20B: 1,354 summaries, with the transcript as reference. Artefacts are in [`rag_models/results/fareez/ablations/`](rag_models/results/fareez/ablations/).

- **The retrieval cells showed no effect.** Of 136 production-against-cell comparisons on four metrics, 26 (19%) had bootstrap intervals that excluded zero, almost all in the prompt cells. The no-RAG, depth and embedding cells were within run-to-run noise.
- **The null holds on the full text.** `scripts/revision_ablation_fulltext_metrics.py` scored the stored summaries again with untruncated BERTScore, chunk-pooled SBERT, BGE-large and S-PubMedBERT similarity, sentence-level NLI support, entity recall and note length (15 measures per cell, paired bootstrap over conversations, B=5000). With the models pooled, 7 of 90 comparisons across the no-RAG, k=1, k=3, k=5 and two embedding cells excluded zero. The pool is the four models, except for entity recall in the k=3, k=5 and embedding cells, where MedGemma 4B has no entity scores and three models are pooled (120 pairs). About 4.5 would be expected by chance.
- **No-RAG against production (159 paired notes):** full-text SBERT +0.012 (95% CI -0.002 to 0.025), scispaCy entity recall +0.007 (-0.003 to 0.017), MedCAT entity recall +0.006 (-0.003 to 0.015), NLI-supported share of sentences -0.006 (-0.026 to 0.014).
- **The prompt cells have real effects, and they move with note length** (GPT-OSS 120B and 20B, 80 paired notes). The hallucination-guarded prompt gives notes of 615 words against 881, with the share of sentences supported by the transcript at 0.61 against 0.43 and MedCAT recall lower by 0.021. The minimal prompt gives 1,049 words, with the supported share at 0.31. Each prompt cell differs from production on 13 of the 15 measures.
- **The temperature cells change little** (2, 1 and 6 of 15 measures exclude zero at temperature 0.1, 0.5 and 0.7).

**What the two ablations show together.** They disagree, and they differ in three ways: the reference (a written note against the transcript), the size (6 conversations against 40) and whether the differences have intervals (no against yes). The full-text rescoring rules out truncation as the reason for the Fareez null. It does not show that retrieval has no clinical effect, because these metrics measure retained content and not accuracy or preference (see above). Neither ablation has clinician ratings, so the contribution of retrieval to note quality is not settled. A clinician-rated no-RAG arm would be needed for that.

## CQL-CDS: ELM JSON Validation (Clinical Decision Support Validation)

Whether an LLM can tell if an ELM JSON rule correctly implements a clinical practice guideline (CPG). ELM (Expression Logical Model) is the compiled JSON form of Clinical Quality Language (CQL), the standard for expressing clinical decision rules. A deterministic **ELM Simplifier** first reduces 500 or more lines of nested JSON to about 20 lines of extracted values (age thresholds, time intervals, value sets) and the logic tree, and the model then compares them with the CPG text. Run commands and the file layout are in [`cdr_elmjson_validator/README.md`](cdr_elmjson_validator/README.md), and the benchmark construction and its limitations in [`BENCHMARK.md`](cdr_elmjson_validator/test_data/BENCHMARK.md).

**Test set**: 41 hand-curated ELM JSON artifacts derived from published guidelines, 16 valid and 25 invalid. The invalid cases hold 13 parametric errors (wrong age thresholds, lookback intervals, clinical values) and 12 semantic logic errors in 4 categories (missing condition, inverted logic, wrong nesting, swapped references).

### Results (41 Test Cases, 16 open-weight models and 3 hosted reference models)

Means over 5 trials. The Groq, OpenRouter and local models ran at temperature 0.1 (the models of 4B and below also with top-p 0.95). The two Gemma 4 GGUF models ran at temperature 0.1 and top-p 0.95, and their five trials gave the same verdict on every case, which is why their SD is 0.0 (the answer text differs between trials). GPT-5.4-mini was called with no temperature setting. Three models were added on 2026-12-06. Qwen3.8 27B ran at Groq at temperature 0.1 with reasoning effort "medium", because it does not reason there unless asked to. Kimi K3.1 Pro and Amazon Ergo 1.0 ran through Amazon Bedrock, which accepts no temperature for them: they always reason, their output limit was 32,768 tokens against 4,096 for the other models, and their five trials differ only by the provider's own sampling. Each model is measured at the precision it is usually deployed at: GPT-OSS at MXFP4 on Groq, Qwen3, Llama 3.3 and Qwen3.5 at fp16 (the Groq and OpenRouter default), the two Gemma 4 models as Unsloth GGUF Q4\_K\_M through llama.cpp on Modal, GPT-5.4-mini through the OpenAI API, and the eight models of 4B and below from their weights at bfloat16 (Gemma 3 4B on a Modal L40S, the others on a local RTX 6000 Ada).

| Model | Params | Accuracy | ±SD | Sens. | Spec. | F1 | F1 (invalid) | Param | Semantic |
|-------|--------|----------|-----|-------|-------|-----|-----|-------|----------|
| **Qwen3 32B** | 32B | **90.7%** | 2.0 | 0.88 | 0.93 | **0.88** | 0.92 | 100% | 85% |
| **Qwen3.8 27B** | 27B | 87.8% | 1.7 | 0.69 | 1.00 | 0.81 | 0.91 | 100% | 100% |
| Kimi K3.1 Pro (hosted) | Not recorded | 87.8% | 1.7 | 0.69 | 1.00 | 0.81 | 0.91 | 100% | 100% |
| Amazon Ergo 1.0 (hosted) | Not disclosed | 87.3% | 4.7 | 0.68 | 1.00 | 0.80 | 0.91 | 100% | 100% |
| **GPT-OSS 120B** | 120B (5.1B active MoE) | 85.9% | 2.0 | 0.64 | 1.00 | 0.78 | 0.90 | 100% | 100% |
| **Qwen3.5 35B A3B** | 35B (3B active MoE) | 85.4% | 3.4 | 0.69 | 0.96 | 0.78 | 0.89 | 100% | 92% |
| **Llama 3.3 70B** | 70B | 83.4% | 1.1 | 0.88 | 0.81 | 0.80 | 0.86 | 100% | 60% |
| **Gemma 4 31B** | 31B | 82.9% | 0.0 | 0.69 | 0.92 | 0.76 | 0.87 | 85% | **100%** |
| GPT-5.4-mini (proprietary) | Not disclosed | 81.0% | 3.2 | 0.51 | 1.00 | 0.67 | 0.87 | 100% | 100% |
| **Gemma 4 26B A4B** | 26B (4B active MoE) | 80.5% | 0.0 | 0.62 | 0.92 | 0.71 | 0.85 | 100% | 83% |
| **GPT-OSS 20B** | 20B (3.6B active MoE) | 79.5% | 4.1 | 0.60 | 0.92 | 0.70 | 0.84 | 92% | 92% |
| MedGemma 1.5 4B † | 4B | 64.9% | 1.3 | 0.93 | 0.47 | 0.67 | 0.62 | 69% | 23% |
| Gemma 3 4B † | 4B | 48.8% | 0.0 | 1.00 | 0.16 | 0.60 | 0.28 | 31% | 0% |
| Phi-3 Mini † | 3.8B | 46.8% | 1.1 | 0.94 | 0.17 | 0.58 | 0.28 | 31% | 2% |
| Llama-3.2-3B † | 3B | 40.0% | 1.3 | 1.00 | 0.02 | 0.57 | 0.03 | 2% | 2% |
| MedGemma 4B † | 4B | 39.0% | 0.0 | 1.00 | 0.00 | 0.56 | 0.00 | 0% | 0% |
| Qwen-2.5-3B † | 3B | 39.0% | 0.0 | 1.00 | 0.00 | 0.56 | 0.00 | 0% | 0% |
| Llama-3.2-1B † § | 1B | 36.1% | 3.2 | 0.33 | 0.38 | 0.28 | 0.42 | 45% | 32% |
| Qwen-2.5-1.5B † | 1.5B | 32.7% | 1.3 | 0.81 | 0.02 | 0.49 | 0.03 | 3% | 0% |

How to read this table:

- **Two baselines.** Answering "valid" for every case scores 39.0% and answering "invalid" for every case scores 61.0%. A model has to beat 61.0% to show any validation ability.
- **Two F1 columns.** Sens., Spec. and F1 take a valid rule as the positive class. On that F1 a model that answers "valid" every time scores 0.56. F1 (invalid) takes a defective rule as the positive class, which is the task, and the same model scores 0.00.
- **41 cases are few.** One case is 2.4 percentage points. The ±SD column is variation between trials of the same model on the same cases, not uncertainty from the choice of cases. A 95% Wilson interval for 37 of 41 correct runs from 77.5% to 96.1%, so the order among the eleven larger models is not established. Exact McNemar tests on the majority vote per case separate none of their 55 pairs (smallest P=.22).
- **The cases are not independent.** They come from 23 guidelines, and 18 of the 25 invalid cases are edited copies of 11 valid cases. The intervals and tests do not correct for that.
- **† The eight models of 4B and below were run again on 2026-12-06.** Their first runs did not save the raw answer and were scored with a parser that read "VALID: YES" as invalid when the ERRORS field was anything other than the literal "none", and read an answer with no verdict line as valid. The rows above are from the rerun, with the corrected parser and every raw answer saved: seven models on the same RTX 6000 Ada machine as before, and Gemma 3 4B from its weights on a Modal L40S (its first run went through OpenRouter, and all 205 verdicts are the same). MedGemma 1.5 4B was 70.2% as first scored, 66.3% once those rows were read correctly, and is 64.9% in the rerun. MedGemma 4B and Qwen-2.5-3B answer "VALID: YES, ERRORS: None" to all 205 prompts, so their 39.0% is the always-valid baseline and not a parsing artifact. The first runs also cut every prompt at 4,096 tokens, which removed the answer format from the one prompt that is longer (the USPSTF statin library). The rerun sends it whole, except to Phi-3 Mini, whose context is 4,096 tokens. The first runs are no longer in the tree (git history, commit `d2583b2`).
- **§ Llama-3.2-1B does not keep to the answer format.** 58 of its 205 answers are a free-text report with no "VALID:" line. They are scored as wrong on every case, so its sensitivity and specificity are both low. The first run scored such answers as valid, which is why it showed 41.5%. Nine more answers give the verdict as a list item ("- Valid: NO"), which the parser reads since 2026-12-06. Ten say "VALID: YES, ERRORS: None" and then add an explanation in bullets. The parser read those bullets as errors and scored the answer invalid until 2026-12-06, which moved this row from 38.0% to 36.1% (and Phi-3 Mini, with one such answer, from 46.3% to 46.8%). None of the 615 main-table answers of the three models added on 2026-12-06 has this form. The main-table answers of the other eight larger models were not saved, so they cannot be checked for it.
- **Three valid labels are contested.** The eleven larger models reject `Lung-Cancer-Screening.json` in 52 of 55 trials, the USPSTF statin library in 52 of 55 and `Depression_screening.json` in 27 of 55, which is 131 of their 276 false negatives. In each, the guideline's inclusion text has a criterion that the ELM does not implement. The labels are unchanged, and the detail is in [`BENCHMARK.md`](cdr_elmjson_validator/test_data/BENCHMARK.md) (limitation 7).
- **Statistics.** `cdr_elmjson_validator/analyze_elm_41.py` computes the Wilson intervals and exact McNemar tests from the stored trial files (`results/analysis/*_41.csv`), with the case as the unit. The other files in that folder are from the 31-case version, and the Fisher test among them is not used.

### Ablation Study (11 Larger Models × 4 Conditions × 5 trials)

| Condition | Amazon Ergo 1.0 | Qwen3.8 27B | Qwen3-32B | Kimi K3.1 Pro | Llama 70B | Qwen3.5-35B-A3B | GPT-OSS-120B | Gemma 4 31B | GPT-5.4-mini | Gemma 4 26B A4B | GPT-OSS-20B |
|-----------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| | *hosted* | *27B* | *32B dense* | *hosted* | *70B dense* | *3B active* | *5.1B active* | *31B dense Q4* | *proprietary* | *4B active Q4* | *3.6B active* |
| Full (simplified+CPG) | **89.3±2.2** | **88.8±2.8** | **88.3±2.7** | **87.8±2.4** | **84.9±1.1** | **83.9±3.3** | **83.9±2.8** | **82.9±0.0** | **82.9±2.4** | **80.5±0.0** | **80.0±2.0** |
| No CPG | 70.2 (Δ-19) | 61.5 (Δ-27) | 60.0 (Δ-28) | 65.9 (Δ-22) | 51.7 (Δ-33) | 51.7 (Δ-32) | 62.4 (Δ-22) | 61.0 (Δ-22) | 69.3 (Δ-14) | 53.7 (Δ-27) | 62.4 (Δ-18) |
| No Simplification | 80.0 (Δ-9) | 80.0 (Δ-9) | 83.9 (Δ-4) | 87.8 (Δ+0) | 82.9 (Δ-2) | 77.1 (Δ-7) | 80.5 (Δ-3) | **68.3 (Δ-15)** | 75.1 (Δ-8) | **82.4 (Δ+2)** | 70.7 (Δ-9) |
| Neither | 71.7 (Δ-18) | 65.4 (Δ-23) | 62.4 (Δ-26) | 74.1 (Δ-14) | 45.9 (Δ-39) | 40.0 (Δ-44) | 68.8 (Δ-15) | 68.3 (Δ-15) | 71.2 (Δ-12) | 53.7 (Δ-27) | 58.0 (Δ-22) |

**Key findings:**

- **Qwen3 32B has the highest accuracy (90.7%)** and is the only model with both sensitivity of at least 0.88 and specificity of at least 0.93. The eleven larger models score 79.5% to 90.7%, all above the 61.0% baseline. The three models added on 2026-12-06 come next after it: Qwen3.8 27B and Kimi K3.1 Pro at 87.8% and Amazon Ergo 1.0 at 87.3%. None of them is separated from Qwen3 32B or from each other (above).
- **The CPG text is the dominant component.** Removing it lowers accuracy by 14 to 33 points in every one of the eleven models, more than removing the simplifier does. On the majority vote per case the drop is significant by an exact McNemar test in seven of the eleven models, and in three after Holm adjustment (Qwen3 32B, Llama 3.3 70B, Qwen3.5 35B A3B). Without the CPG the models score 51.7% to 70.2%, which is at about the always-invalid baseline.
- **Sensitivity and specificity trade off.** Five models reject every invalid rule (specificity 1.00) and also reject many valid ones: Qwen3.8 27B and Kimi K3.1 Pro 31%, Amazon Ergo 1.0 32%, GPT-OSS 120B 36% and GPT-5.4-mini 49%. Llama 3.3 70B is the next most balanced after Qwen3 32B (0.88 and 0.81).
- **Parametric errors are the easy class with the simplifier.** Nine of the eleven larger models find all 13. The exceptions are Gemma 4 31B (85%) and GPT-OSS 20B (92%).
- **Semantic errors vary more.** Six models find all 12 (GPT-OSS 120B, GPT-5.4-mini, Gemma 4 31B, Qwen3.8 27B, Kimi K3.1 Pro and Amazon Ergo 1.0), and Llama 3.3 70B finds 60%.
- **The simplifier's effect is not established.** Removing it costs 2 to 9 points in eight models and nothing in Kimi K3.1 Pro (87.8% both ways), and in no model is the difference significant on 41 cases (P from .07 to 1.0). The two Gemma 4 models, both at Q4\_K\_M, go in opposite directions: the dense 31B loses 14.6 points (82.9% to 68.3%) and the 26B A4B mixture-of-experts gains 2.0 (80.5% to 82.4%). This is one pair of models, and neither was run at full precision, so these data do not show whether quantization, architecture or something else is the cause. The raw JSON was also prepared differently: the nine API models received it whole, and the two Gemma 4 models received it shortened to 24,000 characters, which reduces some definitions to a name in four files. The 31B's loss is entirely on the other 37 files, so the shortening does not explain it.
- **The simplifier loses some logic.** It does not carry over `With` clauses, `sort` clauses or `Concatenate` expressions, and it lists laboratory thresholds under the heading for lookback periods. One valid rule (`Condition_and_Medication_Count`) is rejected in 19 of 55 trials with the simplifier and 5 of 55 without it.
- **The two components interact.** Qwen3.5 35B A3B loses 44 points with both removed against 32 and 7 separately, and Llama 3.3 70B loses 39 against 33 and 2.
- **Small models.** Of the eight models at 4B and below, only MedGemma 1.5 4B (64.9%) is above the 61.0% baseline, by less than two cases, and its 95% Wilson interval on the majority vote (50.5% to 78.4%) includes the baseline. MedGemma 4B and Qwen-2.5-3B answer "valid" to every case, and Gemma 3 4B, Phi-3 Mini, Llama-3.2-3B and Qwen-2.5-1.5B to nearly every case (specificity 0.02 to 0.17). Size is confounded here with model family and precision, so this is a description of these 19 models and not a parameter threshold.

### Prompt Strategy Comparison (41 Test Cases, 6 Models × 5 Strategies)

Single-run accuracy (`run_prompt_experiments_41.py`, `results/analysis/prompt_accuracy_rescored_41.csv`), with the settings of the main table. Every answer is stored, and every cell is scored with the parser as corrected on 2026-12-06. Bold = the best or tied-best strategy per model.

| Strategy | Qwen3-32B ¶ | GPT-OSS-120B | GPT-OSS-20B | Qwen3.8 27B | Kimi K3.1 Pro | Amazon Ergo 1.0 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Few-shot (2 exemplars) | **90.2** | **87.8** | 85.4 | **95.1** | **95.1** | **92.7** |
| Standard (direct comparison) | 87.8 | **87.8** | 78.0 | 85.4 | 85.4 | **92.7** |
| Chain-of-thought | **90.2** | 82.9 | **90.2** | 82.9 | 85.4 | 85.4 |
| Minimal | 87.8 | 82.9 | 75.6 | 82.9 | 87.8 | 85.4 |
| Structured checklist | **90.2** | 80.5 | 78.0 | 82.9 | 82.9 | 82.9 |

- **No prompt differs from the standard prompt for any of the six models** (exact McNemar P from .13 to 1.0). The largest differences are four or five cases: few-shot for Qwen3.8 27B and Kimi K3.1 Pro (95.1 against 85.4, four cases gained and none lost), chain-of-thought for GPT-OSS 20B (90.2 against 78.0, six cases against one) and the structured checklist for Amazon Ergo 1.0 (82.9 against 92.7, four cases lost and none gained). Each has P=.13.
- **Few-shot is best or tied-best for five of the six models, and not significantly better than standard for any.** The two exemplars are test cases (`Falls-Prevention-Screening` and `Hypertension-Screening`), so the few-shot prompt shows the model the answer to those two cases.
- **The low cells of earlier versions of this table were scoring artifacts, not prompt effects.** Earlier versions gave Qwen3-32B 43.9% under the structured checklist, 70.7% under minimal and 75.6% under chain-of-thought, and both GPT-OSS models 39.0% under minimal and structured. Those runs did not save the raw answer. With the answers saved there are two causes. Under these prompts the models write the verdict in Markdown, as "\*\*VALID:\*\* NO" or as a list item, which the first parser could not read and scored as valid. And they often write "VALID: YES, ERRORS: None" and then explain in bullets, which the parser read as a list of errors until 2026-12-06 (67 stored answers, 54 of them from the two Qwen models, mostly under the minimal prompt and the ablation prompts).
- **¶ Qwen3-32B was run from its open weights**, because Groq no longer serves it: bfloat16 on two RTX 6000 Ada, reasoning on, temperature 0.1 and top-p 0.95. Its main-table row is from Groq. Under the standard prompt it scores 87.8% here against 92.7% in the first Groq run, a difference of two cases.
- **Llama 3.3 70B was in earlier versions of this table and has been removed.** Its low cells showed the same artifact pattern. Groq no longer serves the model and it does not fit the local GPUs at full precision, so the cells could not be run again, and a column that cannot be checked is not reported. Its rows in the main table and the ablation use the standard answer format, which the first parser read correctly, and are kept.
- **Answers cut off at the token limit.** Five GPT-OSS 20B answers are empty (three under minimal, one each under standard and few-shot), and six Qwen3.8 27B answers were cut at 4,096 tokens (three under chain-of-thought, one each under standard, minimal and structured), three of them before any text. An answer with no verdict is scored as wrong. Kimi K3.1 Pro and Amazon Ergo 1.0 had a limit of 32,768 tokens and no answer was cut.
- These are single runs, so a difference of one or two cases (2.4 to 4.9 points) between cells is within the trial variation of the main table.
- Result files that were replaced by a rerun are not kept in the tree. They are in the git history (commit `d2583b2` is the last that holds the first GPT-OSS and Llama 3.3 70B files, and `328e657` the first Qwen3-32B files).

## Automated CPT and ICD-10 Coding

Multi-label CPT and ICD-10-CM coding on MDACE Profee: 312 MIMIC-III notes over 61 CPT codes, and 578 notes over 673 ICD-10 codes. Compares hosted LLMs (Claude Sonnet 5, GPT-OSS 120B, Qwen3.6 27B) against self-hosted quantised models (Muse Glimmer 30B, Gemma 4 26B-A4B) on the same gold labels, the same prompt and the same candidate lists.

The measurement it exists for is the **collapse from gold to full candidates**. Offering a model only the note's correct codes puts precision at or within a rounding of 1.000, so that number is a recall ceiling and not a deployment estimate. The `full` rows offer every code of the benchmark's label space (61 CPT codes and 673 ICD-10-CM codes, under 1% of either code system), so they are the more realistic condition and still easier than coding against a real catalogue. The two must never be compared against each other.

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

**Full board, with bootstrap intervals, frequency bands, head-to-head significance and quarantined runs: [`coding_bench/results/LEADERBOARD.md`](coding_bench/results/LEADERBOARD.md).** Methodology, data tiers, cost and guard rails: [`coding_bench/README.md`](coding_bench/README.md). Both the board and the table above are generated from the committed run records, and CI fails if either is stale.

How to read the table:

- **The rows did not all get the same treatment.** Qwen3.6 and GPT-OSS were run ten or eleven times and Claude Sonnet 5 eight, with the record that had the fewest failed notes shown, and Qwen3.8 was run once. Qwen3.6, GPT-OSS and the two Muse gold cells also had a second pass that asked again for every empty answer. Claude Sonnet 5 and Qwen3.8 did not. The board lists both under its Results tables.
- **The intervals resample notes, and notes are not independent.** The 312 CPT notes come from 49 admissions and the 578 ICD-10 notes from 52. Resampling admissions makes the interval of a single run 1.1 to 2.1 times as wide. Paired comparisons move in either direction: of the ties above, Qwen3.6 with Claude Sonnet 5 on CPT at full candidates becomes a separation (+0.020). That check is described in the coding bench README and is not part of the generated board.
- **On the board, the Muse gold rows cover the first 150 notes** in note id order, not a sample, and are not comparable with the rows on all notes.
- **F1 hides what a reviewer would have to remove.** At full candidates the models add 0.15 to 0.21 wrong CPT codes per note and 1.7 to 3.0 wrong ICD-10 codes per note. Qwen3.6 has the highest ICD-10 F1 and also the most wrong codes (3.0 per note, against 2.1 for Claude Sonnet 5). The text a model cites for a correct code touches the annotators' evidence in 83 to 86% of ICD-10 citations and 54 to 66% of CPT citations. The board lists these under "Precision, distractors and evidence".

An earlier package, `automated_coding/`, carried the same CPT task plus traditional NLP baselines (regex, MedCAT v2, scispaCy+SapBERT) and its own ablations. It was retired in `9ef7086` once `coding_bench` covered the same ground with a gold-set contract, a prediction cache and per-run provenance. Its two baselines worth keeping were rewritten rather than moved; the rest, including the UMLS/LOINC/RadLex fetchers and the original ablation tables, stay in git history at commit `e460fab`. Numbers published from that package are not comparable with the board above: different gold set contract, different candidate handling, and no quarantine rule for failed runs.

## Running the Experiments

Each area has its own instructions:

| Area | Where |
|---|---|
| ASR word error rate | [`openemr_whisper_wer/README.md`](openemr_whisper_wer/README.md) |
| SOAP notes: pipeline and LLM judge | [`rag_models/README.md`](rag_models/README.md), and the commands below |
| SOAP notes: rating, metric and judge analyses | [`scripts/README.md`](scripts/README.md) |
| ELM JSON validation | [`cdr_elmjson_validator/README.md`](cdr_elmjson_validator/README.md) |
| CPT and ICD-10 coding | [`coding_bench/README.md`](coding_bench/README.md) |

**Prerequisites**: Python 3.11+, a [Modal](https://modal.com/) account for GPU runs, `git-lfs` (PriMock57 download) and `ffmpeg` (audio conversion). Environment variables, each needed only by the runs that use that service: `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`, `GROQ_API_KEY`, `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, `NOTION_API_KEY` (institutional recordings), `HF_TOKEN` (gated Hugging Face models such as MedASR), and `KAGGLE_USERNAME` with `KAGGLE_KEY`.

```bash
cd rag_models

# Six institutional cases: deploy the evaluation service once, run a model, aggregate three runs
modal deploy evaluation/shared_evaluator_service.py
modal run models/main_medgemma_4b_modal.py --output-dir results/run1
python evaluation/aggregate_results.py results/

# Fareez: Groq models locally, MedGemma on Modal
python models/run_fareez_local.py --output-dir results/fareez
HF_TOKEN=your_token modal run pipeline/run_fareez_summaries.py --output-dir results/fareez

# Blinded rating packets and the rating analysis
python clinician_validation/generate_rating_packets.py --output-dir rating_packets
python clinician_validation/analyze_ratings.py

# Round two: models/build_fareez_prompts.py, models/run_fareez_round2_groq.py, models/run_fareez_round2_bedrock.py
# and clinician_validation/generate_round2_packets.py (arguments are in each docstring)
```

**GitHub Actions**: Coding Bench runs on pushes to `coding_bench/**` and by manual dispatch. RAG Medical Summarization, WER Evaluation and ELM JSON Validation run by manual dispatch only, because each run spends Modal and API credit. Results are cached on a hash of the script content, so an evaluation is skipped if the model script and utilities have not changed.

## Citation

If you use this framework, please cite:

> Purkayastha S, Pulavarthy LP, Kodali V, Uddin SA, Jones J, Fulton CR. *Open-source ambient clinical documentation with blinded physician evaluation: an OpenEMR-integrated framework.* 2026.

BibTeX:

```bibtex
@article{purkayastha2026openemr,
  title  = {Open-source ambient clinical documentation with blinded physician evaluation: an OpenEMR-integrated framework},
  author = {Purkayastha, Saptarshi and Pulavarthy, Lalitha Pranathi and Kodali, Vishnupriya and Uddin, Sheikh Azam and Jones, Josette and Fulton, Cathy R.},
  year   = {2026},
  url    = {https://github.com/iupui-soic/openemr-ai}
}
```

This citation covers the ambient listening and summarization work. The CQL-CDS and automated coding studies are separate.

**Corresponding author:** Saptarshi Purkayastha, PhD, Department of Biomedical Engineering and Informatics, Luddy School of Informatics, Computing, and Engineering, Indiana University, Indianapolis; Regenstrief Institute, Indianapolis. `saptpurk@iu.edu`.

**Funding:** STEM Education Innovation and Research Institute (SEIRI) Seed Grant, Indiana University Indianapolis: *Training Tomorrow's Health AI Leaders: Cross-Disciplinary EMR Innovation for Experiential Learning* (2025 to 2027, PI: S. Purkayastha).

## License

MPL-2.0. See [LICENSE](LICENSE).
