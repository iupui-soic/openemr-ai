# OpenEMR-AI

Open-source ambient clinical documentation, clinical decision support validation, and automated coding for [OpenEMR](https://www.open-emr.org/). This branch (`main`) hosts the deployment code: a SMART on FHIR application that launches inside OpenEMR, reads patient context through FHIR R4, and writes SOAP notes back to the encounter through OpenEMR's REST API. The research experiments that benchmark and validate each component live on the [`experiments`](../../tree/experiments) branch.

## Deployment architecture

![OpenEMR-AI SMART Ambient Listening System Architecture](docs/architecture.png)

The app is registered as an OAuth2 client inside OpenEMR and launches from the patient dashboard. The browser captures 16 kHz WebM/Opus audio via the MediaStream Recording API and streams it through a FastAPI gateway to serverless GPU ASR on Modal (production: NVIDIA Parakeet TDT 1.1B on an A10G). The transcript and the patient's FHIR R4 resources (vitals, labs, conditions, medications) are sent to the summarization service, which uses retrieval-augmented generation: GPT-OSS-20B extracts the primary clinical condition, the condition is matched against 1,000 MIMIC-IV-derived SOAP schemas in ChromaDB (all-MiniLM-L6-v2 embeddings), and the top-2 schemas anchor the final SOAP note generation, also on GPT-OSS-20B (Groq). The completed note is shown to the clinician for editing and is then written to the encounter through OpenEMR's native REST endpoint for SOAP notes (`/api/patient/{pid}/encounter/{eid}/soap_note`); OpenEMR's FHIR API does not currently support creating `DocumentReference` resources. All credential handling is stateless and per-request; the container auto-scales to zero after 120 s of inactivity. Estimated marginal compute cost is about **US $0.02** per encounter. This excludes staffing, hosting, integration, and clinician editing time, and it is not comparable to the price of a commercial scribe.

## Repository layout

```
smart-ambient-listening/
├── frontend/                 # SMART on FHIR app: launches from OpenEMR, handles OAuth2, captures audio
├── transcription-service/    # Speech-to-text API gateway, calls Modal GPU for ASR inference
├── rag-text-summarization/   # SOAP note generation: ChromaDB schema retrieval, LLM summarization
├── chromadb/                 # MIMIC-IV SOAP-schema vector store bootstrap
└── config/                   # systemd units, Apache reverse-proxy, .env.example
```

Setup and quick-start: [`smart-ambient-listening/README.md`](smart-ambient-listening/README.md).

## Research experiments ([`experiments`](../../tree/experiments) branch)

The `experiments` branch contains the benchmarks, ablations, and statistical analyses that informed model selection for the deployed app. There are four experiment tracks. The first two are the ambient listening and summarization work. The other two are separate studies with their own data, and results from one should not be read as part of another.

### 1. ASR word-error-rate benchmark
Eleven ASR models, and stored Whisper Edge transcripts, evaluated on **335 clinical conversations and 385 short-form utterances** across four datasets (institutional IU recordings, Kaggle medical dictation, PriMock57, Fareez OSCE).

- **No model is best on every dataset.** With case and punctuation removed, Voxtral Mini 3B (Mistral) has the lowest WER on the six institutional recordings (**6.51%**), Ishiki ASR 1.0 on the Kaggle utterances (10.98%), Qwen3-ASR-1.7B on PriMock57 (14.66%), and Parakeet TDT 0.6B v2 (NVIDIA) on Fareez OSCE (**12.51%** on the 250 files it completed).
- **The ranking depends on text normalization.** After the Whisper English normalizer is applied to reference and transcript, Ishiki ASR 1.0 is lowest on PriMock57 (11.62%) and on Fareez (8.49%), having ranked 9th and 10th before it, because its output is already normalized. On PriMock57 a paired bootstrap does not separate it from Qwen3-ASR-1.7B (11.64%).
- **The deployed service runs Parakeet TDT 1.1B** on an A10G GPU, and any benchmarked model can be substituted. In the benchmark the Parakeet models took about 1 to 3 s per Fareez file, against about 25 s for Voxtral Mini 3B in its first run.
- **Medical-dictation ASR does not transfer to conversations**: MedASR has the highest WER on every dataset (39% to 65%) despite being pretrained for medical speech. The pipeline has no diarization stage, and WER is computed without speaker labels, so it says nothing about speaker attribution (pyannote 3.1 on PriMock57: mean DER 0.21).
- Fareez WER is computed on 270 of the 272 files, with speaker labels removed from every reference. Two earlier Voxtral figures are superseded: 5.71% on the institutional recordings, which was scored against the Whisper Edge transcripts instead of the reference, and 14.50% on Fareez, from a run that removed the labels for Voxtral only.
- **Voxtral was transcribed again with a longer token limit.** Its first runs generated at most 2,048 tokens per recording, which cut 14 of its 57 PriMock57 transcripts and 28 of 270 on Fareez short. With the limit scaled to the recording, all 28 Fareez transcripts are complete, and its Fareez WER fell from 13.87% to 12.94% (11.11% to 10.15% after normalization, fifth of eleven on the common files). On PriMock57 12 of the 14 are complete. The other two are recordings where the model loops, one on the word "um" and one counting upward, and the longer limit makes those loops longer, so its PriMock57 WER went from 25.15% to 25.63% with case and punctuation removed. After normalization, which removes most of both loops, it fell from 18.03% to 15.83%, ninth of eleven. The institutional recordings are short and were never affected.
- **Both Whisper models were decoded again, and how a long recording is decoded matters as much as the model.** The first runs cut each recording into 30 s chunks, decoded the chunks in batches and let the model guess the language. Decoded in sequence with the loop guards of the model card and the language set to English, Whisper Large v3 Turbo went from 23.88% to 14.20% on Kaggle, 21.00% to 18.69% on PriMock57 and 19.03% to 13.39% on Fareez. Whisper Large v3 went from 19.35% to 14.85% on Kaggle and 22.28% to 18.36% on PriMock57, and it now has all 270 Fareez files (13.47%, against 17.80% on the 83 files its first run completed). After normalization Whisper Large v3 is second on Fareez (9.63%) and fifth on PriMock57 (14.14%), where it is not separated from its Turbo distillation (14.34%). Without the language setting Whisper Large v3 answered 23 accented Kaggle utterances in Malay, Hindi or Punjabi. The institutional values of both models are still from the first runs.
- **Adjacent ranks are often not separated.** After Holm adjustment over the 55 model pairs, a paired bootstrap on normalized WER separates 44 pairs on PriMock57 and 43 on Fareez.

See [`openemr_whisper_wer/`](../../tree/experiments/openemr_whisper_wer) on the experiments branch.

### 2. RAG SOAP-note generation + blinded clinician evaluation
Seven open-weight LLMs (4B to 120B) were compared against written reference notes on six institutional cases, with generation anchored on 1,000 MIMIC-IV disease schemas. Six models (**GPT-OSS-120B, GPT-OSS-20B, Qwen3-32B, MedGemma-4B, Qwen3.8-27B, LLaMA-4-Scout**) then generated 239 notes on 40 Fareez OSCE conversations, which three physician fellows (GI, IR, EM) rated blindly across six PDQI-9/QNOTE dimensions: **717 ratings**, analyzed with Friedman and Wilcoxon tests, cumulative link mixed models, Gwet's AC2, and Krippendorff's alpha.

- **Models are compared within a rating round.** Round one rated the first four models, and round two, several months later, rated Qwen3.8-27B and LLaMA-4-Scout. Of the 270 scores repeated in round two, 266 were identical to round one, so the repeats do not show whether the raters shifted between rounds, and the pooled six-model analysis is exploratory. In round one the four models differed on organization, completeness, clinical utility, and overall quality (Friedman P < .001) and on conciseness (P = .002), with MedGemma-4B the lowest mean on each. They did not differ on accuracy (P = .16). In round two Qwen3.8-27B was rated above LLaMA-4-Scout on five dimensions (0.75 to 1.21 points, P < .001) and not on conciseness.
- **Composite ratings** (of 5): GPT-OSS-120B 3.74, GPT-OSS-20B 3.71, Qwen3-32B 3.61, and MedGemma-4B 3.00 in round one. Qwen3.8-27B 3.74 and LLaMA-4-Scout 2.86 in round two. Mean rated accuracy was low for every model (2.10 to 2.85), so generated notes need physician review.
- **Preference and fact.** Organization, conciseness, clinical utility, and overall quality are preferences. Clinicians document differently even within one specialty ([Cohen et al., 2019](https://doi.org/10.1007/s11606-019-05025-3); [Overhage et al., 2024](https://doi.org/10.1055/s-0044-1782228)), and the raters differed in the same way on which notes were better (Krippendorff's alpha 0.04 to 0.51 across dimensions, against Gwet's AC2 of 0.71 to 0.93). Completeness and accuracy are closer to fact, because both can be checked against the transcript and chart. On accuracy, alpha was 0.10 in round one, where the models did not differ, and 0.47 in round two, where each of the three raters separately rated Qwen3.8-27B above LLaMA-4-Scout.
- **Automated metrics measured omission, not error or preference.** BERTScore F1 spanned only 0.799 to 0.807 across the six models and was highest for LLaMA-4-Scout, the lowest-rated model. Across the 239 notes it was not associated with the composite rating (Spearman rho = -0.06, 95% CI -0.22 to 0.10). MedCAT entity recall was associated with rated completeness (rho = 0.54; 0.36 after adjustment for note length). Most of that is a difference between models: with model, conversation and note length removed it is 0.25 (95% CI 0.09 to 0.38), so the metric separates models better than it ranks the notes of one model. Its association with rated accuracy was 0.26 (0.17 after adjustment, 95% CI -0.02 to 0.34), and the NLI measures of support by the transcript had rho between -0.08 and -0.01. No metric here is a usable measure of accuracy.
- **An LLM judge preferred two unrated models.** Gemini 4 Neon was chosen with the alternative annotator test (advantage probability 0.733 on held-out notes, against 0.833 for a fellow). It was closest because its scores are nearer the fellows' in level, not because it ranked notes better, and on the held-out notes it passes the test on 3 of the 6 dimensions (2 of 6 when the grouping of notes in conversations is allowed for). It scored Amazon Ergo 1.0 and Kimi K3.1 Pro, which no clinician rated, at 4.58 and 4.66 composite against 4.02 for Qwen3.8-27B. Its accuracy scores had rho 0.26 with the fellows', and its offset from the fellows varies by model (-0.38 to +0.66 points), so this is the preference of one judge. Neither the accuracy of those notes nor the size of the margin is established.
- **The contribution of retrieval is not settled.** On the six institutional cases, disabling retrieval lowered the mean of every metric for all seven LLMs (MedCAT recall by 0.020 to 0.060, ROUGE-L by 0.005 to 0.050, BERTScore by 0.020 to 0.060), but the stored results hold one mean per model and have no intervals. A replication on the 40 Fareez conversations found no retrieval effect: on full-text metrics, 7 of 90 comparisons had intervals that excluded zero, where about 4.5 are expected by chance. Neither ablation has clinician ratings.

See [`rag_models/`](../../tree/experiments/rag_models) on the experiments branch.

### 3. ELM / CDS rule validation
19 LLMs (16 open-weight and three hosted reference models) evaluated on whether they can validate Expression Logical Model (ELM) JSON, the compiled form of CQL clinical decision rules, against the Clinical Practice Guidelines (CPGs) the rules are meant to implement. Benchmark: **41 hand-curated, ground-truth-annotated ELM artifacts** (16 valid, 25 invalid: 13 parametric + 12 semantic errors) with 5 trials per model at T=0.1 (GPT-5.4-mini, Kimi K3.1 Pro and Amazon Ergo 1.0 take no temperature setting). Answering "invalid" for every case scores 61.0%, and answering "valid" for every case scores 39.0%.

- **Qwen3-32B has the highest accuracy, 90.7% ± 2.0%** (F1 = 0.88), and is the only model with both sensitivity of at least 0.88 and specificity of at least 0.93. Qwen3.8-27B and Kimi K3.1 Pro (87.8% each) and Amazon Ergo 1.0 (87.3%), all added on 2026-12-06, follow, then GPT-OSS-120B (85.9%), Qwen3.5-35B-A3B (85.4%), and Llama-3.3-70B (83.4%). One case is 2.4 points, and a 95% Wilson interval for 37 of 41 correct runs from 77.5% to 96.1%, so the order among the eleven larger models (79.5% to 90.7%) is not established. Exact McNemar tests on the majority vote per case separate none of their 55 pairs.
- **The CPG text is the dominant component.** Removing it costs 14 to 33 points in each of the eleven larger models, a drop that is significant by an exact McNemar test in seven of them and in three after Holm adjustment. Removing the ELM Simplifier (a deterministic key-value extractor) costs 2 to 9 points in eight of them, and that difference is not significant in any model on 41 cases. The two Gemma 4 models, both at Q4_K_M, go in opposite directions: the dense 31B loses 14.6 points (82.9 to 68.3) and the 26B A4B mixture-of-experts gains 2.0. That is one pair of models with no full-precision run, so the data do not show whether quantization or architecture is the cause.
- **Small models.** The eight models at 4B and below were run again with every raw answer saved. Only MedGemma 1.5 4B (64.9%, by less than two cases) is above the 61.0% baseline, and its 95% Wilson interval includes the baseline. MedGemma 4B and Qwen-2.5-3B (39.0%) answer "valid" for every case, which the raw answers confirm. Llama-3.2-1B (36.1%) gives no verdict in 58 of 205 answers. Size is confounded with model family and precision, so this describes these 19 models and is not a parameter threshold.
- **Prompt wording.** In single runs, no prompt strategy differs significantly from the standard prompt for any of six models (Qwen3-32B, GPT-OSS 120B and 20B, Qwen3.8-27B, Kimi K3.1 Pro and Amazon Ergo 1.0; 75.6% to 95.1% across five strategies). Earlier scores of 39.0% to 75.6% under the minimal, structured and chain-of-thought prompts were scoring artifacts. The models wrote the verdict in Markdown, which the first parser read as "valid", or wrote "ERRORS: None" and then an explanation in bullets, which the parser read as a list of errors until 2026-12-06. Qwen3-32B was run again from its open weights with every answer saved, and its five strategies now score 87.8% to 90.2%. The Llama 3.3 70B column was removed, because the model could not be run again.

See [`cdr_elmjson_validator/`](../../tree/experiments/cdr_elmjson_validator) on the experiments branch.

### 4. Automated CPT and ICD-10 coding
Multi-label coding from clinical notes on MDACE Profee: **312 MIMIC-III notes over 61 CPT codes, and 578 notes over 673 ICD-10-CM codes**. Hosted models (Claude Sonnet 5, GPT-OSS-120B, Qwen3.6-27B) against self-hosted quantised models (Muse Glimmer 30B, Gemma 4 26B-A4B) on the same gold labels, prompt and candidate lists. Every number carries a bootstrap 95% interval over notes (the notes come from 49 and 52 admissions, and resampling admissions makes the intervals 1.1 to 2.1 times as wide), and a run that fails more than 5% of its notes is quarantined rather than scored.

- **The candidate space is most of the result.** Offering a model only the note's correct codes puts precision at or within a rounding of 1.000, so that score is a recall ceiling and not a deployment estimate. Qwen3.6-27B scores **0.815 micro F1 on ICD-10 at gold candidates and 0.528 when all 673 codes of the label space are offered**. That label space is under 1% of ICD-10-CM, so the second number is still easier than coding against a real catalogue. Published coding numbers that do not say which condition they measured are not comparable with either.
- **The long tail is where the collapse happens.** With all 673 codes offered the best model reaches 0.755 F1 on the ten most frequent ICD-10 codes and 0.344 on codes with five or fewer gold mentions. A single macro F1 hides that gap.
- **Self-hosting costs about ten points.** Muse Glimmer 30B at roughly 4-bit reaches 0.423 on ICD-10 full against 0.528 for the best hosted model, with no note text leaving our own GPU, though at a 4.0% note-failure rate that sits just inside the quarantine ceiling. That is the privacy-versus-accuracy trade in the form a deployment decision actually takes.

Ranked tables, frequency bands, paired significance tests and quarantined runs: [`coding_bench/results/LEADERBOARD.md`](../../blob/experiments/coding_bench/results/LEADERBOARD.md). The board is generated from committed run records and CI fails if it is stale.

An earlier `automated_coding/` package covered the CPT half with traditional NLP baselines. It was retired once `coding_bench` covered the same ground with a gold-set contract, a prediction cache and per-run provenance, and its numbers are not comparable with the board above. It remains in git history on the experiments branch.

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
