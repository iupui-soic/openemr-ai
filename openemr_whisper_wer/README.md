# ASR Word Error Rate

Scripts and per-file results for the ASR benchmark. The result tables and findings are in the [main README](../README.md#ambient-listening-asr-model-evaluation-word-error-rate). This file holds how to run the models and where each value in those tables comes from.

## Running

```bash
cd openemr_whisper_wer
pip install -r requirements.txt
```

Institutional recordings (the default dataset, read from Notion with `NOTION_API_KEY`):

```bash
python whisper_wer.py --output results.csv
python canary_wer.py --output results.csv
python parakeet_wer.py --output results.csv
python wlv3t_on_groq.py --output results.csv
python medasr_wer.py --output results.csv
python speech_llm_wer.py --model qwen3-asr --output results.csv      # also granite-speech, ishiki-asr
python voxtral_mini_modal.py --output results.csv
```

Kaggle utterances: add `--kaggle --output-dir ./results` to the same commands, after a one-time download to a Modal volume:

```bash
KAGGLE_USERNAME=xxx KAGGLE_KEY=xxx modal run kaggle_dataset.py
python whisper_wer.py --kaggle --loop-guards --output-dir ./results   # --loop-guards: both Whisper models as reported (add --use-large-v3 for Large v3)
```

PriMock57 and Fareez OSCE (local datasets):

```bash
# PriMock57 (~4GB, requires git-lfs)
cd data && git clone https://github.com/babylonhealth/primock57.git && cd ..
# Fareez OSCE (~1GB): https://springernature.figshare.com/collections/5545842 ; unpack under data/fareez_osce/

python whisper_wer.py --local-dataset primock57 --loop-guards --output results/primock57-whisper-turbo.csv
python whisper_wer.py --local-dataset primock57 --loop-guards --output results/primock57-whisper-v3.csv --use-large-v3
# A long run can be split over N containers: add --shard K/N to each of N processes, then --merge-shards N
python canary_wer.py --local-dataset primock57 --output results/primock57-canary.csv
python parakeet_wer.py --local-dataset primock57 --output results/primock57-parakeet.csv
python wlv3t_on_groq.py --local-dataset primock57 --output results/primock57-groq.csv
python medasr_wer.py --local-dataset primock57 --output results/primock57-medasr.csv
# Same for Fareez: replace primock57 with fareez.

# Qwen3-ASR, Granite Speech and Ishiki ASR. A run that stops continues with the same command.
python speech_llm_wer.py --model qwen3-asr --local-dataset primock57 --workers 2 --output results/primock57-qwen3-asr.csv
python speech_llm_wer.py --model qwen3-asr --local-dataset fareez --workers 2 --output results/fareez-qwen3-asr.csv
```

Summary table of the institutional and Kaggle means: `cd .. && python scripts/generate_tables.py`. The PriMock57 and Fareez values come from the two scripts below, which remove the Fareez speaker labels. Normalized WER and the paired bootstrap between models: `scripts/revision_asr_normalized_wer.py` (see [`scripts/README.md`](../scripts/README.md)).

## Where the values come from

**Institutional and Kaggle.** The values of the ten models in the WER workflow (Parakeet TDT 1.1B, Canary 1B-v2, Groq Whisper v3 Turbo, Whisper Large v3 Turbo, Whisper Large v3, MedASR, Voxtral Mini 3B, Qwen3-ASR-1.7B, Granite Speech 5.0 2B and Ishiki ASR 1.0) are from the workflow runs of 2026-11-26 and are the means of the per-file scores in `results/institutional-*.csv` and `results/kaggle-*.csv`. Values that changed from the runs before that date: Groq institutional 9.60 to 8.48 and Kaggle 14.91 to 15.05, Whisper Large v3 Turbo 14.02 to 13.88 and 23.92 to 23.88, MedASR institutional 44.01 to 43.94. The Kaggle files of Whisper Large v3 Turbo and Whisper Large v3 were replaced on 2026-12-06 (see the Whisper reruns below).

**Run-to-run variation.** The workflow was run several times that day, and the table holds the last run of each model. The six older models were run twice, and the second run reproduced 11 of their 12 result files exactly (Whisper Large v3's institutional mean moved from 17.13 to 17.11). Ishiki ASR 1.0 gave identical files in both of its runs. Two models vary more between runs: Qwen3-ASR-1.7B gave 13.22, 13.36 and 13.22 on Kaggle (6 of 385 files differ), and Granite Speech 5.0 2B gave 7.66, 7.06 and 7.58 on the institutional recordings, where one recording (`arthritis`) scored 9.80% in two runs and 7.45% in one. With six recordings, a difference of about half a point between two models on the institutional set is within this variation.

**PriMock57 and Fareez.** Qwen3-ASR-1.7B, Granite Speech 5.0 2B and Ishiki ASR 1.0 were added on 2026-11-26. Their values are from the local dataset mode of `speech_llm_wer.py` (`primock57-*.csv` and `fareez-*.csv` for `qwen3-asr`, `granite-speech` and `ishiki-asr`). All 57 PriMock57 recordings and all 270 Fareez recordings were scored for each. The PriMock57 and Fareez values of Voxtral Mini 3B and the PriMock57 value of Parakeet TDT 0.6B v2 are from local scripts (`voxtral_mini_wer.py`, `parakeet_06b_v2_wer.py`) on a local RTX 6000 Ada. The Fareez value of Parakeet TDT 0.6B v2 is from `parakeet_06b_v2_modal.py` on a 40 GB A100: its 20 failed recordings report an out-of-memory error on a GPU with 39.49 GiB.

**Voxtral token limit and the rerun of 2026-12-06.** `voxtral_mini_wer.py` generated at most 2,048 new tokens per recording when the first PriMock57 and Fareez transcripts were made. By the rule in `scripts/revision_asr_voxtral_cap.py` (the last 20 or more reference words have no match in the transcript), 14 of the 57 PriMock57 transcripts and 28 of the 270 Fareez transcripts were incomplete, and none of the Groq Whisper v3 Turbo transcripts of the same audio was. The limit now scales with the length of the recording (about 8 tokens per second of audio, at most 8,192), as in `speech_llm_wer.py`, and all 329 recordings were transcribed again on the same RTX 6000 Ada machine with `voxtral_mini_wer.py --shard`. Of the 285 transcripts that were complete before, 282 are word for word the same, and the other three gained 1 to 13 words at the end. All 28 Fareez transcripts are now complete (mean WER of those 28: 22.04 before, 13.12 now), and the Fareez mean moved from 13.87 to 12.94. Twelve of the 14 PriMock57 transcripts are complete and score lower. The other two are loops and not cut-off transcripts: `day5_consultation12` is the word "um" 2,327 times after the first 300 words, and in `day2_consultation04` the doctor asks the patient to start counting and the transcript counts upward until the limit. Both did the same under the old limit, and the longer limit lets them run longer (214.2% to 300.6% and 64.5% to 126.9%), so the PriMock57 mean moved from 25.15 to 25.63 while the median fell from 19.93 to 19.35. Without those two recordings the mean is 18.79. The first transcripts are in the git history (commit `d2583b2`), not in the tree. The `compute_s` column of the rerun files is not a speed measurement, because two processes shared each GPU. A separate pass with one process on each GPU gave the same 329 transcripts, and its per-file times are in `results/voxtral-mini-timing.csv` (19.4 times real time on PriMock57 and 26.4 on Fareez, against 20.5 and 26.7 in the first run with the 2,048-token limit). The institutional recordings (at most 882 transcribed words) and the Kaggle utterances were never affected. `voxtral_mini_modal.py` has the same scaled limit for the institutional recordings.

**The Whisper reruns of 2026-12-06.** Without `--loop-guards`, `whisper_wer.py` runs the Hugging Face pipeline on 30 s chunks with its default decoding settings and lets the model guess the language. The first runs of Whisper Large v3 Turbo and Whisper Large v3 were made that way. On Kaggle the Turbo mean of 23.88% included one 12-word utterance (`1249120_44387284_64093494.wav`) with 432 inserted words, which scored 3,666.7%. On the institutional, PriMock57 and Fareez recordings the chunked Turbo transcripts had about 3 to 4 times as many inserted words as the same model through the Groq API (430 against 159, 4,677 against 1,383 and 27,745 against 7,263). With `--loop-guards` each recording is decoded in sequence with the settings of the model card and the language set to English (`LOOP_GUARD_KWARGS`). The Kaggle, PriMock57 and Fareez files of both models in `results/` are from that rerun.

- Whisper Large v3 Turbo: 14.20% on Kaggle (median 7.14%, the utterance above scores 150%), 18.69% on PriMock57 with 1,294 inserted words, and 7,666 inserted words on Fareez (13.39% with the speaker labels removed, against 19.03%).
- Whisper Large v3: 14.85% on Kaggle (19.35% in the first run), 18.36% on PriMock57 with 1,320 inserted words (22.28% and 5,235), and all 270 Fareez files (13.47% with the speaker labels removed, against 17.80% on the 83 files that the first run completed).
- A first pass of the rerun did not set the language. On Kaggle Whisper Large v3 then answered 23 accented utterances in Malay, Hindi or Punjabi and Turbo 3, which gave 21.98% and 14.91%. On PriMock57 and Fareez all 329 Turbo transcripts are the same with and without the setting.
- The Fareez run of Whisper Large v3 was split over six containers with `--shard`. The decoding time was not recorded.

The institutional files of both models are still from the chunked runs, because those recordings are reached only by the workflow. The first files are in the git history (commit `362bab7` for Whisper Large v3 Turbo, `6d35c44` for Whisper Large v3). The workflow passes `--loop-guards` for the Kaggle runs of both models.

**Fareez references.** Fareez WER is computed with the "D:" and "P:" speaker labels removed from every reference. Two references with text-encoding errors (RES0002, RES0054) are excluded, which leaves 270 of the 272 files. Earlier versions of the table removed the labels for Voxtral Mini 3B only, which inflated the Fareez WER of every other model. Those values (for example 14.50% for Voxtral and 18.63% for Parakeet TDT 0.6B v2) are superseded. Per-file values are in `rag_models/results/revision/fareez_wer_labels_removed.csv` and are reproduced by `scripts/revision_asr_fareez_wer.py`.

**Normalized WER.** The normalized PriMock57 and Fareez values of all 11 models are from `scripts/revision_asr_normalized_wer.py`, which reads the reference and transcript stored in `results/primock57-*.csv` and `results/fareez-*.csv`, applies the same Fareez label removal and exclusions, and compares models with a paired bootstrap over files (10,000 resamples). The values for Ishiki ASR 1.0, Qwen3-ASR-1.7B and Granite Speech 5.0 2B differ by at most 0.06 points from the `wer_norm` means that `speech_llm_wer.py` stored for them (11.56, 11.63 and 15.10 on PriMock57; 8.47, 10.28 and 10.88 on Fareez), because the word lists of the normalizer differ between versions of the `whisper-normalizer` package. The case-and-punctuation WER recomputed by the same script matches the main table exactly. The institutional and Kaggle result files of the WER workflow hold scores only, with no text, so only the three models run by `speech_llm_wer.py` have a normalized score there (column `wer_norm`). Text is stored for Parakeet TDT 0.6B v2 on Kaggle (`results/kaggle-results-parakeet-tdt-06b-v2.csv`) and for Whisper Edge (`data/`), and neither has been scored with the normalizer. The script also gives a bias-corrected (BCa) interval for each model and a Holm-adjusted P value for each of the 55 pairs per dataset.

**GPU prices.** Modal's on-demand prices on 2026-11-26 were $1.10 per hour for an A10G (24 GB), $1.95 for an L40S (48 GB) and $2.10 for an A100 (40 GB). CPU and memory are billed on top. Whisper Edge transcripts were produced outside these scripts and the hardware is not recorded.

## Files

| File | Purpose |
|---|---|
| `whisper_wer.py`, `canary_wer.py`, `parakeet_wer.py`, `medasr_wer.py` | Whisper, Canary, Parakeet and MedASR evaluation |
| `wlv3t_on_groq.py` | Whisper Large v3 Turbo through the Groq API |
| `speech_llm_wer.py` | Qwen3-ASR, Granite Speech and Ishiki ASR |
| `voxtral_mini_modal.py`, `voxtral_mini_wer.py` | Voxtral Mini 3B on Modal and locally |
| `parakeet_06b_v2_modal.py`, `parakeet_06b_v2_wer.py`, `parakeet_06b_v2_wer_chunked.py` | Parakeet TDT 0.6B v2 on Modal and locally |
| `wer_utils.py` | WER calculation and the Notion and Kaggle fetchers |
| `primock57_utils.py`, `fareez_utils.py` | Dataset loaders (channel mixing, MP3 to WAV) |
| `kaggle_dataset.py` | Modal volume setup for the Kaggle data |
| `diarization/` | Diarization error rate scripts for the three conversation datasets |
| `results/` | Per-file WER result CSVs, one per model and dataset |

## Earlier scripts

The first version of this folder compared Whisper Edge and Whisper Web on the six institutional conversations and a set of audio files. Those scripts are kept:

- `calculate_wer.py` and `mean_wer.py`: WER of Whisper Web (base, tiny) and Whisper Edge on the six conversations.
- `wer_edge_kaggle.py`: average WER for Whisper Edge (`whisper_edge_transcripts_with_wer`).
- `whisper_edge_wer_map.py`: word-level error mappings for Whisper Edge (`whisper_edge_transcripts_with_alignment.csv`).
- `batch_ww_base.py` and `batch_ww_tiny.py`: WER and error-word mappings for the Whisper Web `base.en` and `tiny.en` models.
- `whisper_large_v3_turbo/`: Colab notebooks (`whisperlargev3turbo_c6.ipynb`, `wlargev3turbo_k_ds.ipynb`) for Whisper Large v3 Turbo WER and word alignment.
