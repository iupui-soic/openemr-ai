# ASR Word Error Rate

Scripts and per-file results for the ASR benchmark. The main table (WER after text normalization) and the findings are in the [main README](../README.md#ambient-listening-asr-model-evaluation-word-error-rate). This file holds the WER with only case and punctuation removed, how to run the models and where each value comes from.

## WER (%) with case and punctuation removed

Bold = lowest in column.

| Model | Hardware | Institutional (n=6) | Kaggle (n=385) | PriMock57 (n=57) | Fareez OSCE (n=270) |
|-------|----------|:-------------------:|:--------------:|:----------------:|:-------------------:|
| Voxtral Mini 3B (Mistral) | L40S / RTX 6000 Ada | **6.51** | 15.20 | 25.63 † | 12.94 |
| Parakeet TDT 0.6B v2 (NVIDIA) | RTX 6000 Ada / A10G | 7.09 | 14.57 | 18.16 | **12.76** |
| Qwen3-ASR-1.7B (Alibaba) | A10G | 7.24 | 13.22 | **14.66** | 14.55 |
| Granite Speech 5.0 2B (IBM) | A10G | 7.58 | 14.41 | 19.75 | 13.54 |
| Whisper Large v3 (OpenAI) | RTX 6000 Ada / A100 / A10G | 7.90 | 14.58 | 18.36 | 13.46 |
| Parakeet TDT 1.1B (NVIDIA) | RTX 6000 Ada / A100 / A10G | 8.30 | 16.28 | 17.06 | 12.78 |
| Groq Whisper v3 Turbo | Groq API | 8.48 | 14.34 | 18.87 | 13.61 |
| Whisper Large v3 Turbo (OpenAI) | RTX 6000 Ada / A100 / A10G | 8.48 | 14.35 | 18.69 | 13.39 |
| Canary 1B-v2 (NVIDIA) | A10G | 8.58 | 15.07 | 21.54 | 15.25 |
| MedGemma 2 E4B (Google) § | A10G / RTX 6000 Ada | 9.32 | 24.54 | 19.87 | 19.05 |
| Whisper Edge | Not recorded | 9.93 | 35.01 | Not run | Not run |
| Ishiki ASR 1.0 (Ishiki Labs) ‡ | L40S | 15.06 | **10.98** | 22.17 | 20.83 |
| MedASR (Google) | A10G | 43.94 | 39.26 | 64.59 | 43.94 |

- † Two PriMock57 recordings loop (300.6% and 126.9%). On the other 55 recordings Voxtral averages 18.79% (median over all 57: 19.35%).
- ‡ Ishiki ASR 1.0 returns text that is already normalized ("i have", "3"), and each such rewrite counts as an error here.
- § One Kaggle clip loops (922.7%). On the other 384 clips MedGemma 2 E4B averages 22.20% (median over all 385: 14.29%).
- No model is lowest on every dataset, and the order differs from the normalized table. The rank of each model under both scorings, on PriMock57 and Fareez, is in `rag_models/results/revision/asr_normalized_wer_summary.csv` (`rank_basic_common`, `rank_norm_common`).
- Whisper Edge has no normalized score, so it is in this table only.

## Running

```bash
cd openemr_whisper_wer
pip install -r requirements.txt
```

Institutional recordings (the default dataset, read from Notion with `NOTION_API_KEY`):

```bash
python whisper_wer.py --loop-guards --output results.csv            # add --use-large-v3 for Large v3
python canary_wer.py --output results.csv
python parakeet_wer.py --output results.csv
python parakeet_06b_v2_modal.py --output results.csv
python wlv3t_on_groq.py --output results.csv
python medasr_wer.py --output results.csv
python speech_llm_wer.py --model qwen3-asr --output results.csv      # also granite-speech, ishiki-asr, medgemma-2-e4b
python voxtral_mini_modal.py --output results.csv
```

Kaggle utterances: add `--kaggle --output-dir ./results` to the same commands, after a one-time download to a Modal volume:

```bash
KAGGLE_USERNAME=xxx KAGGLE_KEY=xxx modal run kaggle_dataset.py
python whisper_wer.py --kaggle --loop-guards --output-dir ./results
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
python parakeet_wer.py --local-dataset primock57 --local-attention --output results/primock57-parakeet.csv
python wlv3t_on_groq.py --local-dataset primock57 --output results/primock57-groq.csv
python medasr_wer.py --local-dataset primock57 --output results/primock57-medasr.csv
# Same for Fareez: replace primock57 with fareez.

# Qwen3-ASR, Granite Speech, Ishiki ASR and MedGemma 2 E4B. A run that stops continues with the same command.
python speech_llm_wer.py --model qwen3-asr --local-dataset primock57 --workers 2 --output results/primock57-qwen3-asr.csv
python speech_llm_wer.py --model qwen3-asr --local-dataset fareez --workers 2 --output results/fareez-qwen3-asr.csv
```

Summary table of the institutional and Kaggle means: `cd .. && python scripts/generate_tables.py`. Fareez WER, normalized WER and the comparison between models: `scripts/revision_asr_fareez_wer.py` and `scripts/revision_asr_normalized_wer.py` (see [`scripts/README.md`](../scripts/README.md)).

## Where the values come from

- **Institutional and Kaggle.** Means of the per-file scores in `results/institutional-*.csv` and `results/kaggle-*.csv`. These files hold scores only, with no text, so the normalized score is computed during the run and stored in the column `wer_norm`. The one exception is `results/kaggle-results-parakeet-tdt-06b-v2.csv`, which also keeps the reference and transcript of the public Kaggle utterances. A run of the institutional set outside the WER workflow writes the reference and the transcript to its output file: write that file outside the repository and copy only the score columns here (`scores_only` in `wer_utils.py`).
- **PriMock57 and Fareez.** `results/primock57-*.csv` and `results/fareez-*.csv` hold the reference and the transcript of every file. All 12 models completed 57 of 57 and 270 of 270 files. The table values are recomputed from these files by the two scripts above.
- **Fareez references.** The "D:" and "P:" speaker labels are removed from every reference, and two references with text-encoding errors (RES0002, RES0054) are excluded, which leaves 270 of 272 files.
- **Normalized WER.** The Whisper English text normalizer is applied to reference and transcript. Models are compared with a paired bootstrap over files (10,000 resamples), with a BCa interval per model and Holm-adjusted P values over the 66 pairs of a dataset. The values differ by at most 0.06 points from the `wer_norm` column that `speech_llm_wer.py` stored, because the word lists of the normalizer differ between versions of `whisper-normalizer`.

## Settings and quirks

- **Whisper Large v3 and Turbo** are run with `--loop-guards` on every dataset: each recording is decoded in sequence with the temperature fallback and thresholds of the model card, and the language is set to English (`LOOP_GUARD_KWARGS`). Without the flag the recording is cut into 30 s chunks, and the transcripts then hold several times as many inserted words. The WER workflow passes the flag.
- **Language.** Groq Whisper v3 Turbo is also called with `language="en"`. With no language set, Whisper answers some accented Kaggle utterances in another language.
- **Parakeet TDT 1.1B and 0.6B v2** use local attention (`rel_pos_local_attn`, context 256 on each side) and convolution chunking on PriMock57 and Fareez, so that recordings longer than about 15 minutes fit in GPU memory (`--local-attention` in `parakeet_wer.py`). The institutional recordings fit with full attention and are run that way. With local attention Parakeet TDT 1.1B scores 11.09 on them (8.08 normalized) in place of 8.30 (5.79). Kaggle utterances are shorter than the context, so the setting changes nothing there. The `compute_s` column of their Fareez files is the time per file on an RTX 6000 Ada, and `scripts/revision_cost.py` reads it.
- **Voxtral Mini 3B** generates at most about 8 tokens per second of audio (limit 8,192). Two PriMock57 recordings loop until that limit: `day5_consultation12` repeats "um" (300.6%) and `day2_consultation04` counts upward (126.9%). Without them the PriMock57 mean is 18.79. Its per-file times are in `results/voxtral-mini-timing.csv` (one process per GPU, 19.4 times real time on PriMock57 and 26.4 on Fareez). The `compute_s` column of its result files is not a speed measurement, because two processes shared each GPU.
- **Qwen3-ASR-1.7B** loops on one Fareez recording (`MSK0008`, 333% after normalization).
- **Granite Speech 5.0 2B** cuts long recordings at quiet points into pieces of at most 100 s.
- **Ishiki ASR 1.0** returns text that is already normalized ("i have", "3"), so it is penalized when only case and punctuation are removed.
- **MedASR** ends its output with a `</s>` token, which is removed before scoring.
- **MedGemma 2 E4B** takes at most 30 s of audio, so recordings are cut at quiet points and the pieces are transcribed one at a time. Each run of whitespace in its output, line breaks included, is stored as one space. PriMock57 and Fareez ran on Modal (A10G). The institutional recordings and Kaggle ran on an RTX 6000 Ada with the same transcription code, outside the WER workflow. It repeats a word, a short phrase or a brace 35 to 338 times in a row on 4 PriMock57 and 5 Fareez recordings and on one Kaggle clip. No PriMock57 or Fareez file is above 100% (worst 48.2% and 41.8%, median 19.15% and 18.67%). On Fareez it also writes a stray "ate]" (297 times in 151 transcripts), placeholders such as "[PatientName]" and dictation words such as "{period}", each an error in this table.
- **Run-to-run variation.** Repeated workflow runs gave 13.22 to 13.36 for Qwen3-ASR-1.7B on Kaggle and 7.06 to 7.66 for Granite Speech 5.0 2B on the institutional recordings. With six recordings, a difference of about half a point between two models on the institutional set is within this variation.
- **GPU prices.** Modal's on-demand prices on 2026-11-26 were $1.10 per hour for an A10G (24 GB), $1.95 for an L40S (48 GB) and $2.10 for an A100 (40 GB). CPU and memory are billed on top. The Whisper Edge transcripts were produced outside these scripts and their hardware is not recorded.

## Files

| File | Purpose |
|---|---|
| `whisper_wer.py`, `canary_wer.py`, `parakeet_wer.py`, `medasr_wer.py` | Whisper, Canary, Parakeet and MedASR evaluation |
| `wlv3t_on_groq.py` | Whisper Large v3 Turbo through the Groq API |
| `speech_llm_wer.py` | Qwen3-ASR, Granite Speech, Ishiki ASR and MedGemma 2 E4B |
| `voxtral_mini_modal.py`, `voxtral_mini_wer.py` | Voxtral Mini 3B on Modal and locally |
| `parakeet_06b_v2_modal.py`, `parakeet_06b_v2_wer.py`, `parakeet_06b_v2_wer_chunked.py` | Parakeet TDT 0.6B v2 on Modal and locally |
| `wer_utils.py` | WER calculation and the Notion and Kaggle fetchers |
| `primock57_utils.py`, `fareez_utils.py` | Dataset loaders (channel mixing, MP3 to WAV) |
| `kaggle_dataset.py` | Modal volume setup for the Kaggle data |
| `diarization/` | Diarization error rate scripts (pyannote 3.1). Only the PriMock57 result is kept (`results/primock57_der.csv`, mean DER 0.21), because it is the one dataset with timed speaker turns |
| `results/` | Per-file WER result CSVs, one per model and dataset |

## Earlier scripts

The first version of this folder compared Whisper Edge and Whisper Web on the six institutional conversations and a set of audio files. Those scripts are kept:

- `calculate_wer.py` and `mean_wer.py`: WER of Whisper Web (base, tiny) and Whisper Edge on the six conversations.
- `wer_edge_kaggle.py`: average WER for Whisper Edge (`whisper_edge_transcripts_with_wer`).
- `whisper_edge_wer_map.py`: word-level error mappings for Whisper Edge (`whisper_edge_transcripts_with_alignment.csv`).
- `batch_ww_base.py` and `batch_ww_tiny.py`: WER and error-word mappings for the Whisper Web `base.en` and `tiny.en` models.
- `whisper_large_v3_turbo/`: Colab notebooks (`whisperlargev3turbo_c6.ipynb`, `wlargev3turbo_k_ds.ipynb`) for Whisper Large v3 Turbo WER and word alignment.
