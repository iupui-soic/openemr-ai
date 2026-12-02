"""
Normalized WER for all 11 ASR models on PriMock57 and Fareez, with paired bootstrap intervals.

The main ASR table removes only case and punctuation before scoring. That counts "I've" against
"i have" and "three" against "3" as errors, so a model that writes numbers as digits or expands
contractions is penalised for formatting. Only the three models run by speech_llm_wer.py had a
normalized score (column wer_norm). This script gives every model one, from the stored reference
and hypothesis text, so no audio is transcribed again.

For each model and file it computes:
  wer_basic  case and punctuation removed (the convention of the main table)
  wer_norm   the Whisper English text normalizer applied to both texts (numbers as digits,
             contractions expanded, British and American spellings unified, fillers dropped)

Fareez references have the "D:" and "P:" speaker labels removed, and the two references with
text-encoding errors (RES0002, RES0054) are left out, as in revision_asr_fareez_wer.py.

The institutional and Kaggle result files hold scores only, with no text, so they cannot be
rescored here. Their normalized scores exist only for the three speech_llm_wer.py models.

Models are compared with a paired bootstrap over the files that both models of a pair completed
(10,000 resamples of files). A difference is marked significant when its 95% interval excludes zero.

A mean over files is sensitive to a single file on which a model loops or stops early, so the
summary also gives the median and names each model's worst file.

Outputs, in rag_models/results/revision/:
  asr_normalized_wer_per_file.csv   one row per dataset, model and file (scores only, no text)
  asr_normalized_wer_summary.csv    one row per dataset and model
  asr_normalized_wer_pairwise.csv   one row per dataset and model pair

Run: python scripts/revision_asr_normalized_wer.py --repo . > rag_models/results/revision/asr_normalized_wer_output.txt
Needs numpy, pandas, jiwer and whisper-normalizer. About 1 minute.
"""
import argparse
import itertools
import re
import sys
import unicodedata

import jiwer
import numpy as np
import pandas as pd
from whisper_normalizer.english import EnglishTextNormalizer

NAMES = {
    "parakeet-tdt-06b-v2": "Parakeet TDT 0.6B v2",
    "granite-speech": "Granite Speech 5.0 2B",
    "groq": "Groq Whisper v3 Turbo",
    "voxtral-mini": "Voxtral Mini 3B",
    "parakeet": "Parakeet TDT 1.1B",
    "qwen3-asr": "Qwen3-ASR-1.7B",
    "canary": "Canary 1B-v2",
    "whisper-v3": "Whisper Large v3",
    "whisper-turbo": "Whisper Large v3 Turbo",
    "ishiki-asr": "Ishiki ASR 1.0",
    "medasr": "MedASR",
}
DATASETS = {"primock57": "PriMock57", "fareez": "Fareez OSCE"}
CORRUPT = {"RES0002", "RES0054"}
PUNCT = {i: None for i in range(sys.maxunicode + 1) if unicodedata.category(chr(i)).startswith("P")}
TAG = re.compile(r"(?:(?<=\s)|^)[DP]:(?=\s|$)")
# Whisper Large v3 completed 83 of the 270 Fareez files, so it is left out of the common subset
# that the ranks are computed on. Its own row is still reported, on the files it completed.
MIN_SHARE_FOR_COMMON = 0.5

_normalizer = EnglishTextNormalizer()


def basic(text):
    return " ".join(str(text).translate(PUNCT).lower().split())


def normalized(text):
    return " ".join(_normalizer(str(text)).split())


def edits_and_words(ref, hyp):
    """Word edits and reference length. An empty hypothesis counts every reference word as deleted."""
    n = len(ref.split())
    if n == 0:
        return np.nan, 0
    if not hyp.strip():
        return n, n
    out = jiwer.process_words(ref, hyp)
    return out.substitutions + out.deletions + out.insertions, n


def completed(d):
    ok = d.transcript.notna() & (d.transcript.astype(str).str.strip() != "")
    if "error" in d:
        ok &= d.error.isna()
    return d[ok]


def score_file(path, dataset):
    d = completed(pd.read_csv(path))
    if dataset == "fareez":
        d = d[~d.name.isin(CORRUPT)]
    rows = []
    for r in d.itertuples(index=False):
        ref = TAG.sub(" ", str(r.ground_truth)) if dataset == "fareez" else str(r.ground_truth)
        eb, nb = edits_and_words(basic(ref), basic(r.transcript))
        en, nn = edits_and_words(normalized(ref), normalized(r.transcript))
        rows.append(dict(name=r.name, edits_basic=eb, ref_words_basic=nb, wer_basic=eb / nb if nb else np.nan,
                         edits_norm=en, ref_words_norm=nn, wer_norm=en / nn if nn else np.nan,
                         wer_norm_stored=getattr(r, "wer_norm", np.nan)))
    return pd.DataFrame(rows)


def bootstrap_mean_ci(x, rng, B):
    idx = rng.integers(0, len(x), size=(B, len(x)))
    means = x[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    repo = a.repo.rstrip("/")
    res = f"{repo}/openemr_whisper_wer/results"
    out = f"{repo}/rag_models/results/revision"
    rng = np.random.default_rng(a.seed)
    pd.set_option("display.width", 250)

    per_file, summary, pairwise = [], [], []
    for ds, ds_name in DATASETS.items():
        scores = {}
        for k in NAMES:
            s = score_file(f"{res}/{ds}-{k}.csv", ds)
            s.insert(0, "model", k)
            s.insert(0, "dataset", ds)
            scores[k] = s
            per_file.append(s)
        basic_w = pd.DataFrame({k: s.set_index("name").wer_basic for k, s in scores.items()})
        norm_w = pd.DataFrame({k: s.set_index("name").wer_norm for k, s in scores.items()})
        n_files = len(norm_w)
        in_common = [k for k in NAMES if norm_w[k].notna().sum() >= MIN_SHARE_FOR_COMMON * n_files]
        common = norm_w[in_common].dropna().index

        print(f"\n{'=' * 110}\n{ds_name}: {n_files} files, {len(common)} completed by all of "
              f"{len(in_common)} models (left out of the common subset: "
              f"{', '.join(NAMES[k] for k in NAMES if k not in in_common) or 'none'})\n{'=' * 110}")

        # Check against the scores that speech_llm_wer.py stored for its three models. The basic
        # WER reproduces the stored value exactly on every file. The normalized WER differs by a
        # fraction of a point on some files, because the normalizer's word lists differ between
        # versions of whisper-normalizer (1.0.1 here). Every model in this script goes through
        # the same version, so the comparison between models is not affected.
        for k, s in scores.items():
            stored = s.wer_norm_stored.astype(float)
            if stored.notna().any():
                diff = (s.wer_norm - stored).abs().max()
                print(f"check {NAMES[k]}: stored wer_norm mean {100 * stored.mean():.2f}, recomputed "
                      f"{100 * s.wer_norm.mean():.2f}, largest per-file difference {100 * diff:.2f} points")

        rank_basic = basic_w.loc[common, in_common].mean().rank(method="min")
        rank_norm = norm_w.loc[common, in_common].mean().rank(method="min")
        for k in NAMES:
            s = scores[k]
            x = s.wer_norm.to_numpy(dtype=float)
            lo, hi = bootstrap_mean_ci(x, rng, a.resamples)
            summary.append(dict(
                dataset=ds, key=k, model=NAMES[k], files=len(s),
                wer_basic=round(100 * s.wer_basic.mean(), 2),
                wer_norm=round(100 * x.mean(), 2),
                wer_norm_ci_lo=round(100 * lo, 2), wer_norm_ci_hi=round(100 * hi, 2),
                wer_norm_pooled=round(100 * s.edits_norm.sum() / s.ref_words_norm.sum(), 2),
                wer_norm_median=round(100 * float(np.median(x)), 2),
                worst_file=s.name.iloc[int(np.argmax(x))], worst_wer_norm=round(100 * x.max(), 1),
                wer_basic_common=round(100 * basic_w.loc[common, k].mean(), 2) if k in in_common else np.nan,
                wer_norm_common=round(100 * norm_w.loc[common, k].mean(), 2) if k in in_common else np.nan,
                rank_basic_common=int(rank_basic[k]) if k in in_common else np.nan,
                rank_norm_common=int(rank_norm[k]) if k in in_common else np.nan,
            ))

        for ka, kb in itertools.combinations(NAMES, 2):
            both = norm_w[[ka, kb]].dropna()
            d = (both[ka] - both[kb]).to_numpy(dtype=float)
            idx = rng.integers(0, len(d), size=(a.resamples, len(d)))
            lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
            pairwise.append(dict(dataset=ds, model_a=NAMES[ka], model_b=NAMES[kb], n_common=len(d),
                                 delta_norm_a_minus_b=round(100 * d.mean(), 2),
                                 ci_lo=round(100 * lo, 2), ci_hi=round(100 * hi, 2),
                                 significant=bool(lo > 0 or hi < 0)))

        S = pd.DataFrame([r for r in summary if r["dataset"] == ds]).sort_values("wer_norm")
        print("\nPer-model scores, sorted by normalized WER (percent). The interval is a bootstrap over files.\n"
              "The 'common' columns and the ranks use only the files completed by every model in the common subset.")
        print(S.drop(columns=["dataset", "key"]).to_string(index=False))

        P = pd.DataFrame([r for r in pairwise if r["dataset"] == ds])
        order = S.model.tolist()
        best = order[0]
        tied = P[((P.model_a == best) | (P.model_b == best)) & ~P.significant]
        tied_names = sorted(set(tied.model_a) | set(tied.model_b) - {best}, key=order.index)
        tied_names = [m for m in tied_names if m != best]
        print(f"\nLowest normalized WER: {best}. Not separated from it by the paired bootstrap: "
              f"{', '.join(tied_names) or 'none'}.")
        n_sig = int(P.significant.sum())
        print(f"Model pairs with a significant difference: {n_sig} of {len(P)}.")
        adjacent = [(order[i], order[i + 1]) for i in range(len(order) - 1)]
        print("\nAdjacent models in the normalized ranking (delta is first minus second, percentage points):")
        for m1, m2 in adjacent:
            row = P[((P.model_a == m1) & (P.model_b == m2)) | ((P.model_a == m2) & (P.model_b == m1))].iloc[0]
            sign = 1 if row.model_a == m1 else -1
            lo, hi = sorted((sign * row.ci_lo, sign * row.ci_hi))
            print(f"  {m1:26s} vs {m2:26s} n={row.n_common:3d}  delta {sign * row.delta_norm_a_minus_b:+6.2f} "
                  f"[{lo:+6.2f}, {hi:+6.2f}]  {'significant' if row.significant else 'not significant'}")

    PF = pd.concat(per_file, ignore_index=True).drop(columns=["wer_norm_stored"])
    PF.to_csv(f"{out}/asr_normalized_wer_per_file.csv", index=False, float_format="%.6f")
    pd.DataFrame(summary).to_csv(f"{out}/asr_normalized_wer_summary.csv", index=False)
    pd.DataFrame(pairwise).to_csv(f"{out}/asr_normalized_wer_pairwise.csv", index=False)
    print(f"\nSaved asr_normalized_wer_per_file.csv, asr_normalized_wer_summary.csv and "
          f"asr_normalized_wer_pairwise.csv in rag_models/results/revision/")


if __name__ == "__main__":
    main()
