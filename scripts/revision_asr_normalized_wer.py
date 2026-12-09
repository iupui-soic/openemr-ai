"""
Normalized WER for all 12 ASR models on PriMock57 and Fareez, with paired bootstrap intervals.

The main ASR table removes only case and punctuation before scoring. That counts "I've" against
"i have" and "three" against "3" as errors, so a model that writes numbers as digits or expands
contractions is penalised for formatting. Only the four models run by speech_llm_wer.py had a
normalized score (column wer_norm). This script gives every model one, from the stored reference
and hypothesis text, so no audio is transcribed again.

For each model and file it computes:
  wer_basic  case and punctuation removed (the convention of the main table)
  wer_norm   the Whisper English text normalizer applied to both texts (numbers as digits,
             contractions expanded, British and American spellings unified, fillers dropped)

Fareez references have the "D:" and "P:" speaker labels removed, and the two references with
text-encoding errors (RES0002, RES0054) are left out, as in revision_asr_fareez_wer.py.

The institutional and Kaggle result files of the WER workflow hold scores only, with no text
(except kaggle-results-parakeet-tdt-06b-v2.csv), so they are not rescored here. Their normalized
scores in the README are the means of the wer_norm column that each model stores at run time.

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
from scipy import stats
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
    "medgemma-2-e4b": "MedGemma 2 E4B",
}
# Models added after the first eleven. Their intervals, and those of the pairs they are in,
# draw from generators of their own, so that the first eleven models' intervals and pairwise
# resamples stay as they were.
ADDED_LATER = {"medgemma-2-e4b"}
DATASETS = {"primock57": "PriMock57", "fareez": "Fareez OSCE"}
CORRUPT = {"RES0002", "RES0054"}
PUNCT = {i: None for i in range(sys.maxunicode + 1) if unicodedata.category(chr(i)).startswith("P")}
TAG = re.compile(r"(?:^|(?<=\n))[ \t]*[DPdp]:+\s*|(?:(?<=\s)|^)[DP]:(?=\s|$)")
# A model that completed fewer than half of a dataset's files is left out of the common subset
# that the ranks are computed on, and its own row is still reported on the files it completed.
# That was Whisper Large v3 on Fareez (83 of 270 files) until its rerun of 2026-12-06.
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


def bca_mean_ci(x, rng, B):
    """Bias-corrected and accelerated interval. With one extreme file the percentile interval
    is too narrow on the high side, and this one is not."""
    r = stats.bootstrap((x,), np.mean, n_resamples=B, method="BCa", random_state=rng)
    return r.confidence_interval.low, r.confidence_interval.high


def holm(p):
    """Holm step-down adjustment of a list of P values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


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
    # A second generator for the BCa intervals, so that the percentile intervals and the
    # pairwise resamples draw the same numbers as before those intervals were added.
    rng_bca = np.random.default_rng(a.seed + 1)
    rng_later = np.random.default_rng(a.seed + 2)
    rng_later_bca = np.random.default_rng(a.seed + 3)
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

        # Check against the scores that speech_llm_wer.py stored for its four models. The basic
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
            g, g_bca = (rng_later, rng_later_bca) if k in ADDED_LATER else (rng, rng_bca)
            lo, hi = bootstrap_mean_ci(x, g, a.resamples)
            bca_lo, bca_hi = bca_mean_ci(x, g_bca, a.resamples)
            summary.append(dict(
                dataset=ds, key=k, model=NAMES[k], files=len(s),
                wer_basic=round(100 * s.wer_basic.mean(), 2),
                wer_norm=round(100 * x.mean(), 2),
                wer_norm_ci_lo=round(100 * lo, 2), wer_norm_ci_hi=round(100 * hi, 2),
                wer_norm_bca_lo=round(100 * bca_lo, 2), wer_norm_bca_hi=round(100 * bca_hi, 2),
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
            g, g_bca = (rng_later, rng_later_bca) if ADDED_LATER & {ka, kb} else (rng, rng_bca)
            idx = g.integers(0, len(d), size=(a.resamples, len(d)))
            boot = d[idx].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            bca_lo, bca_hi = bca_mean_ci(d, g_bca, a.resamples)
            # Two-sided bootstrap P value from the same resamples: twice the smaller share of
            # resampled mean differences on either side of zero.
            p = min(1.0, 2 * min((np.sum(boot <= 0) + 1) / (len(boot) + 1),
                                 (np.sum(boot >= 0) + 1) / (len(boot) + 1)))
            pairwise.append(dict(dataset=ds, model_a=NAMES[ka], model_b=NAMES[kb], n_common=len(d),
                                 delta_norm_a_minus_b=round(100 * d.mean(), 2),
                                 ci_lo=round(100 * lo, 2), ci_hi=round(100 * hi, 2),
                                 ci_bca_lo=round(100 * bca_lo, 2), ci_bca_hi=round(100 * bca_hi, 2),
                                 significant=bool(lo > 0 or hi < 0),
                                 significant_bca=bool(bca_lo > 0 or bca_hi < 0), p_boot=p))

        # Holm adjustment over the 66 pairs of this dataset.
        rows = [r for r in pairwise if r["dataset"] == ds]
        for r, q in zip(rows, holm([r["p_boot"] for r in rows])):
            r["p_holm"] = round(float(q), 4)
            r["p_boot"] = round(float(r["p_boot"]), 4)
            r["significant_holm"] = bool(q < 0.05)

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
        n_sig_bca = int(P.significant_bca.sum())
        print(f"Model pairs with a significant difference (percentile 95% CI): {n_sig} of {len(P)} "
              f"(BCa 95% CI: {n_sig_bca} of {len(P)}). "
              f"After Holm adjustment over the {len(P)} pairs: {int(P.significant_holm.sum())}.")
        lost = P[P.significant & ~P.significant_holm]
        for r in lost.itertuples(index=False):
            print(f"  no longer significant after Holm: {r.model_a} vs {r.model_b} "
                  f"(P {r.p_boot:.4f}, adjusted {r.p_holm:.4f})")
        bca_diff = P[P.significant != P.significant_bca]
        for r in bca_diff.itertuples(index=False):
            print(f"  percentile vs BCa differ (unadjusted): {r.model_a} vs {r.model_b} "
                  f"(pct [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}], BCa [{r.ci_bca_lo:+.2f}, {r.ci_bca_hi:+.2f}], P_holm {r.p_holm:.4f})")
        adjacent = [(order[i], order[i + 1]) for i in range(len(order) - 1)]
        print("\nAdjacent models in the normalized ranking (delta is first minus second, percentage points):")
        for m1, m2 in adjacent:
            row = P[((P.model_a == m1) & (P.model_b == m2)) | ((P.model_a == m2) & (P.model_b == m1))].iloc[0]
            sign = 1 if row.model_a == m1 else -1
            lo, hi = sorted((sign * row.ci_lo, sign * row.ci_hi))
            blo, bhi = sorted((sign * row.ci_bca_lo, sign * row.ci_bca_hi))
            verdict = ("significant (Holm)" if row.significant_holm
                       else ("unadjusted only (fails Holm)" if row.significant else "not significant"))
            print(f"  {m1:26s} vs {m2:26s} n={row.n_common:3d}  delta {sign * row.delta_norm_a_minus_b:+6.2f} "
                  f"pct[{lo:+6.2f}, {hi:+6.2f}] BCa[{blo:+6.2f}, {bhi:+6.2f}]  {verdict}")

    PF = pd.concat(per_file, ignore_index=True).drop(columns=["wer_norm_stored"])
    PF.to_csv(f"{out}/asr_normalized_wer_per_file.csv", index=False, float_format="%.6f")
    pd.DataFrame(summary).to_csv(f"{out}/asr_normalized_wer_summary.csv", index=False)
    pd.DataFrame(pairwise).to_csv(f"{out}/asr_normalized_wer_pairwise.csv", index=False)
    print(f"\nSaved asr_normalized_wer_per_file.csv, asr_normalized_wer_summary.csv and "
          f"asr_normalized_wer_pairwise.csv in rag_models/results/revision/")


if __name__ == "__main__":
    main()
