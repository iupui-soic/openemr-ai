"""
Automated metrics of a model the clinicians did not rate, beside the six rated models.

The model's notes are scored first with the same two scripts as the rated notes:
    python scripts/revision_round2_metrics.py --repo . --models amazon-ergo --out fareez_ergo_metrics.csv
    python scripts/revision_sota_metrics.py --repo . --models amazon-ergo --out fareez_ergo_sota_metrics.csv --transcripts packet
This script then prints, for every metric: the mean by model, the rank of the new model among the
seven, the paired difference from each rated model over the 40 conversations (95% bootstrap interval
over conversations, 5,000 resamples), and how the metric relates to the clinician composite on the
239 rated notes (Spearman rho, and the same adjusted for note length). The last column says how far a
difference on that metric can be read as a difference in rated quality.

Run from the repo root:
    python scripts/revision_ergo_comparison.py --repo . > rag_models/results/revision/ergo_comparison_output.txt
Writes ergo_metric_means.csv and ergo_metric_paired_differences.csv in rag_models/results/revision/.

Several unrated models can be given, each with its two metric files in the same order. The second and
later ones are also compared with those before them. The stored files hold Amazon Ergo with the study
prompt, Amazon Ergo with a 1,000-word limit added to it (amazon-ergo-1000w), Kimi K3.1 Pro with the
study prompt (kimi-k3.1-pro), and MedGemma 2 26B A4B and E4B with the study prompt:
    python scripts/revision_ergo_comparison.py --repo . \
        --models amazon-ergo amazon-ergo-1000w kimi-k3.1-pro medgemma-2-26b-a4b medgemma-2-e4b \
        --basic fareez_ergo_metrics.csv fareez_ergo_1000w_metrics.csv fareez_kimi_metrics.csv \
            fareez_medgemma2_26b_metrics.csv fareez_medgemma2_e4b_metrics.csv \
        --sota fareez_ergo_sota_metrics.csv fareez_ergo_1000w_sota_metrics.csv fareez_kimi_sota_metrics.csv \
            fareez_medgemma2_26b_sota_metrics.csv fareez_medgemma2_e4b_sota_metrics.csv \
        > rag_models/results/revision/ergo_comparison_output.txt
"""
import argparse, os
import numpy as np, pandas as pd
from scipy import stats

RATED = ["qwen3.8-27b", "gpt-oss-120b", "gpt-oss-20b", "qwen3-32b", "medgemma-4b", "llama-4-scout"]
DIMS = ["accuracy", "completeness", "organization", "conciseness", "clinical_utility", "overall_quality"]
METRICS = [  # column, label, higher is better (None: neither)
    ("summary_words", "Note length (words)", None),
    ("bleu", "BLEU", True), ("rouge_l", "ROUGE-L", True),
    ("sbert_similarity", "SBERT (default, 256 tokens)", True), ("bert_f1", "BERTScore F1 (default, 510 tokens)", True),
    ("medcat_entity_recall", "MedCAT entity recall", True), ("scispacy_entity_recall", "scispaCy entity recall", True),
    ("medcat_entity_precision", "MedCAT entity precision", True), ("scispacy_entity_precision", "scispaCy entity precision", True),
    ("bert_f1_full", "BERTScore F1 (full text)", True), ("sbert_full", "SBERT (full text)", True),
    ("bge_large_full", "BGE-large (full text)", True), ("pubmedbert_full", "S-PubMedBERT (full text)", True),
    ("nli_supported_frac_transcript", "NLI supported sentences (transcript)", True),
    ("nli_supported_frac_inputs", "NLI supported sentences (transcript + chart)", True),
    ("nli_contra_transcript", "NLI contradiction (transcript)", False),
    ("nli_contra_inputs", "NLI contradiction (transcript + chart)", False),
]
B, SEED = 5000, 2026
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)


def partial_spearman(x, y, z):
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    res = lambda r: r - np.polyval(np.polyfit(rz, r, 1), rz)
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--models", nargs="+", default=["amazon-ergo"], help="models the clinicians did not rate")
    ap.add_argument("--basic", nargs="+", default=["fareez_ergo_metrics.csv"], help="one file per model, from revision_round2_metrics.py")
    ap.add_argument("--sota", nargs="+", default=["fareez_ergo_sota_metrics.csv"], help="one file per model, from revision_sota_metrics.py")
    a = ap.parse_args()
    assert len(a.models) == len(a.basic) == len(a.sota), "give one --basic and one --sota file for each model"
    D = f"{os.path.abspath(a.repo)}/rag_models/results/revision"
    key = ["conversation", "model"]
    basic = pd.concat([pd.read_csv(f"{D}/fareez_automated_metrics.csv"), pd.read_csv(f"{D}/fareez_round2_metrics.csv")] +
                      [pd.read_csv(f"{D}/{f}") for f in a.basic], ignore_index=True)
    full = pd.concat([pd.read_csv(f"{D}/fareez_sota_metrics.csv")] + [pd.read_csv(f"{D}/{f}") for f in a.sota], ignore_index=True)
    df = basic.merge(full, on=key, how="outer", validate="one_to_one")
    models = RATED + a.models
    df = df[df.model.isin(models)]
    cols = [c for c, _, _ in METRICS if c in df.columns]
    label = {c: l for c, l, _ in METRICS}; better = {c: h for c, _, h in METRICS}
    print(f"Notes: " + ", ".join(f"{m} {int((df.model == m).sum())}" for m in models))

    ratings = pd.read_csv(f"{D}/round2_ratings_long.csv")
    grp = ratings.groupby(key)[DIMS]
    note = pd.DataFrame({"composite": (grp.sum().sum(axis=1) / grp.count().sum(axis=1)).round(12)}).reset_index()
    rated = df.merge(note, on=key)
    means = df.groupby("model")[cols].mean().reindex(models)
    means["clinician_composite"] = note.groupby("model").composite.mean().reindex(models)
    means.to_csv(f"{D}/ergo_metric_means.csv")

    print(f"\n== Mean by model ({', '.join(a.models)}: not rated by the clinicians)")
    print(means.T.rename(index=label).round(3).to_string())

    rng = np.random.default_rng(SEED)
    wide = {c: df.pivot(index="conversation", columns="model", values=c) for c in cols}
    rows = []
    for k, new in enumerate(a.models):
        print(f"\n== {new}: rank among the six rated models and itself, and what each metric says about rated quality")
        print("   (rho: Spearman correlation with the clinician composite over the 239 rated notes; adj.: adjusted for note length)")
        print(f"{'metric':46s} {new[:18]:>18s} {'rank':>5s} {'range of rated models':>23s} {'rho':>6s} {'adj.':>6s}")
        for c in cols:
            ok = rated[list(dict.fromkeys([c, "composite", "summary_words"]))].dropna()
            rho = float(stats.spearmanr(ok[c].values, ok.composite.values)[0])
            adj = partial_spearman(ok[c].values, ok.composite.values, ok.summary_words.values) if c != "summary_words" else float("nan")
            order = means.loc[RATED + [new], c].rank(ascending=(better[c] is False), method="min")
            rank = f"{int(order[new])}" if better[c] is not None else "-"
            lo, hi = means.loc[RATED, c].min(), means.loc[RATED, c].max()
            outside = " (outside)" if not (lo <= means.loc[new, c] <= hi) else ""
            print(f"{label[c]:46s} {means.loc[new, c]:18.3f} {rank:>5s} {lo:10.3f} to {hi:<10.3f} {rho:+6.2f} "
                  f"{'' if np.isnan(adj) else f'{adj:+6.2f}'}{outside}")

        print(f"\n== {new} minus each other model, paired over conversations (95% bootstrap interval; * excludes zero)")
        before = len(rows)
        for c in cols:
            for m in RATED + a.models[:k]:
                d = (wide[c][new] - wide[c][m]).dropna().values
                if len(d) < 10:
                    continue
                boot = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                rows.append(dict(model=new, metric=c, label=label[c], other_model=m, conversations=len(d), difference=d.mean(), ci_lo=lo,
                                 ci_hi=hi, excludes_zero=bool(lo > 0 or hi < 0), model_higher=int((d > 0).sum())))
        out = pd.DataFrame(rows[before:])
        for c in cols:
            print(f"\n{label[c]}")
            for _, x in out[out.metric == c].iterrows():
                print(f"   minus {x.other_model:18s} {x.difference:+9.3f} ({x.ci_lo:+.3f} to {x.ci_hi:+.3f}){'*' if x.excludes_zero else ' '} "
                      f"higher in {x.model_higher} of {x.conversations}")
        vs_rated = out[out.other_model.isin(RATED)]
        print(f"\nOf {len(vs_rated)} comparisons of {new} with a rated model, {int(vs_rated.excludes_zero.sum())} exclude zero.")
    pd.DataFrame(rows).to_csv(f"{D}/ergo_metric_paired_differences.csv", index=False)


if __name__ == "__main__":
    main()
