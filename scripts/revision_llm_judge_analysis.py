"""
How close each LLM judge is to the clinician raters, which judge is closest, and what that judge
says about notes that the clinicians did not rate.

Reads the clinician ratings (rag_models/results/revision/round2_ratings_long.csv: 717 ratings of 239
notes by three raters) and the judge scores written by revision_llm_judge.py (llm_judge_scores.csv).
The composite of a rater or judge for a note is the mean of its six scores.

The judges are compared on the screening conversations (llm_judge_screening_set.csv: 16 of the 40, a
random sample stratified by specialty, drawn before any judge was compared with the clinicians). Only
the judge chosen there rates the other 24 conversations, so those held-out notes show how the chosen
judge agrees with the clinicians on notes that had no part in the choice. Without the screening file
the choice is made on the round-one notes and checked on the round-two notes. A table for a set of
notes is given for a judge only if the judge scored at least 95% of the rated notes of that set. If
the judges did not all score the same notes, the notes that every judge scored are one more set
("scored by every judge"), so that a judge with an unfinished run is still compared like for like.

1. Alternative annotator test (Calderon, Reichart and Dror, ACL 2025, doi:10.18653/v1/2025.acl-long.782).
   For each rater in turn, the judge and that rater are each compared with the other two raters on
   every note, by the root mean squared difference of their scores. The advantage probability of the
   judge is the share of notes on which it is at least as close to the other two raters as the
   left-out rater is. The judge passes for a rater if a one-sided paired t-test rejects "the rater's
   advantage probability exceeds the judge's by epsilon or more" after the Benjamini-Yekutieli
   correction over raters (q = 0.05), and it passes the test if it passes for at least half of the
   raters. Epsilon is 0.2, the value the authors give for expert annotators; 0.15 and 0.1 are shown.
2. Agreement with the mean clinician rating of a note: Spearman correlation (all notes of the set,
   within the notes of each model, within conversation, and adjusted for note length), mean difference
   and mean absolute difference; and the judge against two raters beside the third rater against them.
3. The judge as a fourth rater: quadratic-weighted kappa and Krippendorff's alpha (ordinal) of the
   judge with each rater, beside the same values between raters.
4. Paired selection: for two notes of one conversation from models rated in the same round, whether
   the judge prefers the note the clinicians preferred, beside the rule "the longer note is better".
5. Model means under the clinicians and under each judge, and each judge's difference from the
   clinicians by the model that wrote the note.
6. Selection: the judge with the highest advantage probability, averaged over the six dimensions,
   on the screening notes, and that judge on the held-out notes.
7. Test-retest agreement of a judge that has a second pass.
8. Models that the clinicians did not rate: scores under each judge that rated them, and paired
   differences from each rated model over conversations.

Intervals are 95% percentile intervals from a bootstrap that resamples conversations (2,000 resamples).

Run from the repo root:
    python scripts/revision_llm_judge_analysis.py --repo . > rag_models/results/revision/llm_judge_analysis_output.txt
Writes llm_judge_alt_test.csv, llm_judge_agreement.csv, llm_judge_paired_selection.csv,
llm_judge_model_means.csv and llm_judge_unrated_model_differences.csv in rag_models/results/revision/.
"""
import argparse, os, sys, warnings
from itertools import combinations
import numpy as np, pandas as pd
from scipy import stats

DIMS = ["accuracy", "completeness", "organization", "conciseness", "clinical_utility", "overall_quality"]
MEASURES = DIMS + ["composite"]
ROUND_MODELS = {1: ["gpt-oss-120b", "gpt-oss-20b", "qwen3-32b", "medgemma-4b"], 2: ["qwen3.8-27b", "llama-4-scout"]}
RATED = ROUND_MODELS[1] + ROUND_MODELS[2]
EPSILONS = [0.2, 0.15, 0.1]
B, SEED, TOL = 2000, 2026, 1e-9
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
warnings.filterwarnings("ignore", message="Exact p-value calculation does not work")


def by_reject(p, q=0.05):
    """Benjamini-Yekutieli: which hypotheses are rejected at false discovery rate q."""
    p = np.asarray(p, float); m = len(p); order = np.argsort(p)
    limits = np.arange(1, m + 1) / (m * np.sum(1.0 / np.arange(1, m + 1))) * q
    passed = np.where(p[order] <= limits)[0]
    reject = np.zeros(m, bool)
    if len(passed):
        reject[order[:passed.max() + 1]] = True
    return reject


def advantage(H, f):
    """H: notes x raters, f: notes. For each left-out rater, whether the judge (wf) and the rater (wh)
    is at least as close to the other raters as the other one is."""
    wf, wh = np.zeros(H.shape), np.zeros(H.shape)
    for j in range(H.shape[1]):
        others = np.delete(H, j, axis=1)
        s_f = -np.sqrt(((f[:, None] - others) ** 2).mean(1))
        s_h = -np.sqrt(((H[:, [j]] - others) ** 2).mean(1))
        wf[:, j], wh[:, j] = s_f >= s_h - TOL, s_h >= s_f - TOL
    return wf, wh


def alt_test(H, f, eps, groups=None):
    """The alternative annotator test. The t test treats each note as an independent instance, as
    in the published test. The notes here are nested in conversations (several models' notes of
    one conversation), so with `groups` the same test is also made with a standard error that is
    robust to that clustering (CR1) and with one fewer degrees of freedom than conversations."""
    wf, wh = advantage(H, f)
    d = wh - wf; n = len(d); ps = []
    for j in range(d.shape[1]):
        sd = d[:, j].std(ddof=1)
        ps.append(float(stats.t.cdf((d[:, j].mean() - eps) / (sd / np.sqrt(n)), n - 1)) if sd > 0
                  else float(d[:, j].mean() >= eps))
    reject = by_reject(ps)
    out = dict(rho_f=wf.mean(0), rho_h=wh.mean(0), p=np.array(ps), reject=reject, omega=reject.mean(), rho=wf.mean())
    if groups is not None:
        codes = pd.factorize(groups)[0]; G = codes.max() + 1; pc = []
        for j in range(d.shape[1]):
            resid = d[:, j] - d[:, j].mean()
            sums = np.bincount(codes, weights=resid, minlength=G)
            se = np.sqrt(G / (G - 1) * np.sum(sums ** 2)) / n
            pc.append(float(stats.t.cdf((d[:, j].mean() - eps) / se, G - 1)) if se > 0
                      else float(d[:, j].mean() >= eps))
        rc = by_reject(pc)
        out.update(p_clustered=np.array(pc), reject_clustered=rc, omega_clustered=rc.mean())
    return out


def boot_groups(groups, rng):
    """Row positions of B resamples of the groups (conversations), drawn with replacement."""
    codes = pd.factorize(groups)[0]; members = [np.where(codes == g)[0] for g in range(codes.max() + 1)]
    return [np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))]) for _ in range(B)]


def ci(values):
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def spearman(x, y):
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(stats.spearmanr(x, y)[0])


def partial_spearman(x, y, z):
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    res = lambda r: r - np.polyval(np.polyfit(rz, r, 1), rz)
    ex, ey = res(rx), res(ry)
    return float(np.corrcoef(ex, ey)[0, 1]) if ex.std() > 0 and ey.std() > 0 else np.nan


def demean(v, groups):
    return v - pd.Series(v).groupby(np.asarray(groups)).transform("mean").values


def wkappa(a, b, k=5):
    """Quadratic-weighted kappa for two sets of 1-to-k scores."""
    O = np.zeros((k, k))
    for x, y in zip(np.asarray(a, int) - 1, np.asarray(b, int) - 1):
        O[x, y] += 1
    O /= O.sum()
    W = (np.arange(k)[:, None] - np.arange(k)[None, :]) ** 2 / (k - 1) ** 2
    expected = (W * np.outer(O.sum(1), O.sum(0))).sum()
    return float(1 - (W * O).sum() / expected) if expected > 0 else np.nan


def kalpha(a, b):
    import krippendorff
    try:
        return float(krippendorff.alpha(reliability_data=[list(a), list(b)], level_of_measurement="ordinal"))
    except Exception:
        return np.nan  # one value only, as for a dimension every note scored 5 on


def fmt(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--scores", default="", help="judge score file; default rag_models/results/revision/llm_judge_scores.csv")
    ap.add_argument("--screening", default="", help="screening set file; default rag_models/results/revision/llm_judge_screening_set.csv")
    ap.add_argument("--out-dir", default="", help="default rag_models/results/revision")
    a = ap.parse_args()
    repo = os.path.abspath(a.repo); R = f"{repo}/rag_models"
    out_dir = a.out_dir or f"{R}/results/revision"
    rng = np.random.default_rng(SEED)

    # ---- clinician ratings ----
    r = pd.read_csv(f"{R}/results/revision/round2_ratings_long.csv")
    r["composite"] = r[DIMS].mean(axis=1)
    raters = sorted(r.rater.unique())
    notes = r.groupby(["conversation", "model"]).agg(round=("round", "first")).reset_index()
    notes = notes.sort_values(["conversation", "model"]).reset_index(drop=True)
    key = pd.MultiIndex.from_frame(notes[["conversation", "model"]])
    H = {m: r.pivot_table(index=["conversation", "model"], columns="rater", values=m).reindex(key)[raters].values
         for m in MEASURES}
    Hmean = pd.DataFrame({m: np.round(H[m].mean(1), 12) for m in MEASURES}, index=key)
    sys.path.insert(0, f"{R}/clinician_validation")
    from generate_rating_packets import load_summary
    print(f"Clinician ratings: {len(r)} of {len(notes)} notes by {len(raters)} raters; "
          f"round one {int((notes['round'] == 1).sum())} notes, round two {int((notes['round'] == 2).sum())} notes")

    # ---- sets of notes ----
    scr_path = a.screening or f"{R}/results/revision/llm_judge_screening_set.csv"
    screen = set()
    if os.path.exists(scr_path):
        t = pd.read_csv(scr_path); screen = set(t.loc[t["set"] == "screening", "conversation"])
    subsets = {"all rated notes": np.ones(len(notes), bool), "round one": (notes["round"] == 1).values,
               "round two": (notes["round"] == 2).values}
    if screen:
        in_screen = notes.conversation.isin(screen).values
        subsets = {"screening": in_screen, "held out": ~in_screen, **subsets}
        print(f"Screening set: {len(screen)} conversations, {int(in_screen.sum())} rated notes; "
              f"held out: {notes.conversation[~in_screen].nunique()} conversations, {int((~in_screen).sum())} rated notes")
    select_on, check_on = ("screening", "held out") if screen else ("round one", "round two")
    shown = [select_on, check_on, "all rated notes"]

    # ---- judge scores ----
    s = pd.read_csv(a.scores or f"{R}/results/revision/llm_judge_scores.csv")
    s["composite"] = s[DIMS].mean(axis=1)
    first = s[s.pass_id == 1]
    judges = sorted(first.judge.unique())
    J = {j: first[first.judge == j].set_index(["conversation", "model"])[MEASURES] for j in judges}
    extra = [m for m in sorted(first.model.unique()) if m not in RATED]
    words = {k: len((load_summary(k[1], k[0]) or "").split()) for k in set(key) | {i for j in judges for i in J[j].index}}
    common = key
    # Average one primary entry per judge family (exclude "-low" sensitivity duplicates so
    # Claude and GPT are not double-weighted relative to Gemini).
    primary_judges = [j for j in judges if not j.endswith("-low")]
    for j in primary_judges:
        common = common.intersection(J[j].index)
    if len(primary_judges) >= 2 and len(common) >= 30:  # equal-weight mean of the distinct primary judges
        J["mean of judges"] = sum(J[j].loc[common] for j in primary_judges) / len(primary_judges)
    names = list(J)
    have = {j: np.array([k in J[j].index for k in key]) for j in names}
    every = np.array([k in common for k in key])
    if len(judges) >= 2 and every.sum() >= 30 and not any(np.array_equal(every, m) for m in subsets.values()):
        subsets["scored by every judge"] = every
        shown.append("scored by every judge")

    def members(j, sub):
        """The rated notes of a set that the judge scored, or None if it scored under 95% of them."""
        use = subsets[sub] & have[j]
        return use if use.sum() >= max(30, 0.95 * subsets[sub].sum()) else None

    print("\n== Judges and coverage (first pass)")
    for j in judges:
        print(f"{j:22s} scored {int(have[j].sum())} of {len(key)} rated notes (" +
              ", ".join(f"{sub} {int((subsets[sub] & have[j]).sum())} of {int(subsets[sub].sum())}" for sub in shown[:2]) + ")" +
              "".join(f", {int((J[j].index.get_level_values('model') == m).sum())} of {m}" for m in extra))

    # ---- 1. alternative annotator test ----
    print("\n== 1. Alternative annotator test (advantage probability: share of notes on which the judge is at least")
    print("   as close to the other two raters as the left-out rater is; 'rater' is the same share for the rater)")
    alt_rows, rho_notes = [], {}
    for j in names:
        for sub in subsets:
            use = members(j, sub)
            if use is None:
                continue
            idx = key[use]; groups = notes.conversation.values[use]; draws = boot_groups(groups, rng)
            per_dim, per_dim_rater = [], []
            for m in MEASURES:
                f = J[j].loc[idx, m].values.astype(float)
                wf, wh = advantage(H[m][use], f)
                if m in DIMS:
                    per_dim.append(wf.mean(1)); per_dim_rater.append(wh.mean(1))
                row = dict(judge=j, notes_set=sub, measure=m, n_notes=int(use.sum()),
                           advantage_probability=wf.mean(), rater_advantage_probability=wh.mean())
                row["ci_lo"], row["ci_hi"] = ci([wf[d].mean() for d in draws])
                for e in EPSILONS:
                    t = alt_test(H[m][use], f, e, groups)
                    row[f"winning_rate_eps{e}"] = t["omega"]; row[f"passes_eps{e}"] = bool(t["omega"] >= 0.5)
                    if e == EPSILONS[0]:
                        for k, rt in enumerate(raters):
                            row[f"judge_vs_{rt}"] = t["rho_f"][k]; row[f"{rt}_vs_judge"] = t["rho_h"][k]; row[f"p_{rt}"] = t["p"][k]
                        row["winning_rate_clustered_eps0.2"] = t["omega_clustered"]
                        row["passes_clustered_eps0.2"] = bool(t["omega_clustered"] >= 0.5)
                        row["n_conversations"] = int(len(set(groups)))
                        for k, rt in enumerate(raters):
                            row[f"p_clustered_{rt}"] = t["p_clustered"][k]
                alt_rows.append(row)
            pooled = np.mean(per_dim, axis=0)  # per note, over the six dimensions and the three raters
            rho_notes[(j, sub)] = pd.Series(pooled, index=idx)
            lo, hi = ci([pooled[d].mean() for d in draws])
            alt_rows.append(dict(judge=j, notes_set=sub, measure="six dimensions", n_notes=int(use.sum()),
                                 advantage_probability=pooled.mean(), rater_advantage_probability=np.mean(per_dim_rater),
                                 ci_lo=lo, ci_hi=hi))
    alt = pd.DataFrame(alt_rows)
    alt.to_csv(f"{out_dir}/llm_judge_alt_test.csv", index=False)
    for j in names:
        for sub in shown:
            g = alt[(alt.judge == j) & (alt.notes_set == sub)]
            if g.empty:
                continue
            print(f"\n{j}, {sub}  ({int(g.n_notes.iloc[0])} notes)")
            print(f"{'measure':18s} {'judge':>6s} {'95% CI':>14s} {'rater':>6s}   passes at epsilon 0.2 / 0.15 / 0.1 (raters won)")
            for _, x in g.iterrows():
                line = (f"{x.measure:18s} {x.advantage_probability:6.2f} {fmt(x.ci_lo):>6s} to {fmt(x.ci_hi):<5s} "
                        f"{x.rater_advantage_probability:6.2f}")
                if x.measure != "six dimensions":
                    line += "   " + " / ".join(
                        f"{'yes' if x[f'passes_eps{e}'] else 'no '} ({int(round(x[f'winning_rate_eps{e}'] * len(raters)))} of {len(raters)})"
                        for e in EPSILONS)
                print(line)

    # ---- 2 and 3. agreement with the clinicians ----
    print("\n== 2. Agreement with the mean clinician rating of a note (Spearman rho unless stated)")
    agr_rows = []
    rater_pairs = list(combinations(range(len(raters)), 2))
    for j in names:
        for sub in shown:
            use = members(j, sub)
            if use is None:
                continue
            idx = key[use]; groups = notes.conversation.values[use]; models = notes.model.values[use]
            draws = boot_groups(groups, rng); w = np.array([words[k] for k in idx], float)
            integer = j != "mean of judges"
            for m in MEASURES:
                f = J[j].loc[idx, m].values.astype(float); h = Hmean.loc[idx, m].values; Hm = H[m][use]
                row = dict(judge=j, notes_set=sub, measure=m, n_notes=int(use.sum()), rho=spearman(f, h))
                row["rho_ci_lo"], row["rho_ci_hi"] = ci([spearman(f[d], h[d]) for d in draws])
                within = [spearman(f[models == mm], h[models == mm]) for mm in RATED if (models == mm).sum() > 5]
                row["rho_within_model_min"], row["rho_within_model_max"] = np.nanmin(within), np.nanmax(within)
                row["rho_within_conversation"] = spearman(demean(f, groups), demean(h, groups))
                row["rho_adjusted_for_length"] = partial_spearman(f, h, w)
                row["rho_with_length"] = spearman(f, w)
                row["mean_difference"] = float((f - h).mean()); row["mean_absolute_difference"] = float(np.abs(f - h).mean())
                loo = lambda v, k: spearman(v, np.delete(Hm, k, axis=1).mean(1))
                row["rho_judge_vs_two_raters"] = float(np.nanmean([loo(f, k) for k in range(len(raters))]))
                row["rho_rater_vs_two_raters"] = float(np.nanmean([loo(Hm[:, k], k) for k in range(len(raters))]))
                if m in DIMS:
                    row["kappa_between_raters"] = float(np.nanmean([wkappa(Hm[:, p], Hm[:, q]) for p, q in rater_pairs]))
                    row["alpha_between_raters"] = float(np.nanmean([kalpha(Hm[:, p], Hm[:, q]) for p, q in rater_pairs]))
                    if integer:
                        row["kappa_judge_with_raters"] = float(np.nanmean([wkappa(f, Hm[:, k]) for k in range(len(raters))]))
                        row["alpha_judge_with_raters"] = float(np.nanmean([kalpha(f, Hm[:, k]) for k in range(len(raters))]))
                        row["exact_agreement_with_raters"] = float(np.mean([(f == Hm[:, k]).mean() for k in range(len(raters))]))
                    row["exact_agreement_between_raters"] = float(np.mean([(Hm[:, p] == Hm[:, q]).mean() for p, q in rater_pairs]))
                agr_rows.append(row)
    agr = pd.DataFrame(agr_rows)
    agr.to_csv(f"{out_dir}/llm_judge_agreement.csv", index=False)
    for (j, sub), g in agr.groupby(["judge", "notes_set"], sort=False):
        print(f"\n{j}, {sub}  ({int(g.n_notes.iloc[0])} notes)")
        print(f"{'measure':18s} {'rho':>5s} {'95% CI':>14s} {'in model':>14s} {'in conv.':>8s} {'adj. len':>8s} {'with len':>8s} "
              f"{'judge-clin.':>11s} {'abs. diff':>9s} {'judge:2 raters':>14s} {'rater:2 raters':>14s}")
        for _, x in g.iterrows():
            print(f"{x.measure:18s} {fmt(x.rho):>5s} {fmt(x.rho_ci_lo):>6s} to {fmt(x.rho_ci_hi):<5s} "
                  f"{fmt(x.rho_within_model_min):>6s} to {fmt(x.rho_within_model_max):<5s} {fmt(x.rho_within_conversation):>8s} "
                  f"{fmt(x.rho_adjusted_for_length):>8s} {fmt(x.rho_with_length):>8s} {x.mean_difference:+11.2f} "
                  f"{x.mean_absolute_difference:9.2f} {fmt(x.rho_judge_vs_two_raters):>14s} {fmt(x.rho_rater_vs_two_raters):>14s}")
    print("\n== 3. The judge as a fourth rater: mean over the three raters, beside the mean over the three rater pairs")
    print(f"{'judge':22s} {'notes':16s} {'dimension':18s} {'kappa judge':>11s} {'kappa raters':>12s} {'alpha judge':>11s} {'alpha raters':>12s} "
          f"{'exact judge':>11s} {'exact raters':>12s}")
    for _, x in agr[agr.measure.isin(DIMS) & (agr.judge != "mean of judges")].iterrows():
        print(f"{x.judge:22s} {x.notes_set:16s} {x.measure:18s} {fmt(x.kappa_judge_with_raters):>11s} {fmt(x.kappa_between_raters):>12s} "
              f"{fmt(x.alpha_judge_with_raters):>11s} {fmt(x.alpha_between_raters):>12s} "
              f"{fmt(x.exact_agreement_with_raters):>11s} {fmt(x.exact_agreement_between_raters):>12s}")

    # ---- 4. paired selection ----
    print("\n== 4. Paired selection: of two notes of one conversation from models rated in the same round, the share of")
    print("   pairs in which the judge prefers the note the clinicians preferred (a judge tie counts as half)")
    length = pd.DataFrame({m: [float(words[k]) for k in key] for m in MEASURES}, index=key)
    sel_rows = []
    for j, table in list(J.items()) + [("longer note", length)]:
        for rnd, models in ROUND_MODELS.items():
            for m1, m2 in combinations(models, 2):
                for conv in notes.conversation.unique():
                    k1, k2 = (conv, m1), (conv, m2)
                    if k1 not in Hmean.index or k2 not in Hmean.index or k1 not in table.index or k2 not in table.index:
                        continue
                    for m in ("composite", "accuracy", "completeness"):
                        dh = Hmean.loc[k1, m] - Hmean.loc[k2, m]
                        if abs(dh) < TOL:
                            continue  # the clinicians did not prefer either note
                        dj = table.loc[k1, m] - table.loc[k2, m]
                        sel_rows.append(dict(judge=j, round=rnd, conversation=conv, pair=f"{m1} vs {m2}", measure=m,
                                             every=bool(k1 in common and k2 in common),
                                             agree=0.5 if abs(dj) < TOL else float(dh * dj > 0), tie=abs(dj) < TOL))
    sel = pd.DataFrame(sel_rows)

    def in_set(sub, g):
        if sub == "all rated notes":
            return np.ones(len(g), bool)
        if sub == "scored by every judge":
            return g.every.values
        if sub in ("screening", "held out"):
            return g.conversation.isin(screen).values == (sub == "screening")
        return (g["round"] == (1 if sub == "round one" else 2)).values

    summary = []
    for (j, m), g in sel.groupby(["judge", "measure"], sort=False):
        row = dict(judge=j, measure=m)
        for sub in shown:
            gg = g[in_set(sub, g)] if (j == "longer note" or members(j, sub) is not None) else g.iloc[:0]
            label = sub.replace(" ", "_")
            row[f"{label}_pairs"] = len(gg); row[f"{label}_agreement"] = gg.agree.mean() if len(gg) else np.nan
            row[f"{label}_judge_ties"] = int(gg.tie.sum())
        summary.append(row)
    summary = pd.DataFrame(summary)
    sel["notes_set"] = np.where(sel.conversation.isin(screen), "screening", "held out") if screen else "all rated notes"
    by_pair = sel.groupby(["judge", "measure", "notes_set", "round", "pair"], sort=False).agg(
        pairs=("agree", "size"), agreement=("agree", "mean"), judge_ties=("tie", "sum")).reset_index()
    by_pair.to_csv(f"{out_dir}/llm_judge_paired_selection.csv", index=False)
    print(summary.round(3).to_string(index=False))

    # ---- 5. model means and difference from the clinicians by model ----
    print("\n== 5. Mean scores by model: the clinicians, then each judge")
    mm_rows = []
    for sub in dict.fromkeys([select_on, "all rated notes"] + shown[3:]):
        mask = subsets[sub]
        clin = Hmean[mask].reset_index().groupby("model")[MEASURES].mean().reindex(RATED)
        for model, x in clin.iterrows():
            mm_rows.append(dict(notes_set=sub, source="clinicians", model=model, n_notes=int((notes.model[mask] == model).sum()),
                                **x.round(3).to_dict()))
        print(f"\n--- {sub}: clinicians"); print(clin.round(2).to_string())
        bias = {}
        for j in names:
            use = members(j, sub)
            if use is None:
                continue
            other = J[j][J[j].index.get_level_values("model").isin(extra)]
            if sub != "all rated notes":  # unrated models are shown with every conversation, in the last table and in section 8
                other = other.iloc[:0]
            t = pd.concat([J[j].loc[key[use]], other]).reset_index()
            means = t.groupby("model")[MEASURES].mean().reindex(RATED + extra).dropna(how="all")
            for model, x in means.iterrows():
                mm_rows.append(dict(notes_set=sub, source=j, model=model, n_notes=int((t.model == model).sum()), **x.round(3).to_dict()))
            print(f"\n--- {sub}: {j}   (Spearman rho with the clinician composite over the six rated models: "
                  f"{fmt(spearman(means.loc[RATED, 'composite'].values, clin['composite'].values))})")
            print(means.round(2).to_string())
            diff = J[j].loc[key[use], "composite"] - Hmean.loc[key[use], "composite"]
            bias[j] = diff.groupby(level="model").mean().reindex(RATED) - diff.mean()
        print(f"\n--- {sub}: judge composite minus clinician composite, by the model that wrote the note, less the judge's mean difference")
        print("(a positive value: the judge is more favourable to that model's notes than to the others, relative to the clinicians)")
        print(pd.DataFrame(bias).T.round(2).to_string())
    pd.DataFrame(mm_rows).to_csv(f"{out_dir}/llm_judge_model_means.csv", index=False)

    # ---- 6. selection ----
    print(f"\n== 6. Selection on the {select_on} notes")
    print("   (advantage probability over the six dimensions; rater: the same share for a clinician left out in turn;")
    print("    dims passed: dimensions on which the judge passes the alternative annotator test at epsilon 0.2,")
    print("    first with each note as an independent instance, then with a standard error clustered on the conversation)")
    pool = alt[alt.measure == "six dimensions"]
    single = [j for j in names if j != "mean of judges"]
    print(f"{'judge':22s} {'notes':16s} {'n':>4s} {'adv. prob.':>10s} {'95% CI':>16s} {'rater':>6s} {'dims passed':>11s} {'clustered':>9s} "
          f"{'rho comp.':>9s} {'abs. diff':>9s} {'judge-clin.':>11s} {'pairs agree':>11s}")
    for j in names:
        for sub in shown:
            x = pool[(pool.judge == j) & (pool.notes_set == sub)]
            if x.empty:
                continue
            x = x.iloc[0]
            dims = alt[(alt.judge == j) & (alt.notes_set == sub) & alt.measure.isin(DIMS)]
            c = agr[(agr.judge == j) & (agr.notes_set == sub) & (agr.measure == "composite")].iloc[0]
            pa = summary[(summary.judge == j) & (summary.measure == "composite")][f"{sub.replace(' ', '_')}_agreement"]
            print(f"{j:22s} {sub:16s} {int(x.n_notes):4d} {x.advantage_probability:10.3f} {x.ci_lo:7.3f} to {x.ci_hi:<6.3f} "
                  f"{x.rater_advantage_probability:6.3f} {int(dims['passes_eps0.2'].sum()):>7d} of 6 {int(dims['passes_clustered_eps0.2'].sum()):>4d} of 6 {fmt(c.rho):>9s} "
                  f"{c.mean_absolute_difference:9.2f} {c.mean_difference:+11.2f} {fmt(float(pa.iloc[0]) if len(pa) else np.nan):>11s}")
    if "mean of judges" in names:
        print("mean of judges has fractional scores and so cannot tie with a rater, which lowers its advantage probability;")
        print("compare it with a single judge on rho and on the absolute difference only")
    lb = summary[(summary.judge == "longer note") & (summary.measure == "composite")]
    if len(lb):
        print("the longer note is better: pairs agree " +
              ", ".join(f"{sub} {fmt(float(lb[sub.replace(' ', '_') + '_agreement'].iloc[0]))}" for sub in shown))
    table = pool.pivot_table(index="judge", columns="notes_set", values="advantage_probability").reindex(names)
    chosen = None
    if select_on in table and table.loc[single, select_on].notna().any():
        chosen = table.loc[single, select_on].idxmax()
        print(f"\nClosest to the clinicians on the {select_on} notes: {chosen}")
        for j in single:
            if pd.isna(table.loc[j, select_on]):
                print(f"   not in this comparison: {j}, which scored {int((subsets[select_on] & have[j]).sum())} of "
                      f"{int(subsets[select_on].sum())} {select_on} notes; see the notes scored by every judge")
        for other in [j for j in names if j != chosen]:
            for sub in shown:
                if (chosen, sub) not in rho_notes or (other, sub) not in rho_notes:
                    continue
                both = rho_notes[(chosen, sub)].index.intersection(rho_notes[(other, sub)].index)
                d = (rho_notes[(chosen, sub)].loc[both] - rho_notes[(other, sub)].loc[both]).values
                draws = boot_groups(both.get_level_values("conversation").values, rng)
                lo, hi = ci([d[x].mean() for x in draws])
                print(f"   {chosen} minus {other}, {sub}: {d.mean():+.3f} ({lo:+.3f} to {hi:+.3f}), {len(both)} notes")
        x = pool[(pool.judge == chosen) & (pool.notes_set == check_on)]
        if len(x):
            x = x.iloc[0]
            print(f"On the {check_on} notes, which had no part in the choice: {x.advantage_probability:.3f} "
                  f"({x.ci_lo:.3f} to {x.ci_hi:.3f}) for {chosen}, {x.rater_advantage_probability:.3f} for a clinician, {int(x.n_notes)} notes")
        else:
            print(f"{chosen} has not rated the {check_on} notes.")
    elif single:
        chosen = single[0]

    # ---- 7. test-retest ----
    second = s[s.pass_id == 2]
    if len(second):
        print("\n== 7. Test-retest: the same judge scoring the same note twice")
        for j in sorted(second.judge.unique()):
            p2 = second[second.judge == j].set_index(["conversation", "model"])[MEASURES]
            if j not in J:
                continue
            idx = J[j].index.intersection(p2.index)
            print(f"{j}: {len(idx)} notes")
            for m in MEASURES:
                x, y = J[j].loc[idx, m].values, p2.loc[idx, m].values
                if m in DIMS:
                    print(f"   {m:18s} exact {100 * (x == y).mean():.0f}%, within 1 point {100 * (np.abs(x - y) <= 1).mean():.0f}%, "
                          f"weighted kappa {fmt(wkappa(x, y))}, shift {np.mean(y - x):+.2f}")
                else:
                    print(f"   {m:18s} Spearman {fmt(spearman(x, y))}, mean absolute difference {np.abs(x - y).mean():.2f}, shift {np.mean(y - x):+.2f}")

    # ---- 8. models the clinicians did not rate ----
    if extra:
        print("\n== 8. Models the clinicians did not rate: paired difference from each rated model over conversations")
        print("   (under the judge; positive: the unrated model is scored higher)")
        diff_rows = []
        for j in names:
            t = J[j]; has = set(t.index.get_level_values("model"))
            for new in extra:
                for other in RATED + extra[:extra.index(new)]:
                    convs = sorted(set(t.xs(new, level="model").index) & set(t.xs(other, level="model").index)) \
                        if new in has and other in has else []
                    if len(convs) < 10:
                        continue
                    for m in MEASURES:
                        d = np.array([t.loc[(c, new), m] - t.loc[(c, other), m] for c in convs], float)
                        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
                        lo, hi = ci(boot)
                        p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
                        diff_rows.append(dict(judge=j, unrated_model=new, rated_model=other, measure=m, conversations=len(convs),
                                              difference=d.mean(), ci_lo=lo, ci_hi=hi, wilcoxon_p=p,
                                              unrated_higher=int((d > 0).sum()), rated_higher=int((d < 0).sum())))
        diffs = pd.DataFrame(diff_rows)
        diffs.to_csv(f"{out_dir}/llm_judge_unrated_model_differences.csv", index=False)
        for j in names:
            if diffs.empty or not (diffs.judge == j).any():
                continue
            print(f"\n{j}" + ("   <- the chosen judge" if j == chosen else ""))
            for m in MEASURES:
                g = diffs[(diffs.judge == j) & (diffs.measure == m)]
                print(f"   {m}")
                for _, x in g.iterrows():
                    print(f"      {x.unrated_model} minus {x.rated_model:18s} {x.difference:+.2f} ({x.ci_lo:+.2f} to {x.ci_hi:+.2f}), "
                          f"higher in {x.unrated_higher} and lower in {x.rated_higher} of {x.conversations} conversations, "
                          f"Wilcoxon P={x.wilcoxon_p:.3g}")
        print("\nNote length in words, mean by model: " +
              ", ".join(f"{m} {np.mean([w for k, w in words.items() if k[1] == m]):.0f}" for m in RATED + extra))


if __name__ == "__main__":
    main()
