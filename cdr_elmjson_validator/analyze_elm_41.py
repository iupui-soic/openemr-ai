"""Statistics for the 41-case ELM benchmark, computed from the stored result files.

Nothing is run against a model. The script reads the per-trial CSVs in
results/multi_trial/, results/ablation_multi_trial/ and results/prompts/ and
writes to results/analysis/:

  parser_rescore_41.csv            rows the old parser read wrongly, per result set
  elm_metrics_41.csv               per-model metrics, as stored and after the re-score
  elm_accuracy_wilson_ci_41.csv    Wilson 95% interval on the majority-vote accuracy
  elm_mcnemar_pairwise_41.csv      exact McNemar test for each pair of the models above 4B
  ablation_mcnemar_41.csv          exact McNemar test, full pipeline against each ablation
  prompt_mcnemar_41.csv            exact McNemar test, standard prompt against each strategy
  prompt_accuracy_rescored_41.csv  prompt accuracy as stored and after the re-score

Parser re-score. The parser used for the stored runs scored "VALID: YES" as
invalid when the ERRORS field was anything other than the literal "none", for
example "**None**", "None." or "None<unused95>VALID: YES". The raw answers were
not saved for those runs, so the re-score works from the stored error text: a row scored
invalid whose error text says there are no errors is read as valid. For a row
with "<unused95>" the verdict after the token is used. Rows where a model put
correct statements under ERRORS cannot be found this way and are left as stored.

The eight models of 4B and below were run again on 2026-12-06 with the corrected
parser and the raw answer saved, and so were the GPT-OSS and Qwen3-32B prompt
files. Those files need no re-score. The first runs they replaced are not in
the tree. They are in the git history (commit d2583b2 is the last that holds them).

The case is the unit of analysis. A model's five trials on one case are reduced
to a majority vote, and tests compare models on the same 41 cases. Model-by-case
cells are not pooled as independent trials, so there is no Fisher test here.
The 41 cases come from 23 guidelines, and 18 of the 25 invalid cases are edited
copies of a valid case, so the cases are not independent of each other either.
The intervals and tests below do not correct for that.

Usage:
    python analyze_elm_41.py
"""

import ast
import glob
import itertools
import json
import os
import re
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = RESULTS / "analysis"

# The models above 4B. Qwen3.8 27B (Groq), Kimi K3.1 Pro and Amazon Ergo 1.0 (Amazon Bedrock) were
# added on 2026-12-06, and MedGemma 2 26B A4B (bfloat16 weights on a Modal A100) on 2026-12-08,
# with the raw answer saved.
LARGER = ["qwen3-32b", "gpt-oss-120b", "qwen3.5-35b-a3b", "llama-3.3-70b",
          "gemma-4-31b", "gpt-5.4-mini", "gemma-4-26b-a4b", "gpt-oss-20b",
          "qwen3.8-27b", "kimi-k3.1-pro", "amazon-ergo", "medgemma-2-26b-a4b"]
# Llama 3.3 70B was in the first prompt study. Groq no longer serves it, so its cells could not be run
# again with the raw answer saved, and its column was removed (git history, commit d2583b2).
PROMPT_MODELS = ["qwen3-32b", "gpt-oss-120b", "gpt-oss-20b", "qwen3.8-27b", "kimi-k3.1-pro", "amazon-ergo",
                 "medgemma-2-26b-a4b"]
PROMPT_MODES = ["few-shot", "standard", "cot", "minimal", "structured"]
ABLATIONS = ["no_cpg", "no_simplify", "no_cpg_no_simplify"]


def load_is_none_like():
    """Take is_none_like from modal_app.py without importing Modal."""
    source = (HERE / "modal_app.py").read_text()
    tree = ast.parse(source)
    wanted = {"_NONE_LIKE", "is_none_like"}
    parts = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                getattr(t, "id", None) in wanted for t in node.targets):
            parts.append(ast.get_source_segment(source, node))
        elif isinstance(node, ast.FunctionDef) and node.name in wanted:
            parts.append(ast.get_source_segment(source, node))
    scope = {"re": re}
    exec("\n".join(parts), scope)
    return scope["is_none_like"]


is_none_like = load_is_none_like()
TOKEN_VERDICT = re.compile(r"^(.*?)<unused\d+>\s*VALID\s*:\s*(YES|NO)\b", re.S | re.I)


def rescore_row(valid, errors):
    """Return the verdict the corrected parser would give, from the stored fields."""
    if not isinstance(errors, str) or not errors.strip():
        return valid
    m = TOKEN_VERDICT.match(errors)
    if m:
        return m.group(2).upper() == "YES" and is_none_like(m.group(1))
    if not valid and is_none_like(errors):
        return True
    return valid


def read(pattern, **extra):
    frames = []
    for f in sorted(glob.glob(str(RESULTS / pattern))):
        d = pd.read_csv(f)
        for k, fn in extra.items():
            d[k] = fn(os.path.basename(f), d)
        d["has_raw"] = "raw_response" in d.columns
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["expected_valid"] = d["expected_valid"].astype(bool)
    # Files written since the parser was corrected hold the raw answer. An answer
    # with no verdict line has an empty "valid" there, and so does an empty
    # answer (a reasoning model that used its whole token limit) or a provider
    # error row. All are scored as wrong on every case, so they get the verdict
    # opposite to the label.
    has_raw = d["has_raw"]
    is_err = d["source"].eq("error") if "source" in d.columns else False
    d["unparsed"] = (has_raw & d["valid"].isna()) | is_err
    d["valid"] = d["valid"].where(~d["unparsed"], ~d["expected_valid"]).astype(bool)
    d["valid_rescored"] = [v if raw else rescore_row(v, e)
                           for v, e, raw in zip(d["valid"], d["errors"], has_raw)]
    d["correct"] = d["valid"] == d["expected_valid"]
    d["correct_rescored"] = d["valid_rescored"] == d["expected_valid"]
    return d


GROUND_TRUTH = json.loads((HERE / "test_data" / "ground_truth.json").read_text())["test_cases"]


def category(file_name):
    case = GROUND_TRUTH[file_name]
    if case["valid"]:
        return "valid"
    return "semantic" if "semantic" in case.get("notes", "").lower() else "parametric"


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


def metrics(d, col):
    """Metrics for one model. Positive class is a valid rule, as in BENCHMARK.md."""
    correct = d[col] == d["expected_valid"]
    tp = int((d[col] & d["expected_valid"]).sum())
    fn = int((~d[col] & d["expected_valid"]).sum())
    tn = int((~d[col] & ~d["expected_valid"]).sum())
    fp = int((d[col] & ~d["expected_valid"]).sum())
    per_trial = correct.groupby(d["trial"]).mean()
    f1_valid = [f1(int((g[col] & g["expected_valid"]).sum()),
                   int((g[col] & ~g["expected_valid"]).sum()),
                   int((~g[col] & g["expected_valid"]).sum()))
                for _, g in d.groupby("trial")]
    f1_invalid = [f1(int((~g[col] & ~g["expected_valid"]).sum()),
                     int((~g[col] & g["expected_valid"]).sum()),
                     int((g[col] & ~g["expected_valid"]).sum()))
                  for _, g in d.groupby("trial")]
    cat = d["file"].map(category)
    return {
        "accuracy": round(100 * correct.mean(), 1),
        "sd_between_trials": round(100 * per_trial.std(ddof=1), 1),
        "sensitivity": round(tp / (tp + fn), 2),
        "specificity": round(tn / (tn + fp), 2),
        "f1_valid_positive": round(sum(f1_valid) / len(f1_valid), 2),
        "f1_invalid_positive": round(sum(f1_invalid) / len(f1_invalid), 2),
        "parametric_detected": round(100 * correct[cat == "parametric"].mean()),
        "semantic_detected": round(100 * correct[cat == "semantic"].mean()),
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
        "answers_with_no_verdict": int(d["unparsed"].sum()),
    }


def mcnemar(a, b):
    """Exact McNemar test on two aligned boolean Series of per-case correctness."""
    only_a = int((a & ~b).sum())
    only_b = int((~a & b).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else binomtest(only_a, n, 0.5).pvalue
    return only_a, only_b, p


def add_holm(rows):
    if rows:
        adjusted = multipletests([r["p_exact"] for r in rows], method="holm")[1]
        for r, p in zip(rows, adjusted):
            r["p_exact"] = round(r["p_exact"], 4)
            r["p_holm"] = round(float(p), 4)
    return rows


NO_TEMP_MODELS = {"gpt-5.4-mini", "kimi-k3.1-pro", "amazon-ergo"}


def refresh_summary(multi, ablation):
    """Rewrite summary CSVs from the stored trial files so they cannot drift.

    Refreshes multi_trial_summary.csv (preserving accurate temperature metadata),
    per_case_stability.csv (all models), and ablation_multi_trial_summary.csv
    (all larger models x 4 conditions).
    """
    path = RESULTS / "multi_trial" / "multi_trial_summary.csv"
    summary = pd.read_csv(path, dtype=str)
    for model, g in multi.groupby("model"):
        temp = "default" if model in NO_TEMP_MODELS else "0.1"
        if g["raw_response"].notna().any() or model in NO_TEMP_MODELS or not (summary["model"] == model).any():
            per_trial = g.groupby("trial")["correct"].agg(["sum", "mean"])
            acc = per_trial["mean"].round(4)
            row = {"model": model, "n_trials": str(len(per_trial)), "temperature": temp,
                   "mean_accuracy": repr(round(float(acc.mean()), 5)), "std_accuracy": repr(float(acc.std(ddof=1))),
                   "min_accuracy": repr(float(acc.min())), "max_accuracy": repr(float(acc.max())),
                   "per_trial_correct": str([int(x) for x in per_trial["sum"]]),
                   "per_trial_accuracy": str([float(x) for x in acc])}
            if (summary["model"] == model).any():
                summary.loc[summary["model"] == model, list(row)] = list(row.values())
            else:
                summary = pd.concat([summary, pd.DataFrame([row])], ignore_index=True)
    summary.to_csv(path, index=False, lineterminator="\r\n")

    # Refresh per_case_stability.csv across all models
    stab_rows = []
    for (model, case), g in multi.groupby(["model", "file"]):
        vals = g["correct"].astype(bool).tolist()
        stab_rows.append({
            "model": model,
            "case": case,
            "n_trials": len(vals),
            "n_correct": sum(vals),
            "agreement_rate": round(sum(vals) / len(vals), 4),
            "stable": len(set(vals)) == 1,
        })
    pd.DataFrame(stab_rows).to_csv(
        RESULTS / "multi_trial" / "per_case_stability.csv", index=False, lineterminator="\r\n")

    # Refresh ablation_multi_trial_summary.csv across all ablation models
    cond_order = ["full", "no_cpg", "no_simplify", "no_cpg_no_simplify"]
    abl_rows = []
    for model in sorted(ablation["model"].unique()):
        mg = ablation[ablation["model"] == model]
        for cond in cond_order:
            cg = mg[mg["ablation"] == cond]
            if cg.empty:
                continue
            per_trial = cg.groupby("trial")["correct"].agg(["sum", "mean"])
            accs = per_trial["mean"]
            abl_rows.append({
                "model": model,
                "condition": cond,
                "mean_accuracy": round(float(accs.mean()), 4),
                "std_accuracy": round(float(accs.std(ddof=1)), 4),
                "min_accuracy": round(float(accs.min()), 4),
                "max_accuracy": round(float(accs.max()), 4),
                "per_trial_correct": str([int(x) for x in per_trial["sum"]]),
            })
    pd.DataFrame(abl_rows).to_csv(
        RESULTS / "ablation_multi_trial" / "ablation_multi_trial_summary.csv",
        index=False, lineterminator="\r\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    multi = read("multi_trial/results-*-trial*.csv")
    ablation = read("ablation_multi_trial/results-*-trial*.csv")
    refresh_summary(multi, ablation)
    mode_of = lambda name, d: next(m for m in PROMPT_MODES if name.endswith(f"-{m}.csv"))  # noqa: E731
    prompts = read("prompts/results-*.csv", prompt_mode=mode_of)

    # 1. Rows the old parser read wrongly.
    rescore_cols = ["result_set", "model", "condition", "rows", "rows_changed",
                    "accuracy_stored", "accuracy_rescored"]
    rescore = []
    for label, d, keys in [("multi_trial", multi, ["model"]),
                           ("ablation_multi_trial", ablation, ["model", "ablation"]),
                           ("prompts", prompts, ["model", "prompt_mode"])]:
        for key, g in d.groupby(keys):
            changed = int((g["valid"] != g["valid_rescored"]).sum())
            if changed:
                rescore.append({
                    "result_set": label,
                    "model": key[0],
                    "condition": key[1] if len(key) > 1 else "",
                    "rows": len(g),
                    "rows_changed": changed,
                    "accuracy_stored": round(100 * g["correct"].mean(), 1),
                    "accuracy_rescored": round(100 * g["correct_rescored"].mean(), 1),
                })
    pd.DataFrame(rescore, columns=rescore_cols).to_csv(OUT / "parser_rescore_41.csv", index=False)

    # 2. Per-model metrics, stored and re-scored.
    rows = []
    for model, g in multi.groupby("model"):
        for label, col in [("stored", "valid"), ("rescored", "valid_rescored")]:
            rows.append({"model": model, "scoring": label, **metrics(g, col)})
    table = pd.DataFrame(rows).sort_values(["accuracy", "model"], ascending=[False, True])
    table.to_csv(OUT / "elm_metrics_41.csv", index=False)

    # 3. Wilson interval on the majority vote over five trials, 41 cases.
    votes = (multi.groupby(["model", "file"])["correct_rescored"].sum() >= 3).unstack(0)
    wilson = []
    for model in votes.columns:
        k, n = int(votes[model].sum()), int(votes[model].notna().sum())
        lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
        wilson.append({"model": model, "correct_majority_vote": k, "cases": n,
                       "accuracy": round(100 * k / n, 1),
                       "wilson_lo": round(100 * lo, 1), "wilson_hi": round(100 * hi, 1)})
    pd.DataFrame(wilson).sort_values("accuracy", ascending=False).to_csv(
        OUT / "elm_accuracy_wilson_ci_41.csv", index=False)

    # 4. Pairs of the models above 4B.
    pairs = []
    for a, b in itertools.combinations(LARGER, 2):
        only_a, only_b, p = mcnemar(votes[a], votes[b])
        pairs.append({"model_a": a, "model_b": b, "only_a_correct": only_a,
                      "only_b_correct": only_b, "p_exact": p})
    pairs = add_holm(pairs)
    pd.DataFrame(pairs).sort_values("p_exact").to_csv(
        OUT / "elm_mcnemar_pairwise_41.csv", index=False)

    # 5. Full pipeline against each ablation, per model.
    avotes = (ablation.groupby(["model", "ablation", "file"])["correct_rescored"].sum() >= 3
              ).unstack(1)
    abl = []
    for model in LARGER:
        s = avotes.loc[model]
        for cond in ABLATIONS:
            only_full, only_cond, p = mcnemar(s["full"], s[cond])
            abl.append({"model": model, "condition": cond,
                        "full_correct": int(s["full"].sum()),
                        "condition_correct": int(s[cond].sum()),
                        "only_full_correct": only_full,
                        "only_condition_correct": only_cond, "p_exact": p})
    by_cond = []
    for cond in ABLATIONS:  # Holm within each condition, across the models
        by_cond += add_holm([r for r in abl if r["condition"] == cond])
    pd.DataFrame(by_cond).to_csv(OUT / "ablation_mcnemar_41.csv", index=False)

    # 6. Prompt strategies (single runs).
    pacc, ptests = [], []
    for model in PROMPT_MODELS:
        g = prompts[prompts["model"] == model]
        by_mode = {m: x.set_index("file") for m, x in g.groupby("prompt_mode")}
        for mode in PROMPT_MODES:
            x = by_mode[mode]
            pacc.append({"model": model, "prompt_mode": mode,
                         "accuracy_stored": round(100 * x["correct"].mean(), 1),
                         "accuracy_rescored": round(100 * x["correct_rescored"].mean(), 1),
                         "rows_changed": int((x["valid"] != x["valid_rescored"]).sum()),
                         "all_rows_valid_with_no_error_text": bool(
                             x["valid"].all() and x["errors"].isna().all()),
                         "raw_answers_saved": bool(x["has_raw"].all()),
                         "answers_with_no_verdict": int(x["unparsed"].sum())})
        std = by_mode["standard"]["correct_rescored"]
        for mode in PROMPT_MODES:
            if mode == "standard":
                continue
            other = by_mode[mode]["correct_rescored"].reindex(std.index)
            only_std, only_other, p = mcnemar(std, other)
            ptests.append({"model": model, "prompt_mode": mode,
                           "standard_correct": int(std.sum()),
                           "mode_correct": int(other.sum()),
                           "only_standard_correct": only_std,
                           "only_mode_correct": only_other, "p_exact": p})
    pd.DataFrame(pacc).to_csv(OUT / "prompt_accuracy_rescored_41.csv", index=False)
    pd.DataFrame(add_holm(ptests)).to_csv(OUT / "prompt_mcnemar_41.csv", index=False)

    # Console summary.
    pd.set_option("display.width", 220)
    print("Rows the old parser read wrongly:")
    print(pd.DataFrame(rescore).to_string(index=False))
    print("\nPer-model metrics after the re-score:")
    print(table[table["scoring"] == "rescored"].drop(columns="scoring").to_string(index=False))
    sig = sum(r["p_exact"] < 0.05 for r in pairs)
    print(f"\nLarger-model pairs with exact McNemar P < .05: {sig} of {len(pairs)} "
          f"(after Holm: {sum(r['p_holm'] < 0.05 for r in pairs)})")
    for cond in ABLATIONS:
        rs = [r for r in by_cond if r["condition"] == cond]
        print(f"Full against {cond}: P < .05 in {sum(r['p_exact'] < 0.05 for r in rs)} of {len(LARGER)} models "
              f"(after Holm: {sum(r['p_holm'] < 0.05 for r in rs)})")
    print(f"Cases: {len(GROUND_TRUTH)}; guidelines: "
          f"{len({c['cpg_file'] for c in GROUND_TRUTH.values()})}")


if __name__ == "__main__":
    main()
