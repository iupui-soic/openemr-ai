#!/usr/bin/env python3
"""Score stored raw answers again with the current parser.

Result files written since 2026-12-06 keep the model's raw answer, so a change
to parse_response() in modal_app.py can be applied without running a model
again. For every row with a raw answer this script parses the answer, and
where the verdict differs from the stored one it rewrites valid, errors,
warnings, parse_ok and correct in place. Rows without a raw answer are left
alone.

    python rescore_from_raw.py                      # every results folder, report only
    python rescore_from_raw.py --write              # and rewrite the files
    python rescore_from_raw.py --write results/prompts/results-*.csv
"""
import argparse
import ast
import csv
import glob
import re
from pathlib import Path

HERE = Path(__file__).parent
DEFAULT = ["results/multi_trial/results-*.csv", "results/ablation_multi_trial/results-*.csv",
           "results/prompts/results-*.csv"]


def load_parser():
    """Take parse_response from modal_app.py without importing Modal."""
    tree = ast.parse((HERE / "modal_app.py").read_text())
    keep = [n for n in tree.body
            if (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "").startswith("_"))
            or (isinstance(n, ast.FunctionDef) and n.name in ("is_none_like", "parse_response"))]
    scope = {"re": re}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "modal_app.py", "exec"), scope)
    return scope["parse_response"]


def as_bool(text):
    return {"True": True, "False": False}.get(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", help="result files or patterns (default: every results folder)")
    ap.add_argument("--write", action="store_true", help="rewrite the files (default: report only)")
    args = ap.parse_args()
    parse = load_parser()

    paths = sorted({p for pattern in (args.files or [str(HERE / d) for d in DEFAULT])
                    for p in glob.glob(pattern)})
    total_verdicts = 0
    total_rows = 0
    for path in paths:
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            fields, rows = reader.fieldnames, list(reader)
        if "raw_response" not in fields:
            continue
        changed = 0
        verdicts = 0
        for row in rows:
            raw = row.get("raw_response")
            if raw is None or (raw == "" and row.get("source") in ("embedded", "error")):
                continue
            parsed = parse(raw)
            new_valid = "" if parsed["valid"] is None else str(parsed["valid"])
            new_errors = "; ".join(parsed["errors"])
            new_warnings = "; ".join(parsed["warnings"])
            new_parse_ok = str(parsed["parse_ok"])
            new_correct = str(parsed["valid"] == as_bool(row["expected_valid"]))
            if (new_valid == row["valid"] and new_errors == row.get("errors", "")
                    and new_warnings == row.get("warnings", "")
                    and new_parse_ok == row.get("parse_ok", new_parse_ok)):
                continue
            verdict_changed = new_valid != row["valid"]
            changed += 1
            if verdict_changed:
                verdicts += 1
            was = row["valid"] or "no verdict"
            row["valid"] = new_valid
            row["errors"] = new_errors
            row["warnings"] = new_warnings
            row["parse_ok"] = new_parse_ok
            row["correct"] = new_correct
            if verdict_changed:
                print(f"  {Path(path).name}: {row['file']}: {was} -> {row['valid'] or 'no verdict'}"
                      f" (expected {row['expected_valid']})")
        total_verdicts += verdicts
        total_rows += changed
        if changed and args.write:
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
    print(f"{total_verdicts} verdict(s) and {total_rows} row(s) differ in {len(paths)} file(s)"
          + ("" if args.write or not total_rows else ". Run with --write to apply."))


if __name__ == "__main__":
    main()
