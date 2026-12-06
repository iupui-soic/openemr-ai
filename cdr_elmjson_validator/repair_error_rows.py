"""Ask again for the rows of a result file where the call itself failed.

The runners store a failed call (a rate limit that outlasted the retries, a
timeout) as a row with source "error" and valid False. This script sends the
same prompt again for those rows only and writes the answer into the row, so
that a provider error is not scored as a wrong answer. Rows with any other
source are left as they are.

    python repair_error_rows.py results/ablation_multi_trial/results-qwen3.8-27b-no_cpg_no_simplify-trial3.csv

The ablation condition is read from the "ablation" column and the prompt
strategy from the file name (results-<model>-<strategy>.csv in results/prompts/).
"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from modal_app import build_prompt, parse_response, MAX_PROMPT_CHARS_GROQ  # noqa: E402
from elm_llm import chat, make_client  # noqa: E402
from run_prompt_experiments_41 import PROMPT_MODES, load_test_data  # noqa: E402


def main():
    items = {i["file_name"]: i for i in load_test_data()}
    for path in map(Path, sys.argv[1:]):
        d = pd.read_csv(path)
        failed = d.index[d["source"] == "error"]
        print(f"{path.name}: {len(failed)} failed row(s)")
        if not len(failed):
            continue
        d = d.astype({c: object for c in ("valid", "errors", "warnings", "raw_response", "finish_reason", "source")
                      if c in d.columns})
        mode = next((m for m in PROMPT_MODES if path.stem.endswith(f"-{m}")), "standard")
        for i in failed:
            item, model_id = items[d.at[i, "file"]], d.at[i, "model"]
            ablation = d.at[i, "ablation"] if "ablation" in d.columns else "full"
            prompt = build_prompt(item["elm_json"], item["library_name"], item["cpg_content"],
                                  max_chars=MAX_PROMPT_CHARS_GROQ, ablation_mode=ablation, prompt_mode=mode)
            start = time.time()
            out = chat(make_client(model_id), model_id, prompt)
            parsed = parse_response(out["answer"])
            row = {"valid": parsed["valid"], "errors": "; ".join(parsed["errors"]),
                   "warnings": "; ".join(parsed["warnings"]), "raw_response": out["answer"],
                   "parse_ok": parsed["parse_ok"], "finish_reason": out["finish_reason"],
                   "reasoning_chars": out["reasoning_chars"], "completion_tokens": out["completion_tokens"],
                   "prompt_tokens": out["prompt_tokens"], "source": out["source"],
                   "time_seconds": time.time() - start,
                   "correct": parsed["valid"] == bool(d.at[i, "expected_valid"])}
            for k, v in row.items():
                if k in d.columns:
                    d.at[i, k] = v
            print(f"  {d.at[i, 'file']}: valid {parsed['valid']}, finish {out['finish_reason']}")
        d.to_csv(path, index=False)


if __name__ == "__main__":
    main()
