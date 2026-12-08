#!/usr/bin/env python3
"""Run prompt-mode comparison (5 strategies × 4 models) on the 41-case
benchmark via Groq. Mirrors the behaviour of run_multi_trial.py but does
single-run per (model, prompt) combination and writes one CSV per pair into
results/prompts/.

    python run_prompt_experiments_41.py                         # every missing (model, prompt) file
    python run_prompt_experiments_41.py --models gpt-oss-20b gpt-oss-120b \
        --modes minimal structured --output-dir results/prompts/rerun
    python run_prompt_experiments_41.py --models qwen3-32b --local-weights     # open weights on local GPUs
    python run_prompt_experiments_41.py --models medgemma-2-26b-a4b --local-weights --batch-size 1  # as stored

Groq stopped serving Qwen3-32B and Llama 3.3 70B in 2026. --local-weights runs
a model from its Hugging Face weights instead (LOCAL_WEIGHTS below), in bfloat16
across the visible GPUs, with the model's own chat template and reasoning
default, temperature 0.1 and top-p 0.95, and the same limit of 4,096 new tokens.

MedGemma 2 26B A4B (google/medgemma-2-26B-A4B-it, released 2026-12-03) runs the
same way, from its Hugging Face weights. Its chat template leaves thinking off
unless asked, the mode in which Gemma 4 26B A4B, the model it is built on, was
run (modal_gemma_gguf.py). The template already begins with <bos>, so the
rendered text is tokenized without adding a second one. run_multi_trial.py and
run_ablation_multi_trial.py run open weights through the same functions
(--local-weights), and modal_local_weights.py runs the three runners on a Modal GPU.
The stored MedGemma 2 26B A4B files were run one prompt at a time (--batch-size 1);
in batches of six, some verdicts changed with the other prompts in the batch.

Each row holds the raw answer, why the model stopped (finish_reason) and the
length of its reasoning text, so an empty answer can be told from an unread one."""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))

from modal_app import (build_prompt, parse_response, extract_embedded_errors,
                       MAX_PROMPT_CHARS_GROQ)

TEST_DATA_DIR = BASE_DIR / "test_data"
GROUND_TRUTH_FILE = TEST_DATA_DIR / "ground_truth.json"
OUTPUT_DIR = BASE_DIR / "results" / "prompts"

# Model ids and request settings are shared by the three runners (elm_llm.py).
# Groq has stopped serving Qwen3-32B and Llama 3.3 70B, and the Llama 3.3 70B
# column was dropped from the study.
from elm_llm import MODELS as GROQ_MODELS, TEMPERATURE, chat, make_client, provider  # noqa: E402

PROMPT_MODES = ["standard", "cot", "structured", "minimal", "few-shot"]

# Open weights for --local-weights.
LOCAL_WEIGHTS = {
    "qwen3-32b": "Qwen/Qwen3-32B",
    "llama-3.3-70b": "meta-llama/Llama-3.3-70B-Instruct",
    "medgemma-2-26b-a4b": "google/medgemma-2-26B-A4B-it",
}
MAX_NEW_TOKENS = 4096


def load_test_data():
    with open(GROUND_TRUTH_FILE) as f:
        gt = json.load(f)
    items = []
    for fname, tc in gt["test_cases"].items():
        elm_path = TEST_DATA_DIR / fname
        if not elm_path.exists():
            print(f"  WARNING: {fname} not found, skipping")
            continue
        with open(elm_path) as f:
            elm_json = json.load(f)
        cpg_content = None
        cpg_file = tc.get("cpg_file")
        if cpg_file:
            cpg_path = TEST_DATA_DIR / cpg_file
            if cpg_path.exists():
                with open(cpg_path) as f:
                    cpg_content = f.read()
        library = elm_json.get("library", {}).get("identifier", {}).get("id", fname)
        items.append({
            "file_name": fname, "elm_json": elm_json, "library_name": library,
            "cpg_content": cpg_content, "cpg_file": cpg_file,
            "expected_valid": tc["valid"],
        })
    return items


def run_one(client, model_id, groq_model, items, prompt_mode):
    results = []
    for i, item in enumerate(items, 1):
        print(f"    [{i}/{len(items)}] {item['file_name']}", end="", flush=True)
        embedded = extract_embedded_errors(item["elm_json"])
        if embedded:
            r = {"file": item["file_name"], "library": item["library_name"],
                 "model": model_id, "valid": False, "errors": embedded,
                 "warnings": [], "source": "embedded", "time_seconds": 0}
        else:
            prompt = build_prompt(item["elm_json"], item["library_name"],
                                  item["cpg_content"],
                                  max_chars=None,
                                  prompt_mode=prompt_mode)
            start = time.time()
            try:
                out = chat(client, model_id, prompt)
                answer = out["answer"]
                parsed = parse_response(answer)
                r = {"file": item["file_name"], "library": item["library_name"],
                     "model": model_id, "valid": parsed["valid"],
                     "errors": parsed["errors"], "warnings": parsed["warnings"],
                     "raw_response": answer, "parse_ok": parsed["parse_ok"],
                     "finish_reason": out["finish_reason"], "reasoning_chars": out["reasoning_chars"],
                     "completion_tokens": out["completion_tokens"], "prompt_tokens": out["prompt_tokens"],
                     "source": out["source"], "time_seconds": time.time() - start}
            except Exception as e:
                print(f"  ERROR: {e}")
                r = {"file": item["file_name"], "library": item["library_name"],
                     "model": model_id, "valid": None,
                     "errors": [f"API error: {str(e)[:200]}"],
                     "warnings": [], "source": "error",
                     "time_seconds": time.time() - start}
        r["cpg_file"] = item.get("cpg_file")
        r["has_cpg"] = item["cpg_content"] is not None
        r["expected_valid"] = item["expected_valid"]
        r["correct"] = r["valid"] == item["expected_valid"]
        r["has_ground_truth"] = True
        results.append(r)
        status = "OK" if r["correct"] else "WRONG"
        print(f"  {status} ({r['time_seconds']:.1f}s)")
    correct = sum(1 for r in results if r["correct"])
    print(f"    => {correct}/{len(results)} ({correct/len(results)*100:.1f}%)")
    return results


def load_local(hf_name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {hf_name} (bfloat16) ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(hf_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(hf_name, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    torch.manual_seed(0)
    return model, tokenizer


def generate_local(model, tokenizer, prompts):
    """One batch of prompts. Returns a dict per prompt in the shape of the Groq path."""
    import re
    import torch

    texts = [tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                           add_generation_prompt=True) for p in prompts]
    # A chat template that writes the <bos> itself must not get a second one from the tokenizer.
    bos = tokenizer.bos_token
    add_special = not (bos and texts[0].startswith(bos))
    enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=add_special).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=True,
                             temperature=TEMPERATURE, top_p=0.95)
    results = []
    for i in range(len(prompts)):
        new = out[i][enc.input_ids.shape[1]:]
        n_new = int((new != tokenizer.pad_token_id).sum())
        answer = tokenizer.decode(new, skip_special_tokens=True).strip()
        think = re.search(r"<think>(.*?)(?:</think>|$)", answer, re.S)
        results.append({"answer": answer,
                        "finish_reason": "length" if n_new >= MAX_NEW_TOKENS else "stop",
                        "reasoning_chars": len(think.group(1)) if think else 0,
                        "completion_tokens": n_new,
                        "prompt_tokens": int(enc.attention_mask[i].sum())})
    return results


def run_one_local(model, tokenizer, model_id, items, prompt_mode, batch_size, ablation_mode="full",
                  token_budget=None):
    """One pass over the cases with local weights, with the prompts of the API path (max_chars=None).

    With token_budget the cases are batched by prompt length, so that a batch holds at most that
    many padded prompt tokens and a long raw-JSON prompt runs alone. The rows keep the case order.
    """
    prompts = [build_prompt(it["elm_json"], it["library_name"], it["cpg_content"], max_chars=None,
                            ablation_mode=ablation_mode, prompt_mode=prompt_mode) for it in items]
    if token_budget:
        lengths = [len(tokenizer(p, add_special_tokens=False).input_ids) for p in prompts]
        batches, current = [], []
        for k in sorted(range(len(items)), key=lambda k: lengths[k]):
            if current and (len(current) == batch_size or lengths[k] * (len(current) + 1) > token_budget):
                batches.append(current)
                current = []
            current.append(k)
        batches.append(current)
    else:
        batches = [list(range(s, min(s + batch_size, len(items)))) for s in range(0, len(items), batch_size)]
    rows = {}
    for batch in batches:
        t0 = time.time()
        outs = generate_local(model, tokenizer, [prompts[k] for k in batch])
        seconds = (time.time() - t0) / len(batch)
        for k, o in zip(batch, outs):
            item = items[k]
            parsed = parse_response(o["answer"])
            r = {"file": item["file_name"], "library": item["library_name"], "model": model_id,
                 "valid": parsed["valid"], "errors": parsed["errors"], "warnings": parsed["warnings"],
                 "raw_response": o["answer"], "parse_ok": parsed["parse_ok"],
                 "finish_reason": o["finish_reason"], "reasoning_chars": o["reasoning_chars"],
                 "completion_tokens": o["completion_tokens"], "prompt_tokens": o["prompt_tokens"],
                 "source": "local", "time_seconds": seconds,
                 "cpg_file": item.get("cpg_file"), "has_cpg": item["cpg_content"] is not None,
                 "expected_valid": item["expected_valid"], "has_ground_truth": True}
            r["correct"] = r["valid"] == item["expected_valid"]
            rows[k] = r
        done = sum(1 for r in rows.values() if r["correct"])
        print(f"    [{len(rows)}/{len(items)}] correct so far {done} ({seconds:.1f}s per prompt)", flush=True)
    results = [rows[k] for k in range(len(items))]
    correct = sum(1 for r in results if r["correct"])
    print(f"    => {correct}/{len(results)} ({correct/len(results)*100:.1f}%)", flush=True)
    return results


def save_results(results, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["file", "library", "model", "valid", "time_seconds",
                  "errors", "warnings", "raw_response", "parse_ok", "finish_reason", "reasoning_chars",
                  "completion_tokens", "prompt_tokens", "source", "cpg_file", "has_cpg",
                  "has_ground_truth", "correct", "expected_valid"]
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        for r in results:
            row = r.copy()
            row["errors"] = "; ".join(r.get("errors", []))
            row["warnings"] = "; ".join(r.get("warnings", []))
            writer.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(GROQ_MODELS),
                    choices=list(GROQ_MODELS) + [m for m in LOCAL_WEIGHTS if m not in GROQ_MODELS])
    ap.add_argument("--modes", nargs="+", choices=PROMPT_MODES, default=PROMPT_MODES)
    ap.add_argument("--output-dir", default=str(OUTPUT_DIR),
                    help="a (model, prompt) pair whose file is already there is skipped")
    ap.add_argument("--local-weights", action="store_true",
                    help="run the models from their Hugging Face weights on local GPUs (see LOCAL_WEIGHTS)")
    ap.add_argument("--batch-size", type=int, default=6, help="prompts per batch with --local-weights")
    args = ap.parse_args()
    output_dir = Path(args.output_dir)

    if args.local_weights:
        items = load_test_data()
        print(f"Loaded {len(items)} test cases")
        output_dir.mkdir(parents=True, exist_ok=True)
        for model_id in args.models:
            if model_id not in LOCAL_WEIGHTS:
                print(f"ERROR: no open weights listed for {model_id}")
                sys.exit(1)
            model, tokenizer = load_local(LOCAL_WEIGHTS[model_id])
            for mode in args.modes:
                output_path = output_dir / f"results-{model_id}-{mode}.csv"
                if output_path.exists():
                    print(f"\n  Skipping {model_id} {mode} (already exists)")
                    continue
                print(f"\n{'='*60}\n  {model_id}  |  prompt={mode}  |  local weights\n{'='*60}", flush=True)
                save_results(run_one_local(model, tokenizer, model_id, items, mode, args.batch_size), output_path)
            del model
        print("\nDone.")
        return

    api_key = os.environ.get("GROQ_API_KEY")
    needs_groq = any(provider(m) == "groq" for m in args.models)
    if needs_groq and not api_key:
        env_file = BASE_DIR.parent / ".env"
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                if line.startswith("GROQ_API_KEY="):
                    api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    os.environ["GROQ_API_KEY"] = api_key
                    break
    if needs_groq and not api_key:
        print("ERROR: GROQ_API_KEY not set")
        sys.exit(1)

    items = load_test_data()
    print(f"Loaded {len(items)} test cases")

    output_dir.mkdir(parents=True, exist_ok=True)

    for model_id in args.models:
        groq_model = GROQ_MODELS[model_id]
        client = make_client(model_id)
        for mode in args.modes:
            output_path = output_dir / f"results-{model_id}-{mode}.csv"
            if output_path.exists():
                print(f"\n  Skipping {model_id} {mode} (already exists)")
                continue
            print(f"\n{'='*60}\n  {model_id}  |  prompt={mode}\n{'='*60}")
            results = run_one(client, model_id, groq_model, items, mode)
            save_results(results, output_path)
            time.sleep(2)
    print("\nDone.")


if __name__ == "__main__":
    main()
