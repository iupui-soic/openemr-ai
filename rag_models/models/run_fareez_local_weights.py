"""
Generate Fareez notes with a model run from its Hugging Face weights on this machine's GPUs,
using prompts rebuilt by models/build_fareez_prompts.py (identical inputs to round one).

Written for MedGemma 2 (google/medgemma-2-E4B-it and google/medgemma-2-26B-A4B-it), which is
built on Gemma 4 and needs transformers 5.10.1 or later. Settings follow the rated models:
the study system prompt and user prompt, temperature 0.3, no reasoning, at most 4,096 new
tokens. The weights are loaded in bfloat16 and spread over the visible GPUs.

Usage:
    python models/run_fareez_local_weights.py --prompts /path/prompts.json \
        --hf-name google/medgemma-2-26B-A4B-it --short-name medgemma-2-26b-a4b [--limit 1]

Each note is appended to results/fareez/local_{short-name}_raw.jsonl as soon as it is written,
so a run that stops continues where it stopped. The outputs are those of
run_fareez_round2_bedrock.py: one file per note in results/fareez/fareez_summaries/{short-name}/
and results/fareez/evaluation_results_{short-name}.csv.
"""
import argparse, csv, json, os, time
from datetime import datetime


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--hf-name", required=True)
    ap.add_argument("--short-name", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--loader", choices=["multimodal", "causal"], default="multimodal",
                    help="multimodal: AutoProcessor and AutoModelForMultimodalLM, as on the Gemma 4 model cards")
    ap.add_argument("--experts-implementation", default="",
                    help="for a mixture-of-experts model on torch before 2.11, where the default fails: grouped_mm")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    import torch
    import transformers
    token = os.environ.get("HF_TOKEN")
    t0 = time.time()
    if a.loader == "multimodal":
        from transformers import AutoProcessor, AutoModelForMultimodalLM
        tokenizer = AutoProcessor.from_pretrained(a.hf_name, token=token).tokenizer
        extra = {"experts_implementation": a.experts_implementation} if a.experts_implementation else {}
        model = AutoModelForMultimodalLM.from_pretrained(a.hf_name, dtype=torch.bfloat16, device_map="auto", token=token,
                                                         **extra)
    else:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tokenizer = AutoTokenizer.from_pretrained(a.hf_name, token=token)
        model = AutoModelForCausalLM.from_pretrained(a.hf_name, dtype=torch.bfloat16, device_map="auto", token=token)
    model.eval()
    print(f"loaded {a.hf_name} in {time.time() - t0:.0f}s, transformers {transformers.__version__}", flush=True)

    items = json.load(open(os.path.expanduser(a.prompts)))
    if a.limit:
        items = items[:a.limit]
    rag_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(rag_root, "results", "fareez")
    sdir = os.path.join(out, "fareez_summaries", a.short_name)
    os.makedirs(sdir, exist_ok=True)
    cache = os.path.join(out, f"local_{a.short_name}_raw.jsonl")
    done = {}
    if os.path.exists(cache):
        done = {json.loads(l)["conversation"]: json.loads(l) for l in open(cache)}

    results = []
    for it in items:
        if it["conversation"] in done:
            results.append(done[it["conversation"]]); continue
        messages = [{"role": "system", "content": it["system"]}, {"role": "user", "content": it["user"]}]
        inputs = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors="pt",
                                               add_generation_prompt=True, enable_thinking=False).to(model.device)
        n_in = inputs["input_ids"].shape[-1]
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=True,
                                 temperature=a.temperature, top_p=0.95)
        new = gen[0][n_in:]
        raw = tokenizer.decode(new, skip_special_tokens=False)
        text = tokenizer.decode(new, skip_special_tokens=True).strip()
        rec = dict(conversation=it["conversation"], detected_condition=it["detected_condition"], summary=text,
                   raw_output=raw, total_time=round(time.time() - t0, 2), input_tokens=int(n_in),
                   output_tokens=int(len(new)),
                   finish_reason="max_tokens" if len(new) >= a.max_new_tokens else "end_turn", model=a.hf_name)
        with open(cache, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(rec["conversation"], rec["input_tokens"], rec["output_tokens"], rec["finish_reason"],
              f"{rec['total_time']:.0f}s", flush=True)
        results.append(rec)

    for r in results:
        with open(os.path.join(sdir, f"{r['conversation']}.txt"), "w", encoding="utf-8") as f:
            f.write(f"Model: {r['model']}\nPatient: {r['conversation']}\nDetected Disease: {r['detected_condition']}\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\nTime: {r['total_time']:.2f}s\n")
            f.write(f"Tokens: {r['input_tokens']:,} in / {r['output_tokens']:,} out\n" + "=" * 60 + "\n\n")
            f.write(r["summary"])
    with open(os.path.join(out, f"evaluation_results_{a.short_name}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient_name", "model", "detected_disease", "total_time_s", "input_tokens", "output_tokens",
                    "summary_chars", "summary_words", "finish_reason"])
        for r in results:
            w.writerow([r["conversation"], a.short_name, r["detected_condition"], r["total_time"], r["input_tokens"],
                        r["output_tokens"], len(r["summary"]), len(r["summary"].split()), r["finish_reason"]])
    print(f"saved {len(results)} notes to {sdir}")


if __name__ == "__main__":
    main()
