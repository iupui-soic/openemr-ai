"""
Second rating round: generate Fareez notes with a model on Amazon Bedrock (Converse API),
using prompts rebuilt by models/build_fareez_prompts.py (identical inputs to round one).

Defaults target LLaMA-4-Scout through the US inference profile. Settings: temperature 0.3,
at most 4,096 output tokens. Needs AWS credentials with bedrock:InvokeModel in a US region
and model access enabled. Confirm that model invocation logging is off before sending charts.

Amazon Ergo 1.0 refuses the temperature field and reasons before it answers, and the reasoning
counts against the output limit. It is run with --no-temperature and a larger limit:
    python models/run_fareez_round2_bedrock.py --prompts /path/prompts.json \
        --model us.amazon.ergo-1.0 --short-name amazon-ergo --no-temperature --max-tokens 32768

The prompt asks for a comprehensive summary and sets no length, and Ergo's notes came out longer
than those of every rated model (1,382 words on average against 529 to 1,005). --word-limit N adds
one instruction to the prompt, after its last numbered instruction and with nothing else changed:
"10. Keep the whole summary to no more than N words. Be concise and do not repeat information
across sections." The rated models were not given this instruction, so such a run is a model of its
own, under its own --short-name:
    python models/run_fareez_round2_bedrock.py --prompts /path/prompts.json \
        --model us.amazon.ergo-1.0 --short-name amazon-ergo-1000w --no-temperature --max-tokens 32768 --word-limit 1000

Kimi K3.1 Pro - Highspeed (moonshotai.kimi-k3.1) also refuses the temperature field and reasons
before it answers, at its highest effort unless told otherwise. It was run with the settings of
Amazon Ergo and with zero data retention required:
    python models/run_fareez_round2_bedrock.py --prompts /path/prompts.json \
        --model global.moonshotai.kimi-k3.1 --short-name kimi-k3.1-pro --no-temperature --max-tokens 32768 \
        --require-zdr --workers 4
The US profile (us.moonshotai.kimi-k3.1) wrote the first two notes and then stopped answering, so the
other 38 went through the global profile, which may process a request in any commercial AWS Region.
The file of each note names the profile that wrote it.

--require-zdr stops the run unless Bedrock's data retention mode for these requests is "none" (zero
data retention: nothing is written to storage). The mode is set per Region on the account or on the
default project, and the project's mode wins unless it is "inherit". With "inherit" on both, each
model keeps its own default, which AWS does not publish for every model.

Usage:
    python models/run_fareez_round2_bedrock.py --prompts /path/prompts.json [--dry] [--limit 1]
"""
import argparse, csv, json, os, threading, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime


def retention_mode(region):
    """The data retention mode that applies to a request without a project in this Region. Read with
    signed requests, because boto3 before the 2026 releases has no call for it."""
    import boto3, urllib.request
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest
    creds = boto3.Session().get_credentials().get_frozen_credentials()

    def get(path):
        url = f"https://bedrock.{region}.amazonaws.com{path}"
        req = AWSRequest(method="GET", url=url)
        SigV4Auth(creds, "bedrock", region).add_auth(req)
        with urllib.request.urlopen(urllib.request.Request(url, headers=dict(req.headers)), timeout=30) as r:
            return json.load(r)
    project = get("/projects/default")["dataRetention"]["mode"]
    return project if project != "inherit" else get("/data-retention")["mode"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--model", default="us.meta.llama4-scout-17b-instruct-v1:0")
    ap.add_argument("--short-name", default="llama-4-scout")
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--no-temperature", action="store_true",
                    help="leave the temperature out of the request, for models that refuse the field")
    ap.add_argument("--word-limit", type=int, default=0,
                    help="add an instruction to keep the summary to at most this many words")
    ap.add_argument("--require-zdr", action="store_true",
                    help="stop unless the data retention mode for these requests is none")
    ap.add_argument("--workers", type=int, default=1, help="notes generated at the same time")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry", action="store_true", help="one call with no study data, to check access")
    a = ap.parse_args()
    import boto3
    from botocore.config import Config
    br = boto3.client("bedrock-runtime", region_name=a.region,
                      config=Config(read_timeout=600, retries={"max_attempts": 8, "mode": "adaptive"}))
    try:
        log = boto3.client("bedrock", region_name=a.region).get_model_invocation_logging_configuration()
        print("invocation logging configured:", bool(log.get("loggingConfig")))
    except Exception as e:
        print("could not read invocation logging configuration:", str(e)[:120])
    try:
        mode = retention_mode(a.region)
    except Exception as e:
        mode = f"unknown ({str(e)[:100]})"
    print("data retention mode:", mode)
    if a.require_zdr and mode != "none":
        raise SystemExit("--require-zdr: the data retention mode is not none, so nothing was sent")
    inference = {"maxTokens": a.max_tokens}
    if not a.no_temperature:
        inference["temperature"] = 0.3
    items = json.load(open(os.path.expanduser(a.prompts)))
    if a.word_limit:
        last = "9. Do NOT use any markdown syntax - plain text only"
        for it in items:
            assert it["user"].count(last) == 1, f"{it['conversation']}: the prompt does not end its instructions as expected"
            it["user"] = it["user"].replace(last, f"{last}\n10. Keep the whole summary to no more than {a.word_limit} words. "
                                                  "Be concise and do not repeat information across sections.")
    if a.dry:
        items = [{"conversation": "DRY", "detected_condition": "", "system": "You are concise.",
                  "user": "Reply with the single word: ready"}]
    elif a.limit:
        items = items[:a.limit]
    rag_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(rag_root, "results", "fareez")
    sdir = os.path.join(out, "fareez_summaries", a.short_name)
    cache = os.path.join(out, f"round2_{a.short_name}_raw.jsonl")  # each note is saved as soon as it returns
    done = {}
    if os.path.exists(cache) and not a.dry:
        done = {json.loads(l)["conversation"]: json.loads(l) for l in open(cache)}
    lock = threading.Lock()

    def generate(it):
        if it["conversation"] in done:
            return done[it["conversation"]]
        t0 = time.time()
        # The US inference profile routes across regions. A region where this Legacy model has not
        # been used in the last 30 days refuses the call, so a refused call is retried.
        for attempt in range(12):
            try:
                r = br.converse(modelId=a.model, system=[{"text": it["system"]}],
                                messages=[{"role": "user", "content": [{"text": it["user"]}]}],
                                inferenceConfig=inference)
                break
            except br.exceptions.ResourceNotFoundException as e:
                print(f"{it['conversation']} refused (attempt {attempt + 1}): {str(e)[:90]}", flush=True)
                time.sleep(3)
        else:
            raise RuntimeError(f"{it['conversation']}: refused 12 times")
        text = "".join(b.get("text", "") for b in r["output"]["message"]["content"]).strip()
        rec = dict(conversation=it["conversation"], detected_condition=it["detected_condition"], summary=text,
                   total_time=round(time.time() - t0, 2),
                   # A model that caches the prompt reports the cached part separately.
                   input_tokens=sum(r["usage"].get(k, 0) for k in
                                    ("inputTokens", "cacheReadInputTokens", "cacheWriteInputTokens")),
                   output_tokens=r["usage"]["outputTokens"], finish_reason=r["stopReason"], model=a.model)
        with lock:
            print(it["conversation"], rec["output_tokens"], rec["finish_reason"], flush=True)
            if not a.dry:
                with open(cache, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        return rec

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(generate, items))
    if a.dry:
        print(results); return
    os.makedirs(sdir, exist_ok=True)
    for r in results:
        with open(os.path.join(sdir, f"{r['conversation']}.txt"), "w", encoding="utf-8") as f:
            f.write(f"Model: {r.get('model', a.model)}\nPatient: {r['conversation']}\nDetected Disease: {r['detected_condition']}\n")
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
