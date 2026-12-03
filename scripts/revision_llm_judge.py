"""
LLM-as-a-judge ratings of the Fareez notes, with the instrument the clinician raters used.

A judge model rates one note per request. It is given what a rater was given in the rating packet:
the transcript (Section A), the OpenEMR extract (Section B) and the note (Section C), with the model
that wrote the note hidden. Its instructions are the rating instrument itself
(rag_models/clinician_validation/clinician_rating_instrument.md, up to the rating sheet). It returns
the six 1-to-5 scores and a short comment as JSON. No clinician rating is shown to a judge.

Each judge is called through the API of its own vendor, with that vendor's Python SDK and a key read
from the environment or from rag_models/.env:

    judge              vendor      key                  reasoning setting
    claude-opus-5-5    Anthropic   ANTHROPIC_API_KEY    effort high
    gpt-6.2-astra      OpenAI      OPENAI_API_KEY       reasoning effort high
    gemini-4-neon      Google      GEMINI_API_KEY       thinking level low

No sampling parameter is set, because these models do not take one. A judge that declines a note or
is cut off gets no score for it: no other model answers in its place, so every score of a judge
comes from that judge.

Cost. A judge writes about 130 tokens per note. The cost is in what it reads (the instrument, the
transcript, the chart extract and the note, 9,000 to 16,000 tokens per request) and in its reasoning,
which is billed as output. The transcript and chart are the same for every note of a conversation, so
they are sent first and marked as a cached prefix for Anthropic and OpenAI. Gemini 4 caches on its
own account and gave no cache hit on this key, so its thinking level is set to low, which cut its
reasoning from about 4,300 to about 1,300 tokens per note.

Notes rated: the 239 clinician-rated notes of six models and, with --extra-models, the 40 notes of
each further model (for example amazon-ergo, which the clinicians did not rate). The judges are
compared in two stages to limit the cost. With --screen a judge rates only the rated notes of 16
conversations, a random sample stratified by specialty (seed 2026), drawn before any judge was
compared with the clinicians and listed in llm_judge_screening_set.csv. The judge closest to the
clinicians on those notes then rates every conversation, and the 24 conversations outside the sample
are a check of that judge on notes that had no part in choosing it.

Each answer is appended to rag_models/results/revision/llm_judge/raw_{judge}_pass{n}.jsonl as soon as
it returns, so a run that stops continues where it stopped. After every run the scores of all judges
are written to rag_models/results/revision/llm_judge_scores.csv and the runs to llm_judge_runs.csv.
The cost in llm_judge_runs.csv is an estimate from list prices.

Needs Python 3.10 or later and: pip install anthropic openai google-genai pandas

Usage (repo root):
    python scripts/revision_llm_judge.py --repo . --judge claude-opus-5-5 --extra-models amazon-ergo --dry
    python scripts/revision_llm_judge.py --repo . --judge claude-opus-5-5 --screen          # once per judge
    python scripts/revision_llm_judge.py --repo . --judge claude-opus-5-5 --extra-models amazon-ergo   # the chosen judge
    python scripts/revision_llm_judge.py --repo . --judge claude-opus-5-5 --screen --pass-id 2

--dry builds the prompts and prints their sizes without calling a model. --limit N rates the notes of
the first N conversations only. --pass-id 2 is a repeat pass for test-retest agreement. --effort low
runs a judge at another reasoning setting and stores its scores as a judge of its own, named
{judge}-{effort} (for example claude-opus-5-5-low), so that the two settings can be compared.
"""
import argparse, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

DIMS = ["accuracy", "completeness", "organization", "conciseness", "clinical_utility", "overall_quality"]
RATED_MODELS = ["gpt-oss-120b", "gpt-oss-20b", "qwen3-32b", "medgemma-4b", "qwen3.8-27b", "llama-4-scout"]
FAILED = {("MSK0037", "medgemma-4b")}  # failed generation, not rated

# USD per million tokens: input, cached input, cache write (None if not billed separately), output.
JUDGES = {
    "claude-opus-5-5": dict(vendor="anthropic", model="claude-opus-5-5", effort="high", key="ANTHROPIC_API_KEY",
                            max_tokens=16000, price=(4.00, 0.20, 5.00, 20.00)),
    "gpt-6.2-astra": dict(vendor="openai", model="gpt-6.2-astra", effort="high", key="OPENAI_API_KEY",
                          max_tokens=32000, price=(8.00, 0.40, 10.00, 40.00)),
    "gemini-4-neon": dict(vendor="google", model="gemini-4-neon", effort="low", key="GEMINI_API_KEY",
                          max_tokens=32000, price=(3.00, 0.15, None, 15.00)),
}
SCREEN_N, SCREEN_SEED = 16, 2026


def screening_set(R, n=SCREEN_N, seed=SCREEN_SEED):
    """The conversations on which the judges are compared: a random sample of n of the 40, with each
    specialty (the first three letters of the conversation name) represented in proportion."""
    import random
    convs = sorted(s["file_name"] for s in json.load(open(f"{R}/data/fareez_selected_40.json")))
    strata = {}
    for c in convs:
        strata.setdefault(c[:3], []).append(c)
    quota = {k: n * len(v) / len(convs) for k, v in strata.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(strata, key=lambda k: (take[k] - quota[k], k))[:n - sum(take.values())]:
        take[k] += 1  # the places left over go to the specialties with the largest remainders
    rng = random.Random(seed)
    return sorted(c for k in sorted(strata) for c in rng.sample(strata[k], take[k]))

ROLE = ("You are a physician taking part in a research study as a rater of AI-generated clinical notes. "
        "Apply the rating instrument below exactly as written.")
ANSWER = ("## How to answer\n\n"
          "Reply with one JSON object and nothing else, in this form:\n\n"
          '{"comments": "<at most 60 words on the errors, omissions or strengths that decided your scores>", '
          '"accuracy": 0, "completeness": 0, "organization": 0, "conciseness": 0, "clinical_utility": 0, '
          '"overall_quality": 0}\n\n'
          "Replace each 0 with your score, an integer from 1 to 5.")
RULE, HASH = "-" * 60, "#" * 80


def load_env(path):
    """Read KEY=VALUE lines of a .env file into the environment, without replacing what is set."""
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$", line)
        if m and not line.lstrip().startswith("#"):
            os.environ.setdefault(m.group(1), m.group(2).strip("'\""))


def instrument(R):
    """The rating instrument as the raters received it, up to the rating sheet."""
    text = open(f"{R}/clinician_validation/clinician_rating_instrument.md", encoding="utf-8").read()
    return text.split("### Rating Sheet Format")[0].rstrip().rstrip("-").rstrip()


def packet_transcripts(R):
    """Section A of the released rating packet: the transcript text that the raters read."""
    text = open(f"{R}/rating_packets/packet_rater_1.txt", encoding="utf-8").read()
    out = {}
    for item in re.split(r"#{80}\n# SUMMARY ", text)[1:]:
        conv = re.search(r"# Conversation: (\w+)", item).group(1)
        out[conv] = re.search(r"SECTION A: ORIGINAL TRANSCRIPT\n-+\n\n(.*?)\n\n-+\nSECTION B", item, re.S).group(1)
    return out


def build_items(R, extra_models):
    sys.path.insert(0, f"{R}/clinician_validation")
    from generate_rating_packets import load_openemr_extract, load_summary
    selection = json.load(open(f"{R}/data/fareez_selected_40.json"))
    transcripts = packet_transcripts(R)
    items = []
    for s in selection:
        conv = s["file_name"]
        shared = "\n".join([
            HASH, "# SUMMARY TO RATE",
            f"# Conversation: {conv} | Specialty: {s.get('category', '')} | Condition: {s.get('detected_condition', '')}",
            HASH, "", RULE, "SECTION A: ORIGINAL TRANSCRIPT", RULE, "", transcripts[conv], "",
            RULE, "SECTION B: OPENEMR DATA EXTRACT", RULE, "", load_openemr_extract(conv), ""])
        for model in RATED_MODELS + list(extra_models):
            if (conv, model) in FAILED:
                continue
            summary = load_summary(model, conv)
            if not summary:
                raise SystemExit(f"no note for {model} {conv}")
            note = "\n".join(["", RULE, "SECTION C: AI-GENERATED SUMMARY", RULE, "", summary, "",
                              RULE, "RATING SHEET", RULE, "",
                              "Rate the summary in Section C on the six dimensions. Reply with the JSON object only."])
            items.append(dict(conversation=conv, model=model, shared=shared, note=note))
    return items


def parse_scores(text):
    """The six integer scores and the comment from a judge's answer, or None if they are not all there."""
    found = None
    for m in re.finditer(r"\{.*\}", text or "", re.S):
        try:
            found = json.loads(m.group(0)); break
        except json.JSONDecodeError:
            continue
    if not isinstance(found, dict):
        found = {d: int(m.group(1)) for d in DIMS for m in [re.search(rf'"{d}"\s*:\s*"?([1-5])\b', text or "")] if m}
    try:
        scores = {d: int(found[d]) for d in DIMS}
    except (KeyError, TypeError, ValueError):
        return None
    if not all(1 <= v <= 5 for v in scores.values()):
        return None
    scores["comments"] = str(found.get("comments", ""))
    return scores


_clients, _lock = {}, threading.Lock()


def client_for(vendor):
    with _lock:
        if vendor not in _clients:
            if vendor == "anthropic":
                import anthropic
                _clients[vendor] = anthropic.Anthropic(max_retries=6)
            elif vendor == "openai":
                from openai import OpenAI
                _clients[vendor] = OpenAI(max_retries=6)
            elif vendor == "google":
                from google import genai
                _clients[vendor] = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        return _clients[vendor]


def call_judge(cfg, system, shared, note):
    """One request. Returns the answer text, why it stopped and the token counts."""
    c = client_for(cfg["vendor"])
    if cfg["vendor"] == "anthropic":
        # The instrument and the transcript with its chart are the same for every note of a
        # conversation, so they are cached and only the note is new in each request.
        r = c.messages.create(
            model=cfg["model"], max_tokens=cfg["max_tokens"], output_config={"effort": cfg["effort"]},
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": [
                {"type": "text", "text": shared, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": note}]}])
        u = r.usage
        read, write = u.cache_read_input_tokens or 0, u.cache_creation_input_tokens or 0
        return dict(text="".join(b.text for b in r.content if b.type == "text"), stop=r.stop_reason,
                    model_returned=r.model, input_tokens=u.input_tokens + read + write, cached_tokens=read,
                    cache_write_tokens=write, output_tokens=u.output_tokens)
    if cfg["vendor"] == "openai":
        # Left to itself this API caches up to the end of the request, which no other note shares, and
        # it bills top-level instructions in full every time. So the instructions go in a developer
        # message and a breakpoint is set after them and after the transcript with its chart.
        mark = {"prompt_cache_breakpoint": {"mode": "explicit"}}
        r = c.responses.create(
            model=cfg["model"], reasoning={"effort": cfg["effort"]}, max_output_tokens=cfg["max_tokens"],
            prompt_cache_options={"mode": "explicit", "ttl": "30m"},
            input=[{"role": "developer", "content": [{"type": "input_text", "text": system, **mark}]},
                   {"role": "user", "content": [{"type": "input_text", "text": shared, **mark},
                                                {"type": "input_text", "text": note}]}])
        u = r.usage
        stop = r.status if r.status == "completed" else f"{r.status}:{getattr(r.incomplete_details, 'reason', '')}"
        return dict(text=r.output_text or "", stop=stop, model_returned=r.model, input_tokens=u.input_tokens,
                    cached_tokens=u.input_tokens_details.cached_tokens or 0,
                    cache_write_tokens=getattr(u.input_tokens_details, "cache_write_tokens", 0) or 0,
                    output_tokens=u.output_tokens)
    if cfg["vendor"] == "google":
        from google.genai import types
        r = c.models.generate_content(
            model=cfg["model"], contents=shared + note,
            config=types.GenerateContentConfig(
                system_instruction=system, max_output_tokens=cfg["max_tokens"],
                thinking_config=types.ThinkingConfig(thinking_level=cfg["effort"])))
        u = r.usage_metadata
        finish = r.candidates[0].finish_reason if r.candidates else None
        if finish is None and r.prompt_feedback is not None:
            finish = f"blocked:{r.prompt_feedback.block_reason}"
        return dict(text=r.text or "", stop=str(getattr(finish, "name", finish)),
                    model_returned=getattr(r, "model_version", None) or cfg["model"],
                    input_tokens=u.prompt_token_count or 0, cached_tokens=u.cached_content_token_count or 0,
                    cache_write_tokens=0,
                    output_tokens=(u.candidates_token_count or 0) + (u.thoughts_token_count or 0))
    raise ValueError(cfg["vendor"])


RATE_PAUSES = (30, 60, 120, 240, 240)  # seconds


def call_patiently(cfg, system, shared, note):
    """A request refused for its rate is sent again after a pause. A request refused for a spending
    cap or for used-up prepaid credits is not sent again: only the owner of the account can lift a
    cap or add credits."""
    for pause in RATE_PAUSES + (None,):
        try:
            return call_judge(cfg, system, shared, note)
        except Exception as e:
            msg = str(e)
            limited = "429" in msg or "RESOURCE_EXHAUSTED" in msg or "rate limit" in msg.lower()
            if pause is None or not limited or "spending cap" in msg or "credits are depleted" in msg:
                raise
            time.sleep(pause)


def rate(judge, cfg, system, item, pass_id):
    """Rate one note. A second request is made once if the first answer cannot be read."""
    rec = dict(judge=judge, pass_id=pass_id, conversation=item["conversation"], model=item["model"],
               judge_model=cfg["model"], effort=cfg["effort"], attempts=0, input_tokens=0, cached_tokens=0,
               cache_write_tokens=0, output_tokens=0)
    t0 = time.time()
    for _ in range(2):
        rec["attempts"] += 1
        try:
            out = call_patiently(cfg, system, item["shared"], item["note"])
        except Exception as e:  # recorded, and tried again on the next run
            rec.update(error=f"{type(e).__name__}: {str(e)[:300]}")
            break
        for k in ("input_tokens", "cached_tokens", "cache_write_tokens", "output_tokens"):
            rec[k] += out[k]
        rec.update(stop=out["stop"], model_returned=out["model_returned"], raw=out["text"])
        scores = parse_scores(out["text"])
        if scores:
            rec.update(scores)
            break
        if out["stop"] == "refusal":  # the judge declined; asking again would not change that
            break
    rec.update(seconds=round(time.time() - t0, 1), rated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    return rec


def write_tables(out_dir, raw_dir):
    """Rebuild the two tables from every raw file, so they always describe what is on disk."""
    import pandas as pd
    rows = []
    for f in sorted(os.listdir(raw_dir)):
        if f.startswith("raw_") and f.endswith(".jsonl"):
            last = {}
            for line in open(os.path.join(raw_dir, f), encoding="utf-8"):
                r = json.loads(line)
                last[(r["conversation"], r["model"])] = r  # a note tried again replaces its earlier line
            rows += last.values()
    if not rows:
        return
    df = pd.DataFrame(rows)
    for d in DIMS:
        if d not in df:
            df[d] = float("nan")
    df["scored"] = df[DIMS].notna().all(axis=1)
    keep = ["judge", "pass_id", "conversation", "model"] + DIMS + ["stop", "input_tokens", "cached_tokens",
                                                                 "output_tokens", "seconds"]
    df[df.scored][keep].sort_values(["judge", "pass_id", "model", "conversation"]).to_csv(
        f"{out_dir}/llm_judge_scores.csv", index=False)
    runs = []
    for (judge, pass_id), g in df.groupby(["judge", "pass_id"]):
        cfg = JUDGES.get(judge) or JUDGES.get(judge.rsplit("-", 1)[0], {})  # a judge at another setting: {judge}-{effort}
        p_in, p_cached, p_write, p_out = cfg.get("price", (0, 0, None, 0))
        fresh = g.input_tokens.sum() - g.cached_tokens.sum() - g.cache_write_tokens.sum()
        cost = (fresh * p_in + g.cached_tokens.sum() * p_cached +
                g.cache_write_tokens.sum() * (p_write if p_write is not None else p_in) +
                g.output_tokens.sum() * p_out) / 1e6
        runs.append(dict(judge=judge, pass_id=pass_id, vendor=cfg.get("vendor", ""), judge_model=g.judge_model.iloc[0],
                         reasoning_setting=g.effort.iloc[0], notes_scored=int(g.scored.sum()),
                         notes_without_score=int((~g.scored).sum()), input_tokens=int(g.input_tokens.sum()),
                         cached_input_tokens=int(g.cached_tokens.sum()),
                         cache_write_tokens=int(g.cache_write_tokens.sum()), output_tokens=int(g.output_tokens.sum()),
                         estimated_cost_usd=round(cost, 2), first_rated=g.rated_at.min(), last_rated=g.rated_at.max()))
    pd.DataFrame(runs).to_csv(f"{out_dir}/llm_judge_runs.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--judge", required=True, choices=sorted(JUDGES))
    ap.add_argument("--extra-models", nargs="*", default=[], help="summary folders of models the clinicians did not rate")
    ap.add_argument("--pass-id", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="rate the notes of the first N conversations only")
    ap.add_argument("--effort", default="", choices=["", "low", "medium", "high", "xhigh"],
                    help="reasoning setting in place of the judge's usual one; stored as the judge {judge}-{effort}")
    ap.add_argument("--screen", action="store_true",
                    help=f"rate only the {SCREEN_N} conversations on which the judges are compared")
    ap.add_argument("--workers", type=int, default=4, help="conversations rated at the same time")
    ap.add_argument("--dry", action="store_true", help="build the prompts and print their sizes; no model is called")
    a = ap.parse_args()
    repo = os.path.abspath(a.repo); R = f"{repo}/rag_models"
    out_dir = f"{R}/results/revision"; raw_dir = f"{out_dir}/llm_judge"
    cfg, label = dict(JUDGES[a.judge]), a.judge
    if a.effort and a.effort != cfg["effort"]:
        cfg["effort"], label = a.effort, f"{a.judge}-{a.effort}"
    system = "\n\n".join([ROLE, instrument(R), ANSWER])
    items = build_items(R, a.extra_models)
    convs = list(dict.fromkeys(i["conversation"] for i in items))
    screen = screening_set(R)
    if a.screen:
        items = [i for i in items if i["conversation"] in screen]
    if a.limit:
        convs = list(dict.fromkeys(i["conversation"] for i in items))
        items = [i for i in items if i["conversation"] in convs[:a.limit]]
    if a.dry:
        chars = [len(system) + len(i["shared"]) + len(i["note"]) for i in items]
        shared = [len(system) + len(i["shared"]) for i in items]
        print(f"{len(items)} notes in {len(set(i['conversation'] for i in items))} conversations")
        print(f"characters per request: mean {sum(chars) // len(chars):,}, largest {max(chars):,}; "
              f"shared by the notes of a conversation: {100 * sum(shared) / sum(chars):.0f}%")
        print(f"about {sum(chars) / 4e6:.2f} million input tokens for one pass, at four characters per token")
        print("\n--- instructions ---\n" + system[:600] + "\n[...]\n" + system[-420:])
        print("\n--- request, first note ---\n" + items[0]["shared"][:500] + "\n[...]\n" + items[0]["note"][-330:])
        return
    load_env(f"{R}/.env")
    if not os.environ.get(cfg["key"]):
        raise SystemExit(f"{cfg['key']} is not set. Put it in the environment or in rag_models/.env.")
    os.makedirs(raw_dir, exist_ok=True)
    with open(f"{out_dir}/llm_judge_screening_set.csv", "w") as f:
        f.write("conversation,specialty,set\n")
        f.writelines(f"{c},{c[:3]},{'screening' if c in screen else 'held out'}\n" for c in convs)
    raw_path = f"{raw_dir}/raw_{label}_pass{a.pass_id}.jsonl"
    done = set()
    if os.path.exists(raw_path):
        for line in open(raw_path, encoding="utf-8"):
            r = json.loads(line)
            if all(d in r for d in DIMS) or r.get("stop") == "refusal":
                done.add((r["conversation"], r["model"]))
    todo = [i for i in items if (i["conversation"], i["model"]) not in done]
    print(f"{label}, pass {a.pass_id}: {len(items)} notes, {len(done & {(i['conversation'], i['model']) for i in items})} "
          f"already rated, {len(todo)} to rate", flush=True)
    by_conv = {}
    for i in todo:
        by_conv.setdefault(i["conversation"], []).append(i)
    write_lock = threading.Lock()

    def run_conversation(conv_items):
        for item in conv_items:  # one after another, so that the cached transcript is reused
            rec = rate(label, cfg, system, item, a.pass_id)
            with write_lock:
                with open(raw_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                status = " ".join(str(rec[d]) for d in DIMS) if DIMS[0] in rec else f"NO SCORE ({rec.get('error') or rec.get('stop')})"
                print(f"{rec['conversation']} {rec['model']:14s} {status}  [{rec['output_tokens']} out, {rec['seconds']}s]", flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(run_conversation, by_conv.values()))
    write_tables(out_dir, raw_dir)
    print(f"saved {out_dir}/llm_judge_scores.csv and llm_judge_runs.csv")


if __name__ == "__main__":
    main()
