"""One chat call for the ELM runners, for the hosted models.

run_multi_trial.py, run_ablation_multi_trial.py and run_prompt_experiments_41.py
all send one user message per test case and read one answer. This module holds
the model ids and the request settings so that the three runners cannot drift
apart, and it returns the fields that show whether an answer was cut short.

Groq models: temperature 0.1 and at most 4,096 completion tokens, as in every
run of the benchmark. Groq has stopped serving qwen/qwen3-32b and
llama-3.3-70b-versatile. Their ids stay here because the stored files name them.

Qwen3.8 27B does not reason on Groq unless reasoning_effort is set, and Qwen3-32B
reasoned by default, so Qwen3.8 27B is run at "medium" (the level
coding_bench/adapters/api_groq_qwen38.py measured as usable).

Bedrock models (Kimi K3.1 Pro, Amazon Ergo 1.0) refuse the temperature field and
always reason, and the reasoning counts against the output limit. They are run
with no temperature and a limit of 32,768 tokens, the settings of
rag_models/models/run_fareez_round2_bedrock.py. Their five trials therefore
differ by the provider's own sampling and not by a set temperature. Amazon Ergo
does not return its reasoning text, so reasoning_chars is 0 for it and the
reasoning shows only in completion_tokens.
"""
import time

TEMPERATURE = 0.1
MAX_TOKENS = 4096

GROQ_MODELS = {
    "gpt-oss-20b": "openai/gpt-oss-20b",
    "gpt-oss-120b": "openai/gpt-oss-120b",
    "qwen3-32b": "qwen/qwen3-32b",
    "llama-3.3-70b": "llama-3.3-70b-versatile",
    "qwen3.8-27b": "qwen/qwen3.8-27b",
}
# Request fields beyond the shared ones.
GROQ_EXTRA = {"qwen3.8-27b": {"reasoning_effort": "medium"}}

BEDROCK_MODELS = {
    "kimi-k3.1-pro": "global.moonshotai.kimi-k3.1",
    "amazon-ergo": "us.amazon.ergo-1.0",
}
BEDROCK_MAX_TOKENS = 32768
BEDROCK_REGION = "us-east-1"
BEDROCK_DEADLINE_S = 900

MODELS = {**GROQ_MODELS, **BEDROCK_MODELS}
ATTEMPTS = 8


def provider(model_id):
    return "bedrock" if model_id in BEDROCK_MODELS else "groq"


def make_client(model_id):
    """A Groq client (needs GROQ_API_KEY) or a Bedrock runtime client (needs AWS credentials)."""
    if provider(model_id) == "bedrock":
        import boto3
        from botocore.config import Config
        return boto3.client("bedrock-runtime", region_name=BEDROCK_REGION,
                            config=Config(read_timeout=300, retries={"max_attempts": 1}))
    import os
    from groq import Groq
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise SystemExit("ERROR: GROQ_API_KEY not set")
    return Groq(api_key=key)


def _groq(client, model_id, prompt):
    resp = client.chat.completions.create(
        model=GROQ_MODELS[model_id], messages=[{"role": "user", "content": prompt}],
        temperature=TEMPERATURE, max_tokens=MAX_TOKENS, extra_body=GROQ_EXTRA.get(model_id) or None)
    choice = resp.choices[0]
    usage = getattr(resp, "usage", None)
    # A reasoning model can spend the whole limit before it answers, which leaves the content empty or None.
    return {"answer": (choice.message.content or "").strip(), "finish_reason": choice.finish_reason,
            "reasoning_chars": len(getattr(choice.message, "reasoning", None) or ""),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "prompt_tokens": getattr(usage, "prompt_tokens", None), "source": "groq"}


def _bedrock(client, model_id, prompt):
    """A streamed call. The plain converse call was seen to hang for over 15 minutes on a request
    that the streamed call answers in 33 s, so the answer is read from the stream, and a call
    that is still running after BEDROCK_DEADLINE_S is given up and tried again."""
    start = time.time()
    resp = client.converse_stream(modelId=BEDROCK_MODELS[model_id],
                                  messages=[{"role": "user", "content": [{"text": prompt}]}],
                                  inferenceConfig={"maxTokens": BEDROCK_MAX_TOKENS})
    answer, reasoning, stop, usage = [], 0, None, {}
    for event in resp["stream"]:
        if "contentBlockDelta" in event:
            delta = event["contentBlockDelta"]["delta"]
            if "text" in delta:
                answer.append(delta["text"])
            elif "reasoningContent" in delta:
                reasoning += len(delta["reasoningContent"].get("text", ""))
        elif "messageStop" in event:
            stop = event["messageStop"].get("stopReason")
        elif "metadata" in event:
            usage = event["metadata"].get("usage", {})
        if time.time() - start > BEDROCK_DEADLINE_S:
            raise TimeoutError(f"no complete answer after {BEDROCK_DEADLINE_S} s")
    if stop is None:
        raise RuntimeError("the stream ended without a stop reason")
    # Bedrock counts a cached prompt apart from inputTokens, so the three are added.
    prompt_tokens = sum(usage.get(k) or 0 for k in ("inputTokens", "cacheReadInputTokens", "cacheWriteInputTokens"))
    return {"answer": "".join(answer).strip(), "finish_reason": stop, "reasoning_chars": reasoning,
            "completion_tokens": usage.get("outputTokens"), "prompt_tokens": prompt_tokens, "source": "bedrock"}


def chat(client, model_id, prompt):
    """One answer as a dict: answer, finish_reason, reasoning_chars, completion_tokens, prompt_tokens, source.

    A failed call is tried again up to ATTEMPTS times with a growing pause (about six minutes
    in all), so that a per-minute rate limit is not scored as a wrong answer. The last error
    is raised, and the runners store it as a row with source "error".
    """
    call = _bedrock if provider(model_id) == "bedrock" else _groq
    for k in range(ATTEMPTS):
        try:
            return call(client, model_id, prompt)
        except Exception as e:  # noqa: BLE001  the caller records the error text
            if k == ATTEMPTS - 1:
                raise
            print(f"  retry {k + 1} after: {str(e)[:120]}", flush=True)
            time.sleep(min(90, 10 * 2 ** k))
