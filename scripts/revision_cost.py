"""
Cost model: marginal compute cost per encounter and self-hosted total cost of ownership.

Part A. Marginal compute cost per encounter for the evaluated cloud configuration:
        ASR GPU seconds x Modal per-second GPU price, plus Groq input and output token prices x mean
        tokens from the generation logs of the 40 Fareez conversations.
Part B. Total cost of ownership per encounter for a self-hosted deployment:
        (GPU server capital / amortization years + power + hosting + IT staff FTE x salary)
        / annual encounters, at three volumes, with a low and high sensitivity case.

Every input is a named parameter below. The measured inputs are read from files in the repo.
The list prices were read from the vendor pages on PRICE_DATE. The Part B inputs are assumptions,
not measurements; replace them with local values.

Run: python scripts/revision_cost.py --repo .
Output: rag_models/results/revision/cost_model.csv (printed too).
"""
import argparse
import pandas as pd

# ----------------------------------------------------------------------------------------------
# List prices (US$), retrieved PRICE_DATE
# ----------------------------------------------------------------------------------------------
PRICE_DATE = "2026-11-26"
MODAL_URL = "https://modal.com/pricing"
GROQ_URL = "https://console.groq.com/docs/models"
MODAL_GPU_PER_S = {"A10": 0.000306, "L40S": 0.000542, "A100-40GB": 0.000583, "A100-80GB": 0.000694}
GROQ_PER_M_TOKENS = {  # (input, output)
    "gpt-oss-20b": (0.075, 0.30),
    "gpt-oss-120b": (0.15, 0.60),
}
# Not priced: llama-3.3-70b-versatile (the Fareez condition extractor) shows "Contact Sales" on
# PRICE_DATE, and qwen/qwen3-32b is no longer listed. Condition extraction is therefore priced
# with gpt-oss-20b, which is what the deployed app uses.

# ----------------------------------------------------------------------------------------------
# Part A assumptions
# ----------------------------------------------------------------------------------------------
# compute_s per file on a local RTX 6000 Ada, one process per GPU, with the token limit scaled to the
# recording (timing pass of 2026-12-06). The compute_s column of fareez-voxtral-mini.csv is not used:
# those transcripts were made with two processes on each GPU.
ASR_LOG = "openemr_whisper_wer/results/voxtral-mini-timing.csv"
ASR_LOG_GPU = "L40S"                                              # Modal GPU whose price the logged seconds are charged at
ASR_LOG_MODEL = "Voxtral Mini 3B"
# The deployed service runs Parakeet TDT 1.1B on a Modal A10G. Per-file processing time was
# measured on the same local RTX 6000 Ada (one process per GPU, rel_pos_local_attn [256, 256],
# 270 valid Fareez files) in fareez-parakeet.csv; A10 pricing below applies the Modal A10 rate
# to those RTX 6000 Ada seconds (L40S matches the 48 GB Ada hardware class directly).
PARAKEET_LOG = "openemr_whisper_wer/results/fareez-parakeet.csv"
PARAKEET_06B_LOG = "openemr_whisper_wer/results/fareez-parakeet-tdt-06b-v2.csv"
DEPLOYED_ASR_GPU = "A10"
# Deployed Modal transcription service scaledown window (smart-ambient-listening/transcription-service/modal_asr.py)
DEPLOYED_SCALEDOWN_S = 120
CORRUPT_FAREEZ = {"RES0002", "RES0054"}
# Condition extraction call: first 2,000 characters of the transcript plus a short instruction,
# at most 20 output tokens (deployed app settings). About 4 characters per token.
EXTRACT_INPUT_TOKENS = 2000 / 4 + 100
EXTRACT_OUTPUT_TOKENS = 20

# ----------------------------------------------------------------------------------------------
# Part B assumptions (base, low, high). Assumptions, not measurements.
# ----------------------------------------------------------------------------------------------
TCO = dict(
    gpu_server_capital=dict(base=25000, low=12000, high=45000,
                            note="one server with one 48 GB GPU (L40S class), enough for ASR plus a 20B LLM"),
    amortization_years=dict(base=4, low=5, high=3, note="straight line, no residual value"),
    power_kw=dict(base=0.6, low=0.4, high=0.9, note="average draw, always on"),
    electricity_per_kwh=dict(base=0.13, low=0.10, high=0.18, note="US commercial rate"),
    pue=dict(base=1.5, low=1.3, high=1.8, note="cooling and distribution overhead"),
    hosting_per_year=dict(base=3000, low=1500, high=6000, note="rack space, network, backup"),
    it_staff_fte=dict(base=0.10, low=0.05, high=0.25, note="administration, updates, monitoring"),
    it_staff_salary=dict(base=120000, low=100000, high=150000, note="salary plus benefits"),
)
VOLUMES = [5000, 20000, 50000]


def tco_per_year(case):
    v = {k: d[case] for k, d in TCO.items()}
    capital = v["gpu_server_capital"] / v["amortization_years"]
    power = v["power_kw"] * 8760 * v["electricity_per_kwh"] * v["pue"]
    staff = v["it_staff_fte"] * v["it_staff_salary"]
    return dict(capital=capital, power=power, hosting=v["hosting_per_year"], staff=staff,
                total=capital + power + v["hosting_per_year"] + staff)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repo", default="."); a = ap.parse_args()
    repo = a.repo.rstrip("/"); R = f"{repo}/rag_models"

    asr = pd.read_csv(f"{repo}/{ASR_LOG}")
    asr = asr[(asr.dataset == "fareez") & (~asr.name.isin(CORRUPT_FAREEZ))]
    gpu_s = asr.compute_s.mean(); audio_s = asr.duration_s.mean()
    pk = pd.read_csv(f"{repo}/{PARAKEET_LOG}")
    pk = pk[(~pk.name.isin(CORRUPT_FAREEZ)) & (pk.compute_s.notna())]
    pk_s = pk.compute_s.mean()
    pk06 = pd.read_csv(f"{repo}/{PARAKEET_06B_LOG}")
    pk06 = pk06[(~pk06.name.isin(CORRUPT_FAREEZ)) & (pk06.compute_s.notna())]
    pk06_s = pk06.compute_s.mean()
    tok = {}
    for m in GROQ_PER_M_TOKENS:
        d = pd.read_csv(f"{R}/results/fareez/evaluation_results_{m}.csv"); d = d[d.patient_name != "AVERAGE"]
        tok[m] = (d.input_tokens.mean(), d.output_tokens.mean(), len(d))

    print("=" * 100); print("PROVENANCE"); print("=" * 100)
    print(f"Prices retrieved {PRICE_DATE}. Modal: {MODAL_URL}. Groq: {GROQ_URL}.")
    print(f"Modal GPU, US$ per second: {MODAL_GPU_PER_S}")
    print(f"Groq, US$ per million tokens (input, output): {GROQ_PER_M_TOKENS}")
    print(f"Audio duration per encounter: {audio_s:.0f} s ({audio_s/60:.1f} min), mean of {len(asr)} valid Fareez recordings "
          f"({asr.duration_s.sum()/3600:.1f} h in total, excluding RES0002/RES0054), from {ASR_LOG}")
    print(f"ASR GPU seconds per encounter (Voxtral Mini 3B): {gpu_s:.1f} s (median {asr.compute_s.median():.1f}, max {asr.compute_s.max():.1f}), "
          f"local RTX 6000 Ada, priced at the Modal {ASR_LOG_GPU} rate, {len(asr)} files, from {ASR_LOG}.")
    print(f"ASR GPU seconds per encounter (Parakeet TDT 1.1B): {pk_s:.2f} s (median {pk.compute_s.median():.2f}, max {pk.compute_s.max():.2f}), "
          f"local RTX 6000 Ada (rel_pos_local_attn [256, 256]), {len(pk)} files, from {PARAKEET_LOG}. "
          f"(Parakeet TDT 0.6B v2 on same GPU: {pk06_s:.2f} s mean, median {pk06.compute_s.median():.2f}, max {pk06.compute_s.max():.2f}.)")
    print(f"Processing time only for base rows; isolated-encounter sensitivity rows below add Modal's {DEPLOYED_SCALEDOWN_S}s scaledown idle window.")
    for m, (i, o, n) in tok.items():
        print(f"Generation tokens, {m}: input {i:.0f}, visible output {o:.0f} (mean of {n} Fareez conversations; "
              f"tiktoken estimate on message.content only — excludes Groq-billed reasoning_effort='medium' tokens)")
    print(f"Condition extraction: {EXTRACT_INPUT_TOKENS:.0f} input and {EXTRACT_OUTPUT_TOKENS} output tokens (assumed from the deployed settings)")

    rows = []
    def llm_cost(m):
        pi, po = GROQ_PER_M_TOKENS[m]; i, o, _ = tok[m]
        gen = (i * pi + o * po) / 1e6
        e_in, e_out = GROQ_PER_M_TOKENS["gpt-oss-20b"]
        ext = (EXTRACT_INPUT_TOKENS * e_in + EXTRACT_OUTPUT_TOKENS * e_out) / 1e6
        return gen, ext
    scenarios = [
        ("Logged ASR run: Voxtral Mini 3B at the L40S price; gpt-oss-20b", ASR_LOG_GPU, "gpt-oss-20b", gpu_s, 0.0, "Voxtral RTX 6000 Ada"),
        ("Logged ASR run: Voxtral Mini 3B at the L40S price; gpt-oss-120b", ASR_LOG_GPU, "gpt-oss-120b", gpu_s, 0.0, "Voxtral RTX 6000 Ada"),
        ("Deployed ASR model (measured): Parakeet TDT 1.1B at L40S price; gpt-oss-20b", ASR_LOG_GPU, "gpt-oss-20b", pk_s, 0.0, "Parakeet 1.1B RTX 6000 Ada"),
        ("Deployed ASR model (measured): Parakeet TDT 1.1B at A10 price; gpt-oss-20b", DEPLOYED_ASR_GPU, "gpt-oss-20b", pk_s, 0.0, "Parakeet 1.1B RTX 6000 Ada timing"),
        (f"Deployed ASR model (isolated + {DEPLOYED_SCALEDOWN_S}s Modal idle): Parakeet 1.1B A10; gpt-oss-20b",
         DEPLOYED_ASR_GPU, "gpt-oss-20b", pk_s, float(DEPLOYED_SCALEDOWN_S), "Parakeet 1.1B RTX 6000 Ada timing"),
        (f"Voxtral stand-in (isolated + {DEPLOYED_SCALEDOWN_S}s Modal idle): A10 at Voxtral GPU s; gpt-oss-20b",
         DEPLOYED_ASR_GPU, "gpt-oss-20b", gpu_s, float(DEPLOYED_SCALEDOWN_S), "Voxtral RTX 6000 Ada timing"),
    ]
    for name, gpu, m, compute_s, idle_s, timing_src in scenarios:
        bill_s = compute_s + idle_s
        c_asr = bill_s * MODAL_GPU_PER_S[gpu]; gen, ext = llm_cost(m)
        idle_note = f" ({compute_s:.2f}s compute + {idle_s:.0f}s scaledown idle, {timing_src})" if idle_s else f" (compute only, {timing_src})"
        rows.append(dict(part="A. Marginal compute cost per encounter", item=name,
                         asr_usd=round(c_asr, 4), llm_generation_usd=round(gen, 4), llm_extraction_usd=round(ext, 5),
                         total_usd=round(c_asr + gen + ext, 4),
                         basis=f"{bill_s:.2f} GPU s{idle_note} x ${MODAL_GPU_PER_S[gpu]}/s; {tok[m][0]:.0f} in x ${GROQ_PER_M_TOKENS[m][0]}/M + "
                               f"{tok[m][1]:.0f} visible out x ${GROQ_PER_M_TOKENS[m][1]}/M (excludes reasoning tokens); prices {PRICE_DATE}"))

    print("\n" + "=" * 100); print("TOTAL COST OF OWNERSHIP, SELF-HOSTED (all inputs are assumptions)"); print("=" * 100)
    for k, d in TCO.items():
        print(f"  {k:22s} base {d['base']:>9,}  low {d['low']:>9,}  high {d['high']:>9,}   {d['note']}")
    yr = {c: tco_per_year(c) for c in ("base", "low", "high")}
    for c in ("base", "low", "high"):
        y = yr[c]
        rows.append(dict(part="B. Self-hosted annual cost", item=f"{c} case", capital_usd=round(y["capital"]), power_usd=round(y["power"]),
                         hosting_usd=round(y["hosting"]), staff_usd=round(y["staff"]), total_usd=round(y["total"]),
                         basis="; ".join(f"{k}={d[c]}" for k, d in TCO.items())))
    for n in VOLUMES:
        rows.append(dict(part="B. Self-hosted cost per encounter", item=f"{n:,} encounters per year",
                         total_usd=round(yr["base"]["total"] / n, 2), low_usd=round(yr["low"]["total"] / n, 2),
                         high_usd=round(yr["high"]["total"] / n, 2),
                         staff_share_pct=round(100 * yr["base"]["staff"] / yr["base"]["total"]),
                         basis=f"base annual total ${yr['base']['total']:,.0f} / {n:,}; excludes clinician editing time, integration, and compliance work"))
    out = pd.DataFrame(rows)
    cols = ["part", "item", "asr_usd", "llm_generation_usd", "llm_extraction_usd", "capital_usd", "power_usd", "hosting_usd",
            "staff_usd", "total_usd", "low_usd", "high_usd", "staff_share_pct", "basis"]
    out = out[cols]
    path = f"{R}/results/revision/cost_model.csv"; out.to_csv(path, index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    print("\n" + out.drop(columns="basis").to_string(index=False, na_rep=""))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
