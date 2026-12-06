"""
ELM Validator using Multiple LLMs on Modal

Consolidated batch processing - each model loads once and processes all files.
"""

import modal
import json
import re
import time
from elm_simplifier import compare_format

app = modal.App("elm-validator")

# Shared image with ML dependencies
image = modal.Image.debian_slim().pip_install(
    "transformers", "torch", "accelerate", "sentencepiece", "bitsandbytes"
)

# Groq image for API-based inference (no GPU/volume needed)
groq_image = modal.Image.debian_slim().pip_install("groq>=0.4.0")

# Cache volume for model weights
volume = modal.Volume.from_name("elm-model-cache", create_if_missing=True)


# ============================================
# Model Configuration Registry
# ============================================

MODEL_CONFIGS = {
    "phi-3-mini": {
        "hf_name": "microsoft/Phi-3-mini-4k-instruct",
        "gpu": "T4",
        "timeout": 1800,
        "needs_hf_token": False,
        "provider": "huggingface",
    },
    "gemma-3-4b": {
        "hf_name": "google/gemma-3-4b-it",
        "gpu": "T4",
        "timeout": 1800,
        "needs_hf_token": True,
        "provider": "huggingface",
    },
    "medgemma-4b": {
        "hf_name": "google/medgemma-4b-it",
        "gpu": "T4",
        "timeout": 1800,
        "needs_hf_token": True,
        "provider": "huggingface",
    },
    "medgemma-1.5-4b": {
        "hf_name": "google/medgemma-1.5-4b-it",
        "gpu": "T4",
        "timeout": 1800,
        "needs_hf_token": True,
        "provider": "huggingface",
    },
    "gpt-oss-120b": {
        "hf_name": "openai/gpt-oss-120b",
        "gpu": None,  # API-based, no GPU needed
        "timeout": 1800,
        "needs_hf_token": False,
        "provider": "groq",
    },
    "gpt-oss-20b": {
        "hf_name": "openai/gpt-oss-20b",
        "gpu": None,
        "timeout": 1800,
        "needs_hf_token": False,
        "provider": "groq",
    },
    "llama-3.3-70b": {
        "hf_name": "llama-3.3-70b-versatile",
        "gpu": None,
        "timeout": 1800,
        "needs_hf_token": False,
        "provider": "groq",
    },
    "qwen3-32b": {
        "hf_name": "qwen/qwen3-32b",
        "gpu": None,
        "timeout": 1800,
        "needs_hf_token": False,
        "provider": "groq",
    },
}


# Token limits for different contexts
MAX_PROMPT_CHARS_LOCAL = 24000  # ~6k tokens for local models on T4
MAX_PROMPT_CHARS_GROQ = 6000    # ~1.5k tokens for Groq API (conservative)


def extract_embedded_errors(elm_json):
    """Extract errors from ELM annotations."""
    errors = []
    annotations = elm_json.get("library", {}).get("annotation", [])

    for ann in annotations:
        if ann.get("type") == "CqlToElmError" and ann.get("errorSeverity") == "error":
            msg = ann.get("message", "Unknown error")
            line = ann.get("startLine", "?")
            errors.append(f"{msg} (Line {line})")

    return errors


def truncate_elm_json(elm_json, max_chars):
    """
    Truncate ELM JSON to fit within token limits while preserving key structure.

    Strategy:
    1. Keep library identifier, usings, includes, parameters
    2. Keep statement names and types
    3. Truncate expression bodies if needed
    """
    library = elm_json.get("library", {})

    # Always keep these small sections
    truncated = {
        "library": {
            "identifier": library.get("identifier", {}),
            "schemaIdentifier": library.get("schemaIdentifier", {}),
            "usings": library.get("usings", {}),
            "includes": library.get("includes", {}),
            "parameters": library.get("parameters", {}),
            "codeSystems": library.get("codeSystems", {}),
            "valueSets": library.get("valueSets", {}),
            "codes": library.get("codes", {}),
        }
    }

    # Try to include statements, truncating if needed
    statements = library.get("statements", {})
    if statements:
        truncated_statements = {"def": []}
        truncated["library"]["statements"] = truncated_statements

        for defn in statements.get("def", []):
            # Create a summary of the definition
            summary = {
                "name": defn.get("name"),
                "context": defn.get("context"),
                "accessLevel": defn.get("accessLevel"),
            }

            # Check if we can include the full expression within the cumulative budget
            current_json = json.dumps(truncated, indent=2)
            full_defn_json = json.dumps(defn, indent=2)

            if len(current_json) + len(full_defn_json) < max_chars * 0.8:
                # Include full definition
                truncated_statements["def"].append(defn)
            else:
                # Include only summary with expression type
                expr = defn.get("expression", {})
                summary["expression_type"] = expr.get("type", "unknown")
                summary["_truncated"] = True
                truncated_statements["def"].append(summary)

    return truncated


def estimate_tokens(text):
    """Rough estimate of token count (4 chars per token average)."""
    return len(text) // 4


def simplify_elm_for_prompt(elm_json: dict) -> str:
    """
    Convert ELM JSON to a simplified, comparison-friendly format.

    This extracts key values (ages, intervals, value sets) that need to
    be compared against CPG requirements, making the task much easier
    for smaller language models.
    """
    library = elm_json.get("library", {})
    identifier = library.get("identifier", {})

    # Extract key values
    age_thresholds = []
    time_intervals = []
    value_sets = []

    # Extract value sets
    for vs in library.get("valueSets", {}).get("def", []):
        name = vs.get("name", "Unknown")
        vs_id = vs.get("id", "").split("/")[-1]
        value_sets.append(f"- {name}: {vs_id}")

    # Recursively find ages and quantities
    def extract_values(expr: dict, context: str = ""):
        if not isinstance(expr, dict):
            return

        expr_type = expr.get("type", "")

        # Age comparisons
        if expr_type in ("GreaterOrEqual", "Greater", "LessOrEqual", "Less", "Equal"):
            operands = expr.get("operand", [])
            if len(operands) >= 2:
                left = operands[0]
                right = operands[1]
                if left.get("type") == "CalculateAge":
                    precision = left.get("precision", "Year")
                    value = right.get("value", "?")
                    comp_map = {"GreaterOrEqual": ">=", "Greater": ">",
                               "LessOrEqual": "<=", "Less": "<", "Equal": "="}
                    comp = comp_map.get(expr_type, "?")
                    age_thresholds.append(f"- Age {comp} {value} {precision.lower()}s (in: {context})")

        # Quantity values
        if expr_type == "Quantity":
            value = expr.get("value", "?")
            unit = expr.get("unit", "")
            time_intervals.append(f"- {value} {unit} (in: {context})")

        # Recurse
        for key, val in expr.items():
            if isinstance(val, dict):
                extract_values(val, context)
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, dict):
                        extract_values(item, context)

    # Process all statements
    for stmt in library.get("statements", {}).get("def", []):
        name = stmt.get("name", "Unknown")
        expr = stmt.get("expression", {})
        extract_values(expr, context=name)
        for operand in stmt.get("operand", []):
            extract_values(operand, context=name)

    # Build output
    lines = []
    lines.append(f"## ELM Implementation: {identifier.get('id', 'Unknown')}")
    lines.append("")
    lines.append("### Key Values to Compare:")
    lines.append("")

    lines.append("**Age Thresholds:**")
    if age_thresholds:
        lines.extend(age_thresholds)
    else:
        lines.append("- None specified")
    lines.append("")

    lines.append("**Time Intervals (Lookback Periods):**")
    if time_intervals:
        lines.extend(time_intervals)
    else:
        lines.append("- None specified")
    lines.append("")

    lines.append("**Value Sets:**")
    if value_sets:
        lines.extend(value_sets)
    else:
        lines.append("- None specified")

    return "\n".join(lines)


RESPONSE_FORMAT_STANDARD = """## Response Format (use EXACTLY this format):
VALID: YES
ERRORS: None

OR if there are mismatches:
VALID: NO
ERRORS: [describe specific value mismatches between ELM and CPG]"""

RESPONSE_FORMAT_COT = """## Response Format:
First, list each numeric value from the ELM and its corresponding CPG requirement.
Then state whether each pair matches.
Finally, give your verdict:

REASONING: [your step-by-step comparison]
VALID: YES or NO
ERRORS: None, or list specific mismatches"""

RESPONSE_FORMAT_STRUCTURED = """## Response Format:
For each category below, check the ELM values against the CPG:

1. AGE THRESHOLDS: [list each, state match/mismatch]
2. TIME INTERVALS: [list each, state match/mismatch]
3. VALUE SETS: [list each, state match/mismatch]

Then provide your verdict:
VALID: YES or NO
ERRORS: None, or list specific mismatches"""

RESPONSE_FORMAT_MINIMAL = """Respond with:
VALID: YES or NO
ERRORS: None, or list issues"""

# Few-shot exemplars (compact, <300 tokens total)
FEW_SHOT_EXEMPLARS = """## Examples:

Example 1 (Valid):
ELM: Falls_Prevention_Screening — Age >= 65 years, lookback 1 year for falls risk assessment.
CPG: Adults 65+ should be screened annually for fall risk.
VALID: YES
ERRORS: None

Example 2 (Invalid):
ELM: Hypertension_Screening — Age >= 25 years, lookback 6 months for BP screening.
CPG: Adults 18+ should be screened every 12 months.
VALID: NO
ERRORS: Age threshold mismatch (ELM: 25, CPG: 18); time interval mismatch (ELM: 6 months, CPG: 12 months)

Now evaluate the following case:
"""

# Ablation modes:
#   full            - simplified ELM + CPG comparison (default)
#   no_cpg          - simplified ELM only, no CPG reference
#   no_simplify     - raw truncated ELM JSON + CPG comparison
#   no_cpg_no_simplify - raw truncated ELM JSON only
ABLATION_MODES = ("full", "no_cpg", "no_simplify", "no_cpg_no_simplify")

# Prompt modes:
#   standard   - direct comparison (default)
#   cot        - chain-of-thought reasoning before verdict
#   structured - checklist by value category
#   minimal    - bare minimum instructions
#   few-shot   - 2 exemplars (1 valid, 1 invalid) prepended
PROMPT_MODES = ("standard", "cot", "structured", "minimal", "few-shot")


def build_prompt(elm_json, library_name, cpg_content=None, max_chars=None,
                 ablation_mode="full", prompt_mode="standard"):
    """Build validation prompt for LLM.

    Args:
        ablation_mode: Which input components to include
            full (default) - simplified ELM + CPG
            no_cpg - simplified ELM, skip CPG even if available
            no_simplify - raw truncated JSON + CPG
            no_cpg_no_simplify - raw truncated JSON only
        prompt_mode: Which prompt template to use
            standard (default) - direct comparison
            cot - chain-of-thought reasoning
            structured - checklist by category
            minimal - bare minimum instructions
            few-shot - 2 exemplars prepended
    """
    # Select response format based on prompt_mode
    response_formats = {
        "standard": RESPONSE_FORMAT_STANDARD,
        "cot": RESPONSE_FORMAT_COT,
        "structured": RESPONSE_FORMAT_STRUCTURED,
        "minimal": RESPONSE_FORMAT_MINIMAL,
        "few-shot": RESPONSE_FORMAT_STANDARD,  # few-shot uses standard format
    }
    response_fmt = response_formats.get(prompt_mode, RESPONSE_FORMAT_STANDARD)

    # Few-shot prefix
    few_shot_prefix = FEW_SHOT_EXEMPLARS if prompt_mode == "few-shot" else ""

    # Select ELM representation based on ablation_mode
    use_simplified = ablation_mode in ("full", "no_cpg")
    use_cpg = ablation_mode in ("full", "no_simplify") and cpg_content

    if use_simplified:
        elm_text = compare_format(elm_json)
        elm_label = "ELM Implementation Summary"
    else:
        # Raw JSON (full ELM for no_simplify ablation modes).
        # Apply truncate_elm_json when max_chars is supplied so the raw JSON
        # path respects the caller's prompt budget. Without this, large ELM
        # files (e.g. USPSTFStatin at ~100 KB → 42K+ tokens) blow past any
        # downstream model's context window. Groq API callers always pass
        # MAX_PROMPT_CHARS_GROQ; local/Modal callers pass MAX_PROMPT_CHARS_LOCAL.
        # A conservative 0.8× buffer is applied inside truncate_elm_json to
        # leave room for the CPG text + task + response format suffix.
        if max_chars:
            truncated = truncate_elm_json(elm_json, max_chars=max_chars)
            elm_text = json.dumps(truncated, indent=2)
        else:
            elm_text = json.dumps({"library": elm_json.get("library", {})}, indent=2)
        elm_label = "ELM JSON"

    if use_cpg:
        task_text = ("Compare the ELM implementation against the CPG requirements.\n"
                     "Check that all numeric values (ages, time intervals) match EXACTLY.\n"
                     "Also verify that the logical structure (AND/OR/NOT operators, inclusion/exclusion criteria, "
                     "value set references) correctly implements the CPG decision logic.")
        if prompt_mode == "cot":
            task_text += ("\nThink step by step: list each numeric value, find its "
                          "CPG counterpart, and check if they match.")
        prompt = f"""{few_shot_prefix}You are validating a clinical decision support (CDS) implementation.

## Clinical Practice Guideline (CPG) Requirements:
{cpg_content}

## {elm_label}:
{elm_text}

## Task:
{task_text}

{response_fmt}
"""
    else:
        task_text = "Check if the values are clinically reasonable."
        if prompt_mode == "cot":
            task_text += " Think step by step about each value."
        prompt = f"""{few_shot_prefix}You are analyzing a clinical decision support implementation.

## {elm_label}:
{elm_text}

## Task:
{task_text}

{response_fmt}"""

    return prompt


# Tokens that some models leave in their output. MedGemma 1.5 writes "<unused95>"
# between its draft and its final answer.
_SPECIAL_TOKEN = re.compile(
    r'<unused\d+>|<\|[^|>]*\|>|</?s>|<(?:start|end)_of_turn>|<eos>|<pad>')
# A closed reasoning block, or one the token limit cut off before it closed.
# Reasoning text can contain "VALID:" lines that are not the answer.
_THINK_BLOCK = re.compile(r'<think>.*?(?:</think>|$)', re.S | re.I)
_VERDICT = re.compile(r'^VALID\s*:\s*(YES|NO|TRUE|FALSE)\b', re.I)
_LIST_MARKER = re.compile(r'^(?:[-*+\u2022]\s+|\d+[.)]\s+)+')
_BULLET_ITEM = re.compile(r'^(?:[-*+\u2022]\s+|\d+[.)]\s+)')
_NONE_LIKE = re.compile(
    r'^(?:none(?!\s+of\b)(?:\s+(?:found|detected|identified|demonstrated|observed|present)'
    r'|\s+(?:affecting|in)\b[^.;]*)?'
    r'|n/?a'
    r'|no\s+errors?(?:\s+(?:found|detected|identified|demonstrated))?'
    r'|no\s+warnings?(?:\s+(?:found|detected|identified|demonstrated))?)'
    r'\s*(?:[.;:,(\-\u2013\u2014]|$)',
    re.I)


def is_none_like(text):
    """True if a field says there is nothing to report ("None", "**None**", "None.", "N/A")."""
    t = text.strip().strip('*_`').strip()
    return t == '' or bool(_NONE_LIKE.match(t))


def parse_response(response):
    """Parse the model's structured answer.

    The verdict is the last "VALID: YES/NO" line. Markdown bold and special
    tokens are removed first, and a list marker in front of the verdict is
    ignored, so "**VALID:** NO", "- **VALID:** **NO**" and
    "None<unused95>VALID: YES" are read correctly. A "YES" with a listed error is still scored invalid, as
    before, and is marked with conflict=True. An "ERRORS: None" line ends the
    error list, so bullets of a later explanation are not read as errors. An answer with no verdict line
    gives valid=None and parse_ok=False. It is never read as valid.
    """
    text = _THINK_BLOCK.sub('\n', response or '')
    text = _SPECIAL_TOKEN.sub('\n', text)
    lines = [l.strip() for l in text.split('\n') if l.strip()]

    verdict = None
    errors = []
    warnings = []
    reasoning = []
    section = None

    for line in lines:
        # Header detection ignores Markdown emphasis and heading marks.
        plain = re.sub(r'^[#>\s]+', '', line).replace('**', '').replace('__', '').strip()
        upper = plain.upper()

        # The verdict may also sit behind a list marker ("- **VALID:** **NO**",
        # "2. VALID: YES"). Only the verdict is read that way: a draft often
        # lists "- ERRORS: ..." items that are not the final answer.
        m = _VERDICT.match(_LIST_MARKER.sub('', plain).strip())
        if m:
            verdict = m.group(1).upper() in ('YES', 'TRUE')
            section = None
        elif upper.startswith('ERRORS:'):
            content = plain.split(':', 1)[1].strip()
            # "ERRORS: None" closes the field and clears any draft errors captured
            # earlier in the response. Bullets further down belong to an explanation
            # the model added, not to the error list.
            if is_none_like(content):
                section = 'errors' if content == '' else None
                if content != '':
                    errors = []
            else:
                section = 'errors'
                errors.append(content)
        elif upper.startswith('WARNINGS:'):
            content = plain.split(':', 1)[1].strip()
            section = 'warnings' if content == '' or not is_none_like(content) else None
            if not is_none_like(content):
                warnings.append(content)
        elif upper.startswith('REASONING:'):
            section = 'reasoning'
            content = plain.split(':', 1)[1].strip()
            if content:
                reasoning.append(content)
        elif _BULLET_ITEM.match(line):
            item = _BULLET_ITEM.sub('', line).strip()
            if not is_none_like(item):
                if section == 'warnings':
                    warnings.append(item)
                elif section == 'errors':
                    errors.append(item)
                elif section == 'reasoning':
                    reasoning.append(item)
        elif section == 'reasoning':
            reasoning.append(line)

    parse_ok = verdict is not None
    result = {
        "valid": (verdict and len(errors) == 0) if parse_ok else None,
        "errors": errors,
        "warnings": warnings,
        "parse_ok": parse_ok,
        "conflict": bool(verdict and errors),
    }
    if reasoning:
        result["reasoning"] = " ".join(reasoning)
    return result


def run_single_inference(elm_json, library_name, cpg_content, model, tokenizer, model_id, model_name,
                         max_chars=None, ablation_mode="full", prompt_mode="standard"):
    """Run inference for a single ELM file using pre-loaded model."""
    import torch

    start_time = time.time()

    # Check for embedded CQL-to-ELM errors
    embedded_errors = extract_embedded_errors(elm_json)
    if embedded_errors:
        return {
            "valid": False,
            "errors": embedded_errors,
            "warnings": [],
            "source": "embedded",
            "model": model_id,
            "model_name": model_name,
            "library_name": library_name,
            "time_seconds": time.time() - start_time
        }

    # Build validation prompt with optional truncation
    prompt = build_prompt(elm_json, library_name, cpg_content, max_chars=max_chars,
                          ablation_mode=ablation_mode, prompt_mode=prompt_mode)

    if cpg_content:
        print(f"  Validating {library_name} against CPG...")

    # Generate response with OOM handling
    inference_start = time.time()

    try:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(model.device)

        # Gemma models have numerical stability issues with low-temperature sampling
        is_gemma = "gemma" in model_name.lower()

        if is_gemma:
            outputs = model.generate(
                **inputs,
                max_new_tokens=500,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
        else:
            outputs = model.generate(
                **inputs,
                max_new_tokens=500,
                temperature=0.1,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )

        response_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = response_text[len(prompt):].strip()

    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if "out of memory" in str(e).lower() or "CUDA" in str(e):
            # Clear CUDA cache and try with truncated input
            torch.cuda.empty_cache()
            print(f"  OOM error, retrying with truncated input...")

            # Retry with more aggressive truncation
            truncated_prompt = build_prompt(elm_json, library_name, cpg_content, max_chars=MAX_PROMPT_CHARS_LOCAL // 2,
                                            ablation_mode=ablation_mode, prompt_mode=prompt_mode)
            try:
                inputs = tokenizer(truncated_prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)

                if "gemma" in model_name.lower():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=300,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id
                    )
                else:
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=300,
                        temperature=0.1,
                        do_sample=True,
                        pad_token_id=tokenizer.eos_token_id
                    )

                response_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                answer = response_text[len(truncated_prompt):].strip()

            except Exception as retry_error:
                print(f"  Retry failed: {retry_error}")
                return {
                    "valid": None,
                    "errors": [f"GPU memory error (file too large for model): {str(e)[:100]}"],
                    "warnings": ["Consider using a smaller ELM file or API-based model"],
                    "source": "error",
                    "model": model_id,
                    "model_name": model_name,
                    "library_name": library_name,
                    "has_cpg": cpg_content is not None,
                    "time_seconds": time.time() - start_time,
                    "inference_time_seconds": 0
                }
        else:
            raise

    inference_time = time.time() - inference_start

    # Parse response
    result = parse_response(answer)
    total_time = time.time() - start_time

    result.update({
        "source": "llm",
        "model": model_id,
        "model_name": model_name,
        "library_name": library_name,
        "has_cpg": cpg_content is not None,
        "time_seconds": total_time,
        "inference_time_seconds": inference_time,
        "raw_response": answer[:500]
    })

    print(f"  {library_name}: valid={result['valid']} in {total_time:.2f}s")

    return result


def run_batch_validation(items: list, model_name: str, model_id: str, use_4bit: bool = False) -> list:
    """
    Validate multiple ELM files with a single model load.

    Args:
        items: List of dicts with keys: elm_json, library_name, cpg_content, file_name
        model_name: HuggingFace model name
        model_id: Short model identifier
        use_4bit: Use 4-bit quantization for large models (8B+)

    Returns:
        List of validation results
    """
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

    if not items:
        return []

    # Load model once
    print(f"Loading {model_name} for batch of {len(items)} files...")
    load_start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir="/cache")

    if use_4bit:
        # 4-bit quantization for large models (8B+) to fit on T4
        print("  Using 4-bit quantization...")
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map="auto",
            cache_dir="/cache"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            cache_dir="/cache"
        )

    load_time = time.time() - load_start
    print(f"Model loaded in {load_time:.2f}s")

    # Process all items with the loaded model
    results = []
    for i, item in enumerate(items, 1):
        print(f"[{i}/{len(items)}] Processing {item.get('file_name', 'unknown')}...")

        result = run_single_inference(
            elm_json=item.get("elm_json"),
            library_name=item.get("library_name", "Unknown"),
            cpg_content=item.get("cpg_content"),
            model=model,
            tokenizer=tokenizer,
            model_id=model_id,
            model_name=model_name,
            ablation_mode=item.get("ablation_mode", "full"),
            prompt_mode=item.get("prompt_mode", "standard"),
        )
        result["file_name"] = item.get("file_name")
        result["load_time_seconds"] = load_time if i == 1 else 0
        results.append(result)

    total_inference_time = sum(r.get("inference_time_seconds", 0) for r in results)
    print(f"\nBatch complete: {len(results)} files in {load_time + total_inference_time:.2f}s "
          f"(load: {load_time:.2f}s, inference: {total_inference_time:.2f}s)")

    return results


def run_batch_groq_validation(items: list, model_name: str, model_id: str) -> list:
    """Groq API-based batch validation - no model loading needed."""
    from groq import Groq

    if not items:
        return []

    print(f"Running batch validation with {model_name} via Groq API for {len(items)} files...")

    client = Groq()

    results = []
    for i, item in enumerate(items, 1):
        print(f"[{i}/{len(items)}] Processing {item.get('file_name', 'unknown')}...")

        start_time = time.time()

        elm_json = item.get("elm_json")
        library_name = item.get("library_name", "Unknown")
        cpg_content = item.get("cpg_content")

        embedded_errors = extract_embedded_errors(elm_json)
        if embedded_errors:
            result = {
                "valid": False,
                "errors": embedded_errors,
                "warnings": [],
                "source": "embedded",
                "model": model_id,
                "model_name": model_name,
                "library_name": library_name,
                "file_name": item.get("file_name"),
                "time_seconds": time.time() - start_time,
                "load_time_seconds": 0
            }
            results.append(result)
            continue

        # Use truncation for Groq API (strict token limits)
        ablation_mode = item.get("ablation_mode", "full")
        prompt_mode = item.get("prompt_mode", "standard")
        prompt = build_prompt(elm_json, library_name, cpg_content, max_chars=MAX_PROMPT_CHARS_GROQ,
                              ablation_mode=ablation_mode, prompt_mode=prompt_mode)

        inference_start = time.time()
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=4096,
            )
            answer = response.choices[0].message.content.strip()

        except Exception as e:
            error_str = str(e)
            # Check if it's a token limit error and retry with more truncation
            if "413" in error_str or "too large" in error_str.lower() or "token" in error_str.lower():
                print(f"  Token limit exceeded, retrying with more truncation...")
                try:
                    # Retry with even more aggressive truncation
                    truncated_prompt = build_prompt(elm_json, library_name, cpg_content, max_chars=MAX_PROMPT_CHARS_GROQ // 2,
                                                    ablation_mode=ablation_mode, prompt_mode=prompt_mode)
                    response = client.chat.completions.create(
                        model=model_name,
                        messages=[{"role": "user", "content": truncated_prompt}],
                        temperature=0.1,
                        max_tokens=300,
                    )
                    answer = response.choices[0].message.content.strip()
                except Exception as retry_error:
                    print(f"  Retry failed: {retry_error}")
                    result = {
                        "valid": None,
                        "errors": [f"ELM file too large for {model_name} API limits"],
                        "warnings": ["Consider using a local model for large ELM files"],
                        "source": "error",
                        "model": model_id,
                        "model_name": model_name,
                        "library_name": library_name,
                        "file_name": item.get("file_name"),
                        "time_seconds": time.time() - start_time,
                        "load_time_seconds": 0
                    }
                    results.append(result)
                    continue
            else:
                print(f"  Groq API error: {e}")
                result = {
                    "valid": None,
                    "errors": [f"Groq API error: {error_str[:200]}"],
                    "warnings": [],
                    "source": "error",
                    "model": model_id,
                    "model_name": model_name,
                    "library_name": library_name,
                    "file_name": item.get("file_name"),
                    "time_seconds": time.time() - start_time,
                    "load_time_seconds": 0
                }
                results.append(result)
                continue

        inference_time = time.time() - inference_start

        result = parse_response(answer)
        result.update({
            "source": "groq",
            "model": model_id,
            "model_name": model_name,
            "library_name": library_name,
            "file_name": item.get("file_name"),
            "has_cpg": cpg_content is not None,
            "time_seconds": time.time() - start_time,
            "inference_time_seconds": inference_time,
            "load_time_seconds": 0,
            "raw_response": answer[:500]
        })

        results.append(result)

    total_time = sum(r.get("time_seconds", 0) for r in results)
    print(f"\nBatch complete: {len(results)} files in {total_time:.2f}s (API calls only)")

    return results


# ============================================
# Modal Functions - One per model for proper caching
# ============================================

@app.function(
    image=image,
    gpu="T4",
    timeout=1800,
    volumes={"/cache": volume}
)
def validate_phi3(items: list) -> list:
    """Batch validate with Phi-3 Mini."""
    return run_batch_validation(items, "microsoft/Phi-3-mini-4k-instruct", "phi-3-mini")


@app.function(
    image=image,
    gpu="T4",
    timeout=1800,
    volumes={"/cache": volume},
    secrets=[modal.Secret.from_name("huggingface")]
)
def validate_gemma(items: list) -> list:
    """Batch validate with Gemma 3 4B."""
    import os
    os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN", "")
    return run_batch_validation(items, "google/gemma-3-4b-it", "gemma-3-4b")


@app.function(
    image=image,
    gpu="T4",
    timeout=1800,
    volumes={"/cache": volume},
    secrets=[modal.Secret.from_name("huggingface")]
)
def validate_medgemma(items: list) -> list:
    """Batch validate with MedGemma 4B."""
    import os
    os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN", "")
    return run_batch_validation(items, "google/medgemma-4b-it", "medgemma-4b")


@app.function(
    image=image,
    gpu="T4",
    timeout=1800,
    volumes={"/cache": volume},
    secrets=[modal.Secret.from_name("huggingface")]
)
def validate_medgemma_1_5(items: list) -> list:
    """Batch validate with MedGemma 1.5 4B."""
    import os
    os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN", "")
    return run_batch_validation(items, "google/medgemma-1.5-4b-it", "medgemma-1.5-4b")


@app.function(
    image=groq_image,
    timeout=1800,
    secrets=[modal.Secret.from_name("groq-api-key")]
)
def validate_gpt_oss_120b(items: list) -> list:
    """Batch validate with GPT OSS 120B via Groq API."""
    return run_batch_groq_validation(items, "openai/gpt-oss-120b", "gpt-oss-120b")


@app.function(
    image=groq_image,
    timeout=1800,
    secrets=[modal.Secret.from_name("groq-api-key")]
)
def validate_gpt_oss_20b(items: list) -> list:
    """Batch validate with GPT OSS 20B via Groq API."""
    return run_batch_groq_validation(items, "openai/gpt-oss-20b", "gpt-oss-20b")


@app.function(
    image=groq_image,
    timeout=1800,
    secrets=[modal.Secret.from_name("groq-api-key")]
)
def validate_llama_3_3_70b(items: list) -> list:
    """Batch validate with Llama 3.3 70B via Groq API."""
    return run_batch_groq_validation(items, "llama-3.3-70b-versatile", "llama-3.3-70b")


@app.function(
    image=groq_image,
    timeout=1800,
    secrets=[modal.Secret.from_name("groq-api-key")]
)
def validate_qwen3_32b(items: list) -> list:
    """Batch validate with Qwen 3 32B via Groq API."""
    return run_batch_groq_validation(items, "qwen/qwen3-32b", "qwen3-32b")


# Single unified registry
MODEL_FUNCTIONS = {
    "phi-3-mini": validate_phi3,
    "gemma-3-4b": validate_gemma,
    "medgemma-4b": validate_medgemma,
    "medgemma-1.5-4b": validate_medgemma_1_5,
    "gpt-oss-120b": validate_gpt_oss_120b,
    "gpt-oss-20b": validate_gpt_oss_20b,
    "llama-3.3-70b": validate_llama_3_3_70b,
    "qwen3-32b": validate_qwen3_32b,
}


def get_validator(model_id: str):
    """Get the validation function for a model."""
    if model_id not in MODEL_FUNCTIONS:
        raise ValueError(f"Unknown model: {model_id}. Available: {list(MODEL_FUNCTIONS.keys())}")
    return MODEL_FUNCTIONS[model_id]


def get_model_config(model_id: str) -> dict:
    """Get configuration for a model."""
    if model_id not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model: {model_id}. Available: {list(MODEL_CONFIGS.keys())}")
    return MODEL_CONFIGS[model_id]


@app.local_entrypoint()
def main(
    elm_file: str = None,
    model: str = "phi-3-mini",
    cpg_file: str = None,
    all_models: bool = False
):
    """
    CLI entrypoint for validation.

    Usage:
        modal run modal_app.py --elm-file path/to/elm.json
        modal run modal_app.py --elm-file path/to/elm.json --model phi-3-mini
        modal run modal_app.py --elm-file path/to/elm.json --cpg-file path/to/cpg.md
        modal run modal_app.py --elm-file path/to/elm.json --all-models
    """
    from pathlib import Path

    if not elm_file:
        print("Usage: modal run modal_app.py --elm-file <path>")
        print("\nAvailable models:")
        for model_id in MODEL_FUNCTIONS.keys():
            print(f"  {model_id}")
        return

    elm_path = Path(elm_file)
    if not elm_path.exists():
        print(f"Error: File not found: {elm_file}")
        return

    with open(elm_path, 'r') as f:
        elm_json = json.load(f)

    library_name = elm_json.get("library", {}).get("identifier", {}).get("id", elm_path.stem)

    # Load CPG if provided
    cpg_content = None
    if cpg_file:
        cpg_path = Path(cpg_file)
        if cpg_path.exists():
            with open(cpg_path, 'r') as f:
                cpg_content = f.read()
            print(f"Loaded CPG: {cpg_file}")

    # Create batch item (single file)
    items = [{
        "elm_json": elm_json,
        "library_name": library_name,
        "cpg_content": cpg_content,
        "file_name": elm_path.name
    }]

    models_to_run = list(MODEL_FUNCTIONS.keys()) if all_models else [model]

    print(f"\n{'='*70}")
    print(f"ELM Validation: {library_name}")
    if cpg_content:
        print(f"CPG: {cpg_file}")
    print(f"{'='*70}\n")

    all_results = []
    for model_id in models_to_run:
        print(f"\nValidating with {model_id}...")
        validator = get_validator(model_id)
        results = validator.remote(items)

        for result in results:
            all_results.append(result)
            status = "VALID" if result.get("valid") else "INVALID"
            print(f"  Result: {status}")
            print(f"  Time: {result['time_seconds']:.2f}s")
            if result["errors"]:
                print(f"  Errors: {result['errors']}")
            if result["warnings"]:
                print(f"  Warnings: {result['warnings']}")

    if all_models:
        print(f"\n{'='*70}")
        print("Summary")
        print(f"{'='*70}")
        print(f"{'Model':<20} {'Status':<10} {'Time (s)':<10}")
        print("-" * 40)
        for r in sorted(all_results, key=lambda x: x['time_seconds']):
            status = "VALID" if r["valid"] else "INVALID"
            print(f"{r['model']:<20} {status:<10} {r['time_seconds']:<10.2f}")