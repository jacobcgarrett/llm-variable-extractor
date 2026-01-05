#!/usr/bin/env python3
"""
LLM-based multi-pass variable extraction from freeform text, with features geared toward efficiently turning sets of text samples into coded datasets.

Efficiently extract structured data from unstructured text using:
- Multiple configurable extraction passes
- Prompt caching for cost reduction (Anthropic)
- Parallel processing with thread-safe execution
- Automatic retries and error handling
- Support for OpenAI and Anthropic APIs
- Chunked processing with optional checkpoints

Configure your extraction passes and settings in the CONFIGURATION section below.
"""

import os
import re
import sys
import json
import time
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

# ========================== CONFIGURATION ========================== #

# API Configuration
API_PROVIDER = "openai"  # "openai" or "anthropic"
OPENAI_MODEL = "gpt-4o"
ANTHROPIC_MODEL = "claude-sonnet-4-20250514"

# File paths
INPUT_CSV = "input.csv"
OUTPUT_CSV = "output_coded.csv"
TEXT_COLUMN = "text"  # Column containing text to analyze

# Processing configuration
THREADS = 12  # Parallel workers
CHUNK_SIZE = 50  # Save progress every N records
SAVE_CHECKPOINTS = True
RANDOM_SEED = 42

# Sampling (optional - set to None to process all rows)
LIMIT = None  # Process only first N rows (None = all)
OFFSET = 0  # Skip first N rows

# Debug settings
DEBUG = True
DEBUG_LOG = "llm_failures.log"
DEBUG_MAX_PROMPT_CHARS = 1200

# ========================== PASS DEFINITIONS ========================== #
# Define your extraction passes here. Each pass should have:
# - name: identifier for this pass
# - prompt_template: prompt with {text} placeholder
# - output_fields: list of expected JSON keys
# - max_tokens: optional max completion tokens

EXTRACTION_PASSES = [
    {
        "name": "sentiment",
        "prompt_template": """
Analyze the sentiment of the following text. Return ONLY a JSON object with these fields:
- overall_sentiment: "positive", "negative", or "neutral"
- confidence: "high", "medium", or "low"
- key_phrases: list of up to 3 phrases supporting the sentiment

Text:
{text}
""".strip(),
        "output_fields": ["overall_sentiment", "confidence", "key_phrases"],
        "max_tokens": 500
    },
    {
        "name": "topics",
        "prompt_template": """
Extract the main topics discussed in the following text. Return ONLY a JSON object with these fields:
- primary_topic: the main subject
- secondary_topics: list of up to 3 additional topics
- topic_confidence: "high", "medium", or "low"

Text:
{text}
""".strip(),
        "output_fields": ["primary_topic", "secondary_topics", "topic_confidence"],
        "max_tokens": 500
    }
]


# ========================== HELPER FUNCTIONS ========================== #

def _append_failure_log(kind: str, prompt: str, raw: str, err: Exception):
    """Log failed API calls for debugging."""
    if not DEBUG:
        return
    try:
        with open(DEBUG_LOG, "a", encoding="utf-8") as f:
            f.write("\n" + "=" * 80 + "\n")
            f.write(f"{datetime.now().isoformat()} | {kind}\n")
            f.write("-- PROMPT --\n")
            f.write(prompt[:DEBUG_MAX_PROMPT_CHARS] +
                    ("..." if len(prompt) > DEBUG_MAX_PROMPT_CHARS else ""))
            f.write("\n-- RAW --\n")
            f.write((raw or "<NO RAW>") + "\n")
            f.write("-- ERROR --\n")
            f.write(repr(err) + "\n")
    except Exception as e:
        print(f"[warn] failed to write debug log: {e}")


def sanitize_value(val):
    """Convert pandas/numpy types to native Python types."""
    if pd.isna(val):
        return None
    if hasattr(val, 'item'):  # numpy scalar
        return val.item()
    if isinstance(val, (pd.Timestamp, pd.Timedelta)):
        return str(val)
    return val


# ========================== API CLIENT SETUP ========================== #

if API_PROVIDER == "openai":
    try:
        from openai import OpenAI
    except ImportError:
        print("Please install: pip install openai", file=sys.stderr)
        raise

    openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    anthropic_client = None

elif API_PROVIDER == "anthropic":
    try:
        from anthropic import Anthropic
    except ImportError:
        print("Please install: pip install anthropic", file=sys.stderr)
        raise

    anthropic_client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    openai_client = None
else:
    raise ValueError(f"Invalid API_PROVIDER: {API_PROVIDER}")

# ========================== LLM API CALLS ========================== #

token_lock = Lock()
TOTAL_PROMPT_TOKENS = 0
TOTAL_COMPLETION_TOKENS = 0


def call_json_llm(prompt: str, *, max_completion_tokens: int = None,
                  timeout: int = 45, tries: int = 3) -> Tuple[dict, int, int]:
    """
    Call LLM API and parse JSON response.

    Returns:
        (json_dict, prompt_tokens, completion_tokens)
    """
    if API_PROVIDER == "openai":
        return _call_openai_json(prompt, max_completion_tokens, timeout, tries)
    elif API_PROVIDER == "anthropic":
        return _call_anthropic_json(prompt, max_completion_tokens, timeout, tries)
    else:
        raise ValueError(f"Unknown API_PROVIDER: {API_PROVIDER}")


def _call_openai_json(prompt: str, max_completion_tokens: int,
                      timeout: int, tries: int) -> Tuple[dict, int, int]:
    """Call OpenAI API and parse JSON."""
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set")

    last_err = None
    raw_content = None

    for attempt in range(1, tries + 1):
        try:
            kwargs = {
                "model": OPENAI_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_object"},
                "timeout": timeout,
            }
            if max_completion_tokens:
                kwargs["max_completion_tokens"] = max_completion_tokens

            resp = openai_client.chat.completions.create(**kwargs)
            raw_content = resp.choices[0].message.content

            if not raw_content:
                raise ValueError("Empty response from model")

            # Parse JSON
            try:
                parsed = json.loads(raw_content.strip())
            except json.JSONDecodeError:
                # Try to extract JSON from text
                m = re.search(r"\{[\s\S]*\}", raw_content)
                if not m:
                    raise
                parsed = json.loads(m.group(0))

            # Get token usage
            ptoks = getattr(resp.usage, "prompt_tokens", 0) or 0
            ctoks = getattr(resp.usage, "completion_tokens", 0) or 0

            return parsed, ptoks, ctoks

        except Exception as e:
            last_err = e
            _append_failure_log("openai_call_failed", prompt, raw_content, e)
            time.sleep(1.5 * attempt)

    raise RuntimeError(f"OpenAI call failed after {tries} attempts: {last_err}")


def _call_anthropic_json(prompt: str, max_completion_tokens: int,
                         timeout: int, tries: int) -> Tuple[dict, int, int]:
    """Call Anthropic API with prompt caching and parse JSON."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY not set")

    last_err = None
    raw_content = None

    for attempt in range(1, tries + 1):
        try:
            # Split prompt for caching: instructions vs variable content
            # Assumes prompts have "Text:\n{text}" at the end
            parts = prompt.split("Text:\n")
            if len(parts) == 2:
                instructions = parts[0] + "Text:\n"
                text_content = parts[1]

                content = [
                    {
                        "type": "text",
                        "text": instructions,
                        "cache_control": {"type": "ephemeral"}
                    },
                    {
                        "type": "text",
                        "text": text_content
                    }
                ]
            else:
                # No split possible, cache entire prompt
                content = [
                    {
                        "type": "text",
                        "text": prompt,
                        "cache_control": {"type": "ephemeral"}
                    }
                ]

            kwargs = {
                "model": ANTHROPIC_MODEL,
                "max_tokens": max_completion_tokens or 4096,
                "temperature": 0.7,
                "messages": [{"role": "user", "content": content}],
                "timeout": timeout,
            }

            resp = anthropic_client.messages.create(**kwargs)

            if not resp.content or len(resp.content) == 0:
                raise ValueError("Empty response from model")

            raw_content = resp.content[0].text

            # Parse JSON (Claude may wrap in markdown)
            try:
                parsed = json.loads(raw_content.strip())
            except json.JSONDecodeError:
                # Try markdown code block
                m = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", raw_content)
                if m:
                    parsed = json.loads(m.group(1))
                else:
                    # Try raw JSON
                    m = re.search(r"\{[\s\S]*\}", raw_content)
                    if not m:
                        raise
                    parsed = json.loads(m.group(0))

            # Get token usage
            ptoks = getattr(resp.usage, "input_tokens", 0) or 0
            ctoks = getattr(resp.usage, "output_tokens", 0) or 0

            return parsed, ptoks, ctoks

        except Exception as e:
            last_err = e
            _append_failure_log("anthropic_call_failed", prompt, raw_content, e)
            time.sleep(1.5 * attempt)

    raise RuntimeError(f"Anthropic call failed after {tries} attempts: {last_err}")


# ========================== PROCESSING ========================== #

def process_one_record(row: pd.Series, passes: List[Dict]) -> Tuple[dict, int, int]:
    """
    Process a single record through all extraction passes.

    Args:
        row: DataFrame row containing text to process
        passes: List of pass definitions

    Returns:
        (result_dict, total_prompt_tokens, total_completion_tokens)
    """
    text = str(row.get(TEXT_COLUMN, ""))

    # Start with passthrough columns
    result = {col: sanitize_value(row.get(col)) for col in row.index}

    total_prompt_tokens = 0
    total_completion_tokens = 0

    # Execute each pass
    for pass_config in passes:
        pass_name = pass_config["name"]
        prompt_template = pass_config["prompt_template"]
        output_fields = pass_config["output_fields"]
        max_tokens = pass_config.get("max_tokens")

        try:
            # Format prompt with text
            prompt = prompt_template.format(text=text)

            # Call LLM
            response, ptoks, ctoks = call_json_llm(
                prompt,
                max_completion_tokens=max_tokens,
                timeout=45,
                tries=3
            )

            total_prompt_tokens += ptoks
            total_completion_tokens += ctoks

            # Extract expected fields
            for field in output_fields:
                result[field] = response.get(field, None)

            result[f"{pass_name}_success"] = True

        except Exception as e:
            _append_failure_log(
                f"pass_{pass_name}_failed",
                prompt_template.format(text=text[:500] + "..."),
                "",
                e
            )

            # Set defaults on failure
            for field in output_fields:
                result[field] = None
            result[f"{pass_name}_success"] = False

    # Add metadata
    result["api_provider"] = API_PROVIDER
    result["model_name"] = OPENAI_MODEL if API_PROVIDER == "openai" else ANTHROPIC_MODEL
    result["processed_at"] = datetime.now().isoformat()

    return result, total_prompt_tokens, total_completion_tokens


def process_dataframe(df: pd.DataFrame, passes: List[Dict], output_path: str):
    """
    Process entire dataframe through extraction passes.

    Args:
        df: Input dataframe with text column
        passes: List of pass definitions
        output_path: Where to save results
    """
    global TOTAL_PROMPT_TOKENS, TOTAL_COMPLETION_TOKENS

    print(f"[config] API Provider: {API_PROVIDER}")
    print(f"[config] Model: {OPENAI_MODEL if API_PROVIDER == 'openai' else ANTHROPIC_MODEL}")
    print(f"[config] Processing {len(df)} records with {THREADS} workers")
    print(f"[config] Passes: {', '.join(p['name'] for p in passes)}")

    total = len(df)
    all_records = []
    processed_count = 0

    # Process in chunks
    for chunk_idx, chunk_start in enumerate(range(0, len(df), CHUNK_SIZE), start=1):
        chunk = df.iloc[chunk_start:chunk_start + CHUNK_SIZE]
        chunk_results = []

        # Parallel processing
        with ThreadPoolExecutor(max_workers=THREADS) as executor:
            futures = {
                executor.submit(process_one_record, row, passes): idx
                for idx, row in chunk.iterrows()
            }

            for future in as_completed(futures):
                try:
                    result, ptoks, ctoks = future.result()
                    chunk_results.append(result)
                    processed_count += 1

                    # Update token counters
                    with token_lock:
                        TOTAL_PROMPT_TOKENS += ptoks
                        TOTAL_COMPLETION_TOKENS += ctoks

                    # Progress update
                    print(f"[progress] {processed_count}/{total} | "
                          f"tokens_in={ptoks} tokens_out={ctoks}")

                except Exception as e:
                    print(f"[error] Failed to process record: {e}")

        # Add to results
        all_records.extend(chunk_results)

        # Checkpoint
        if SAVE_CHECKPOINTS and chunk_results:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            ckpt_path = output_path.replace(".csv", f"_ckpt{chunk_idx}_{timestamp}.csv")
            pd.DataFrame(all_records).to_csv(ckpt_path, index=False, quoting=1)

            with token_lock:
                print(f"[checkpoint] Saved {ckpt_path} | "
                      f"Total tokens: {TOTAL_PROMPT_TOKENS} in, {TOTAL_COMPLETION_TOKENS} out")

    # Final save
    if all_records:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        final_path = output_path.replace(".csv", f"_{timestamp}.csv")
        pd.DataFrame(all_records).to_csv(final_path, index=False, quoting=1)

        print(f"\n[done] Saved {final_path}")
        print(f"[done] Processed {len(all_records)} records")
        print(f"[done] Total tokens: {TOTAL_PROMPT_TOKENS} in, {TOTAL_COMPLETION_TOKENS} out")

        # Estimate costs (rough)
        if API_PROVIDER == "openai":
            # Rough estimate for GPT-4
            cost = (TOTAL_PROMPT_TOKENS / 1000 * 0.03 +
                    TOTAL_COMPLETION_TOKENS / 1000 * 0.06)
            print(f"[done] Estimated cost: ${cost:.2f} (GPT-4 rates)")
        elif API_PROVIDER == "anthropic":
            # Rough estimate for Claude Sonnet
            cost = (TOTAL_PROMPT_TOKENS / 1000 * 0.003 +
                    TOTAL_COMPLETION_TOKENS / 1000 * 0.015)
            print(f"[done] Estimated cost: ${cost:.2f} (Claude Sonnet rates, with caching)")


def smoke_test(df: pd.DataFrame, passes: List[Dict]):
    """Test extraction on first record."""
    print("\n" + "=" * 60)
    print("SMOKE TEST - Processing first record")
    print("=" * 60)

    row = df.iloc[0]
    text = str(row.get(TEXT_COLUMN, ""))

    print(f"\nText preview: {text[:200]}...\n")

    for pass_config in passes:
        print(f"\n--- Pass: {pass_config['name']} ---")
        prompt = pass_config['prompt_template'].format(text=text)

        try:
            response, ptoks, ctoks = call_json_llm(
                prompt,
                max_completion_tokens=pass_config.get('max_tokens'),
                timeout=45,
                tries=3
            )
            print(f"✓ Success | {ptoks} tokens in, {ctoks} tokens out")
            print(f"Response: {json.dumps(response, indent=2)}")
        except Exception as e:
            print(f"✗ Failed: {e}")

    print("\n" + "=" * 60)


# ========================== MAIN ========================== #

if __name__ == "__main__":
    # Load data
    df = pd.read_csv(INPUT_CSV)

    # Apply sampling if configured
    if OFFSET > 0:
        df = df.iloc[OFFSET:]
    if LIMIT is not None:
        df = df.iloc[:LIMIT]

    print(f"Loaded {len(df)} records from {INPUT_CSV}")

    # Uncomment to run smoke test first:
    # smoke_test(df.head(1), EXTRACTION_PASSES)
    # sys.exit(0)

    # Process all data
    process_dataframe(df, EXTRACTION_PASSES, OUTPUT_CSV)