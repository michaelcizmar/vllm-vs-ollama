import asyncio
import base64
import json
import sys
import time
from pathlib import Path

import httpx

# ── Configuration ────────────────────────────────────────────────────────────

VLLM_BASE_URL   = "http://localhost:8000/v1"
OLLAMA_BASE_URL = "http://localhost:11434/v1"

VLLM_MODEL   = "Qwen/Qwen3-VL-4B-Instruct"
OLLAMA_MODEL = "qwen3-vl:4b-instruct"

CONCURRENCY_LEVELS = [1, 4, 8, 16, 27]

# Replace with your desired system prompt
SYSTEM_PROMPT = """You are a helpful assistant for extracting structured information from images. Given an image and an optional user prompt, your task is to identify entities, relationships, and assertions present in the image."""

# Replace with your desired user prompt or leave as is for a generic extraction task.
USER_PROMPT = """\
Review the image and extract all named entities, their types, and relationships.
"""

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_image_b64(path: str) -> tuple[str, str]:
    p = Path(path)
    media_types = {
        ".jpg":  "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png":  "image/png",
        ".webp": "image/webp",
        ".gif":  "image/gif",
    }
    media_type = media_types.get(p.suffix.lower(), "image/jpeg")
    with open(p, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8"), media_type


def strip_markdown(text: str) -> str:
    """Strip markdown code fences robustly regardless of newline placement."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        # Normalize: remove the opening fence line entirely
        cleaned = cleaned.replace("```json", "```")
        parts = cleaned.split("```")
        # parts[0] = "" (before first ```)
        # parts[1] = content between fences
        # parts[2] = "" (after last ```)
        if len(parts) >= 2:
            cleaned = parts[1].strip()
    return cleaned


def print_separator(char: str = "─", width: int = 60):
    print(char * width)


# ── Core inference ────────────────────────────────────────────────────────────

async def extract(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    image_b64: str,
    media_type: str,
    request_id: int,
) -> dict:
    start = time.perf_counter()

    response = await client.post(
        f"{base_url}/chat/completions",
        json={
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{media_type};base64,{image_b64}",
                                "detail": "auto"
                            },
                        },
                        {
                            "type": "text",
                            "text": USER_PROMPT,
                        },
                    ],
                },
            ],
            "max_tokens": 4000,
            "temperature": 0.1,
        },
        timeout=180.0,
    )

    elapsed = time.perf_counter() - start

    if response.status_code != 200:
        return {
            "request_id": request_id,
            "latency": elapsed,
            "error": f"HTTP {response.status_code}: {response.text}",
        }

    result = response.json()
    raw_output = result["choices"][0]["message"]["content"]
    finish_reason = result["choices"][0]["finish_reason"]
    cleaned = strip_markdown(raw_output)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        parsed = None

    return {
        "request_id": request_id,
        "latency": elapsed,
        "output": raw_output,
        "parsed": parsed,
        "finish_reason": finish_reason,
        "prompt_tokens": result["usage"]["prompt_tokens"],
        "completion_tokens": result["usage"]["completion_tokens"],
        "tokens_per_second": result["usage"]["completion_tokens"] / elapsed,
    }


# ── Test runners ──────────────────────────────────────────────────────────────

async def run_smoke_test(
    base_url: str,
    model: str,
    image_b64: str,
    media_type: str,
    label: str,
):
    print(f"\n--- Smoke Test ({label}) ---")
    async with httpx.AsyncClient() as client:
        result = await extract(client, base_url, model, image_b64, media_type, 0)

    if "error" in result:
        print(f"ERROR: {result['error']}")
        return

    print(f"Latency:           {result['latency']:.2f}s")
    print(f"Prompt tokens:     {result['prompt_tokens']}")
    print(f"Completion tokens: {result['completion_tokens']}")
    print(f"Finish reason:     {result['finish_reason']}")
    print(f"Tokens/sec:        {result['tokens_per_second']:.1f}")

    if result["finish_reason"] == "length":
        print("WARNING: Output was truncated — increase max_tokens")

    if result["parsed"]:
        entities      = result["parsed"].get("entities", [])
        relationships = result["parsed"].get("relationships", [])
        assertions    = result["parsed"].get("assertion", [])
        print(f"\nParsed entities ({len(entities)}):")
        for e in entities:
            print(f"  [{e.get('type','?'):15s}] {e.get('name','?')}  (confidence: {e.get('confidence','?')})")
        print(f"\nRelationships ({len(relationships)}):")
        for r in relationships:
            print(f"  {r.get('source','?')} --[{r.get('type','?')}]--> {r.get('target','?')}")
        print(f"\nAssertions ({len(assertions)}):")
        for a in assertions:
            print(f"  [{a.get('confidence','?'):6s}] {a.get('statement','?')[:80]}")
    else:
        print("\nWARNING: Output was not valid JSON")
        print(f"Raw output:\n{result['output'][:500]}")
        print(f"Cleaned attempt:\n{strip_markdown(result['output'])[:500]}")


async def run_concurrency_test(
    base_url: str,
    model: str,
    image_b64: str,
    media_type: str,
    concurrency: int,
) -> dict:
    async with httpx.AsyncClient() as client:
        start = time.perf_counter()
        tasks = [
            extract(client, base_url, model, image_b64, media_type, i)
            for i in range(concurrency)
        ]
        results = await asyncio.gather(*tasks)
        total_elapsed = time.perf_counter() - start

    errors = [r for r in results if "error" in r]
    good   = [r for r in results if "error" not in r]

    if not good:
        print(f"  Concurrency {concurrency:>2}: all requests failed.")
        return {"concurrency": concurrency, "failed": True}

    latencies               = sorted([r["latency"] for r in good])
    total_completion_tokens = sum(r["completion_tokens"] for r in good)
    valid_json              = sum(1 for r in good if r["parsed"] is not None)
    truncated               = sum(1 for r in good if r["finish_reason"] == "length")

    stats = {
        "concurrency": concurrency,
        "successful":  len(good),
        "errors":      len(errors),
        "valid_json":  valid_json,
        "truncated":   truncated,
        "wall_time":   total_elapsed,
        "avg_latency": sum(latencies) / len(latencies),
        "p50_latency": latencies[len(latencies) // 2],
        "p95_latency": latencies[min(int(len(latencies) * 0.95), len(latencies) - 1)],
        "throughput":  total_completion_tokens / total_elapsed,
    }

    print(f"\n  Concurrency {concurrency:>2}:")
    print(f"    Successful:      {stats['successful']}/{concurrency}")
    print(f"    Valid JSON:      {stats['valid_json']}/{len(good)}")
    if truncated:
        print(f"    Truncated:       {truncated}/{len(good)}  ← increase max_tokens")
    if errors:
        print(f"    Errors:          {len(errors)}/{concurrency}")
    print(f"    Wall time:       {stats['wall_time']:.2f}s")
    print(f"    Avg latency:     {stats['avg_latency']:.2f}s")
    print(f"    P50 latency:     {stats['p50_latency']:.2f}s")
    print(f"    P95 latency:     {stats['p95_latency']:.2f}s")
    print(f"    Throughput:      {stats['throughput']:.1f} tok/s")

    return stats


async def run_engine(
    base_url: str,
    model: str,
    image_b64: str,
    media_type: str,
    label: str,
) -> list[dict]:
    print_separator("═")
    print(f"  {label}")
    print(f"  Model:    {model}")
    print(f"  Endpoint: {base_url}")
    print_separator("═")

    await run_smoke_test(base_url, model, image_b64, media_type, label)

    print("\nWarming prefix cache...")
    async with httpx.AsyncClient() as client:
        await extract(client, base_url, model, image_b64, media_type, -1)

    print("\n--- Concurrency Sweep ---")
    all_stats = []
    for c in CONCURRENCY_LEVELS:
        stats = await run_concurrency_test(base_url, model, image_b64, media_type, c)
        all_stats.append(stats)

    return all_stats


def print_comparison(vllm_stats: list[dict], ollama_stats: list[dict]):
    print_separator("═")
    print("  COMPARISON SUMMARY")
    print_separator("═")
    print(f"\n{'Concurrency':>12} {'vLLM tok/s':>12} {'Ollama tok/s':>13} {'Speedup':>9} {'vLLM P50':>10} {'Ollama P50':>11}")
    print_separator("-")
    for v, o in zip(vllm_stats, ollama_stats):
        if v.get("failed") or o.get("failed"):
            print(f"{v['concurrency']:>12}   (one or both engines failed at this concurrency level)")
            continue
        speedup = v["throughput"] / o["throughput"] if o["throughput"] > 0 else 0
        print(
            f"{v['concurrency']:>12} "
            f"{v['throughput']:>12.1f} "
            f"{o['throughput']:>13.1f} "
            f"{speedup:>8.2f}x "
            f"{v['p50_latency']:>9.2f}s "
            f"{o['p50_latency']:>10.2f}s"
        )
    print_separator("-")


# ── Main ──────────────────────────────────────────────────────────────────────

async def main(image_path: str):
    print("=== Ministral-3B Knowledge Graph Benchmark: vLLM vs Ollama ===\n")
    print(f"Image: {image_path}")

    image_b64, media_type = load_image_b64(image_path)
    print(f"Media type: {media_type}")
    print(f"Image size: {len(image_b64) / 1024:.1f} KB (base64)")

    # ── Phase 1: vLLM ─────────────────────────────────────────────────────────
    print("\n\nPHASE 1: vLLM")
    print("Make sure vLLM is running:  docker compose up -d")
    input("Press Enter to start vLLM tests...")

    vllm_stats = await run_engine(
        VLLM_BASE_URL, VLLM_MODEL, image_b64, media_type, "vLLM"
    )

    # ── Phase 2: Ollama ───────────────────────────────────────────────────────
    print("\n\nPHASE 2: Ollama")
    print("Stop vLLM:      docker compose down")
    print("Start Ollama:   ollama serve  (if not already running)")
    print(f"Pull model:     ollama pull {OLLAMA_MODEL}  (if not already pulled)")
    input("Press Enter when Ollama is ready...")

    ollama_stats = await run_engine(
        OLLAMA_BASE_URL, OLLAMA_MODEL, image_b64, media_type, "Ollama"
    )

    # ── Comparison ────────────────────────────────────────────────────────────
    print_comparison(vllm_stats, ollama_stats)

    print("\n=== Done ===")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_ner_image_compare.py <path_to_image>")
        print("Example: python test_ner_image_compare.py test.jpg")
        sys.exit(1)

    asyncio.run(main(sys.argv[1]))