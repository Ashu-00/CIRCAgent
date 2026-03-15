#!/usr/bin/env python3
"""
Model Evaluator for SPICE Netlist Generation

Evaluates one or more models (OpenRouter or Ollama) using the SpiceAgent.
Supports binary scoring (reward >= threshold = CORRECT) and tiered reward reporting.

Usage:
    # Quick 5-prompt test with default model:
    python eval/model_eval.py

    # Test specific models from the project root:
    python eval/model_eval.py --models "google/gemma-3-4b-it:free,meta-llama/llama-3.3-70b-instruct:free"

    # Full test suite:
    python eval/model_eval.py --data test_suite

    # Local Ollama models:
    python eval/model_eval.py --ollama --models "qwen2.5:7b,llama3.1:8b"
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from agent import SpiceAgent


# Default free models to evaluate (in order of preference)
AVAILABLE_MODELS = [
    "google/gemma-3-4b-it:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "arcee-ai/trinity-large-preview:free",
    "qwen/qwen3-4b:free",
    "qwen/qwen3-coder:free",
    "qwen/qwen3-next-80b-a3b-instruct:free",
]

# Default test prompts (one per circuit type)
DEFAULT_PROMPTS = [
    ("filter", "Design a low-pass filter with cutoff 1kHz"),
    ("amplifier", "Design a non-inverting amplifier with gain 20 dB"),
    ("oscillator", "Design a Wien bridge oscillator with frequency 1kHz"),
    ("clipper", "Design a positive clipper with clipping level 5V"),
    ("clamper", "Design a positive clamper with input 5V peak"),
]

# Named data files
DATA_FILES = {
    "test_suite": str(Path(__file__).parent / "agent_test_suite.json"),
    "training": str(Path(__file__).parent.parent / "training" / "circuit_training_data.json"),
    "training_jsonl": str(Path(__file__).parent.parent / "training" / "circuit_training_data.jsonl"),
}

SUCCESS_THRESHOLD = 0.8


def load_api_key():
    """Load API key from agent/.env"""
    env_path = Path(__file__).parent.parent / "agent" / ".env"
    if not env_path.exists():
        return None
    with open(env_path, 'r') as f:
        for line in f:
            if line.startswith('OPENROUTER_KEY'):
                return line.split('=', 1)[1].strip().strip('"\'')
    return None


def load_prompts_from_file(filepath: str, limit: int = None) -> list:
    """Load prompts from JSON or JSONL file. Returns list of (circuit_type, prompt) tuples."""
    prompts = []
    if not Path(filepath).exists():
        print(f"WARNING: File not found: {filepath}")
        return prompts

    print(f"Loading prompts from: {filepath}")
    if filepath.endswith('.jsonl'):
        with open(filepath, 'r') as f:
            for line in f:
                item = json.loads(line.strip())
                prompts.append((item.get('circuit_type', 'unknown'), item.get('prompt', '')))
    else:
        with open(filepath, 'r') as f:
            for item in json.load(f):
                prompts.append((item.get('circuit_type', 'unknown'), item.get('prompt', '')))

    prompts = [(ct, p) for ct, p in prompts if p]
    print(f"  Loaded {len(prompts)} prompts")
    if limit:
        prompts = prompts[:limit]
        print(f"  Limited to {limit} prompts")
    return prompts


def evaluate_model(model: str, prompts: list, api_key: str, max_iterations: int = 3,
                   delay: float = 10.0, base_url: str = None) -> dict:
    """Evaluate a single model on given prompts."""
    print(f"\n{'='*60}")
    print(f"Testing: {model}")
    print(f"{'='*60}")

    agent = SpiceAgent(
        model=model,
        api_key=api_key,
        max_iterations=max_iterations,
        success_threshold=SUCCESS_THRESHOLD,
        verbose=False,
        base_url=base_url,
    )

    results = []
    correct_count = 0

    for i, (circuit_type, prompt) in enumerate(prompts):
        print(f"  [{i+1}/{len(prompts)}] {circuit_type}...", end=" ", flush=True)
        try:
            output = agent.generate(prompt)
            is_correct = output.reward >= SUCCESS_THRESHOLD
            if is_correct:
                correct_count += 1
                print(f"CORRECT (r={output.reward:.2f})")
            else:
                print(f"INCORRECT (r={output.reward:.2f})")
            results.append({
                "circuit_type": circuit_type,
                "correct": is_correct,
                "reward": output.reward,
                "iterations": output.iterations,
                "reason": output.final_reason[:80] if output.final_reason else "",
            })
        except Exception as e:
            print(f"ERROR: {str(e)[:50]}")
            results.append({
                "circuit_type": circuit_type,
                "correct": False,
                "reward": 0.0,
                "iterations": 0,
                "reason": str(e),
            })

        if i < len(prompts) - 1:
            time.sleep(delay)

    total = len(prompts)
    accuracy = correct_count / total * 100 if total > 0 else 0
    avg_reward = sum(r["reward"] for r in results) / total if total > 0 else 0

    return {
        "model": model,
        "total": total,
        "correct": correct_count,
        "incorrect": total - correct_count,
        "accuracy": accuracy,
        "average_reward": avg_reward,
        "results": results,
    }


def print_report(all_results: list):
    """Print comparison table to stdout."""
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    print(f"Success threshold: reward >= {SUCCESS_THRESHOLD}")
    print()
    print(f"{'Model':<45} {'Correct':<12} {'Accuracy':<10} {'Avg Reward':<10}")
    print("-"*70)
    for r in sorted(all_results, key=lambda x: x["accuracy"], reverse=True):
        print(f"{r['model']:<45} {r['correct']}/{r['total']:<8} {r['accuracy']:>6.1f}%    {r['average_reward']:>8.2f}")
    print("="*70)


def main():
    parser = argparse.ArgumentParser(description="Evaluate SPICE generation models")
    parser.add_argument("--models", type=str, default=None,
                        help="Comma-separated model list (default: first 3 from AVAILABLE_MODELS)")
    parser.add_argument("--prompts", type=int, default=5,
                        help="Number of default prompts to use (ignored if --data is set)")
    parser.add_argument("--data", type=str, default=None,
                        help="Data file: test_suite | training | training_jsonl | <custom path>")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit prompts when using --data")
    parser.add_argument("--iterations", type=int, default=3,
                        help="Max refinement iterations per prompt (default: 3)")
    parser.add_argument("--delay", type=float, default=10.0,
                        help="Delay between requests in seconds (default: 10)")
    parser.add_argument("--output", type=str, default="model_eval_results.json",
                        help="Output JSON file")
    parser.add_argument("--ollama", action="store_true",
                        help="Use Ollama local models")
    parser.add_argument("--ollama-base-url", type=str, default="http://localhost:11434/v1")
    parser.add_argument("--ollama-api-key", type=str, default="ollama")
    args = parser.parse_args()

    # API key
    if args.ollama:
        api_key = args.ollama_api_key
        base_url = args.ollama_base_url
        print(f"Using Ollama: {base_url}")
    else:
        api_key = load_api_key()
        base_url = None
        if not api_key:
            print("ERROR: Could not load API key from agent/.env")
            print("Set OPENROUTER_KEY in agent/.env or use --ollama")
            sys.exit(1)

    # Models
    models = [m.strip() for m in args.models.split(",")] if args.models else AVAILABLE_MODELS[:3]

    # Prompts
    if args.data:
        filepath = DATA_FILES.get(args.data, args.data)
        prompts = load_prompts_from_file(filepath, limit=args.limit)
        if not prompts:
            print("ERROR: No prompts loaded.")
            sys.exit(1)
    else:
        prompts = DEFAULT_PROMPTS[:args.prompts]

    # Summary
    print("="*60)
    print("SPICE NETLIST GENERATION - MODEL EVALUATION")
    print("="*60)
    print(f"Models: {len(models)}")
    for m in models:
        print(f"  - {m}")
    print(f"Prompts: {len(prompts)}, Max iterations: {args.iterations}")
    est_min = len(models) * len(prompts) * (args.delay + 5) / 60
    print(f"Estimated time: ~{est_min:.1f} min")

    all_results = []
    for i, model in enumerate(models):
        try:
            result = evaluate_model(
                model=model, prompts=prompts, api_key=api_key,
                max_iterations=args.iterations, delay=args.delay,
                base_url=base_url,
            )
            all_results.append(result)
            with open(args.output, 'w') as f:
                json.dump(all_results, f, indent=2)
        except Exception as e:
            print(f"ERROR evaluating {model}: {e}")
            all_results.append({"model": model, "error": str(e), "total": len(prompts),
                                 "correct": 0, "accuracy": 0.0})
        if i < len(models) - 1:
            print("\n[Waiting 20s before next model...]")
            time.sleep(20)

    print_report(all_results)

    with open(args.output, 'w') as f:
        json.dump({"timestamp": datetime.now().isoformat(), "threshold": SUCCESS_THRESHOLD,
                   "results": all_results}, f, indent=2)
    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
