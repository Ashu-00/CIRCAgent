#!/usr/bin/env python3
"""
No-Harness Baseline Evaluator

Evaluates LLMs WITHOUT the SpiceAgent framework — raw LLM call with
SYSTEMPROMPT.md + user prompt, no CircuitPlanner, no topology hints,
no iterative refinement. Used to measure the agent's value-add.

Usage:
    python eval/no_harness_eval.py --models "qwen2.5-coder:3b,qwen3.5:2b,ministral-3:3b" \
        --data eval/agent_test_suite_150.json
"""

import sys
import json
import argparse
import time
import re
import requests
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from circuit_utils import calculate_tiered_reward

OLLAMA_NATIVE_URL = "http://localhost:11434/api/chat"
SUCCESS_THRESHOLD = 0.8


def load_system_prompt() -> str:
    """Load SYSTEMPROMPT.md from project root."""
    path = Path(__file__).parent.parent / "SYSTEMPROMPT.md"
    if path.exists():
        return path.read_text()
    return "You are an expert SPICE netlist engineer. Output netlists in ```spice code blocks."


def load_dataset(filepath: str, limit: int = None) -> list:
    with open(filepath, "r") as f:
        data = json.load(f)
    if limit:
        data = data[:limit]
    return data


def call_llm(model: str, system_prompt: str, user_prompt: str) -> str:
    """Single raw LLM call via native Ollama API with think=false."""
    try:
        payload = {
            "model": model,
            "stream": False,
            "think": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {"temperature": 0.2, "num_predict": 1024},
        }
        resp = requests.post(OLLAMA_NATIVE_URL, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        content = data.get("message", {}).get("content", "")
        # Strip any residual thinking tags just in case
        content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
        return content
    except Exception as e:
        print(f"  [LLM error: {e}]")
        return ""


def evaluate_model_no_harness(model: str, dataset: list, system_prompt: str) -> dict:
    """Evaluate a model with raw LLM calls, no agent."""
    print(f"\n{'='*60}")
    print(f"NO-HARNESS: {model}")
    print(f"{'='*60}")

    results = []
    correct = 0

    for i, item in enumerate(dataset):
        prompt = item["prompt"]
        circuit_type = item["circuit_type"]
        params = item.get("parameters", {})

        print(f"  [{i+1}/{len(dataset)}] {circuit_type}...", end=" ", flush=True)

        response = call_llm(model, system_prompt, prompt)
        reward, reason = calculate_tiered_reward(response, circuit_type, params)
        is_correct = reward >= SUCCESS_THRESHOLD

        if is_correct:
            correct += 1
            print(f"CORRECT (r={reward:.2f})")
        else:
            print(f"INCORRECT (r={reward:.2f}, {reason[:40]})")

        results.append({
            "circuit_type": circuit_type,
            "correct": is_correct,
            "reward": reward,
            "reason": reason,
        })

    total = len(dataset)
    accuracy = correct / total * 100 if total > 0 else 0
    avg_reward = sum(r["reward"] for r in results) / total if total > 0 else 0

    # Per-type breakdown
    by_type = {}
    for r in results:
        ct = r["circuit_type"]
        if ct not in by_type:
            by_type[ct] = {"correct": 0, "total": 0}
        by_type[ct]["total"] += 1
        if r["correct"]:
            by_type[ct]["correct"] += 1

    print(f"\n  Overall: {correct}/{total} ({accuracy:.1f}%) | avg reward: {avg_reward:.3f}")
    for ct in ["filter", "amplifier", "oscillator", "clipper", "clamper"]:
        s = by_type.get(ct, {"correct": 0, "total": 0})
        pct = 100 * s["correct"] / s["total"] if s["total"] > 0 else 0
        print(f"    {ct:12s}: {s['correct']}/{s['total']} ({pct:.0f}%)")

    return {
        "model": model,
        "mode": "no_harness",
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "average_reward": avg_reward,
        "by_type": by_type,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="No-harness baseline evaluator")
    parser.add_argument("--models", type=str,
                        default="qwen2.5-coder:3b,qwen3.5:2b,ministral-3:3b",
                        help="Comma-separated Ollama model names")
    parser.add_argument("--data", type=str,
                        default="eval/agent_test_suite_150.json",
                        help="Dataset path")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of prompts")
    parser.add_argument("--output", type=str,
                        default="eval_results_no_harness.json",
                        help="Output JSON file")
    args = parser.parse_args()

    system_prompt = load_system_prompt()
    dataset = load_dataset(args.data, args.limit)
    models = [m.strip() for m in args.models.split(",")]

    print(f"No-Harness Baseline Evaluation")
    print(f"Dataset: {args.data} ({len(dataset)} prompts)")
    print(f"Models: {models}")

    # Load existing results to skip already-completed models
    all_results = []
    completed_models = set()
    output_path = Path(args.output)
    if output_path.exists():
        try:
            existing = json.loads(output_path.read_text())
            all_results = existing.get("results", [])
            completed_models = {r["model"] for r in all_results}
            if completed_models:
                print(f"[Resuming] Already done: {', '.join(sorted(completed_models))}")
        except Exception:
            pass

    for model in models:
        if model in completed_models:
            print(f"\n[SKIP] {model} already evaluated — not re-running")
            continue
        result = evaluate_model_no_harness(model, dataset, system_prompt)
        all_results.append(result)
        # Save after each model in case of interruption
        with open(args.output, "w") as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "mode": "no_harness",
                "threshold": SUCCESS_THRESHOLD,
                "results": all_results,
            }, f, indent=2)
        print(f"\n[Saved to {args.output}]")

    # Final summary table
    print(f"\n{'='*70}")
    print("NO-HARNESS SUMMARY")
    print(f"{'='*70}")
    print(f"{'Model':<35} {'Correct':<12} {'Accuracy':<10} {'Avg Reward'}")
    print("-" * 70)
    for r in sorted(all_results, key=lambda x: x["accuracy"], reverse=True):
        print(f"{r['model']:<35} {r['correct']}/{r['total']:<8} {r['accuracy']:>6.1f}%    {r['average_reward']:.3f}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
