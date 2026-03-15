#!/usr/bin/env python3
"""
General Circuit Evaluator — Rectifier Prompts

Compares two paths for 25 rectifier prompts:
  1. No-Harness: raw LLM call via native Ollama API (no planner, no agent)
  2. Harness i=1: full SpiceAgent with max_iterations=1

Scores both using calculate_tiered_reward() with circuit_type="general".

Usage (from project root):
    python eval/general_circuit_eval.py
"""

import sys
import json
import re
import time
import requests
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from circuit_utils import calculate_tiered_reward
from agent.agent import SpiceAgent

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL = "qwen2.5-coder:3b"
OLLAMA_NATIVE_URL = "http://localhost:11434/api/chat"
SUCCESS_THRESHOLD = 0.8
OUTPUT_FILE = "eval_results_general.json"

RECTIFIER_PROMPTS = [
    "Design a half-wave rectifier with a 1kHz 10V peak sine input and a 1k ohm load resistor.",
    "Design a positive half-wave rectifier circuit for a 5V peak, 60Hz input signal with 10k load.",
    "Design a half-wave rectifier with a filter capacitor of 100uF to smooth the DC output. Input: 1kHz, 5V peak.",
    "Design a negative half-wave rectifier that clips the positive half of a 1kHz, 8V peak sine wave.",
    "Design a half-wave rectifier with a 1N4148 diode model, 500Hz input, 5V peak, 2.2k load.",
    "Design a full-wave center-tap rectifier with two diodes, 1kHz 10V peak input, 1k load resistor.",
    "Design a full-wave rectifier using a center-tapped transformer equivalent (two AC sources 180 degrees apart), 1kHz, 5V peak.",
    "Design a full-wave rectifier with smoothing capacitor (470uF) and 1k load. Input: 50Hz, 12V peak.",
    "Design a bridge rectifier (4 diodes) with a 1kHz 10V peak input and 1k ohm resistive load.",
    "Design a full-wave bridge rectifier circuit using DGENERIC diode model, 60Hz, 9V peak input, 2.2k load.",
    "Design a bridge rectifier with a 100uF filter capacitor and 1k load resistor. Input: 1kHz, 5V peak sine.",
    "Design a bridge rectifier with output voltage ripple filtering. Use 1000uF capacitor, 500 ohm load, 60Hz 12V peak input.",
    "Design a half-wave rectifier with a Zener diode clamp at the output to regulate to approximately 5V. Input: 1kHz 10V peak.",
    "Design a precision half-wave rectifier using an op-amp (VCVS model E1) and a diode. Input: 1kHz 1V peak.",
    "Design a half-wave rectifier followed by an RC low-pass filter (R=1k, C=100u) to smooth the output. Input: 1kHz 5V peak.",
    "Design a bridge rectifier with a 10V peak 1kHz input, filter capacitor 470uF, and load resistance 2k ohms. Show output ripple.",
    "Design a voltage doubler rectifier circuit using two diodes and two capacitors. Input: 1kHz 5V peak sine.",
    "Design a half-wave rectifier with a 1k series resistor, 1uF shunt capacitor, and 10k load. Input: 1kHz 5V peak.",
    "Design a full-wave bridge rectifier with separate smoothing (C=220uF) and load (R=1k). Input: 50Hz, 9V peak.",
    "Design a synchronous rectifier equivalent using ideal diodes (DGENERIC D model). 1kHz, 5V peak, 1k load.",
    "Design a half-wave rectifier with peak detector: the capacitor charges to the peak and holds it. Use 1kHz 5V peak input, 100k load.",
    "Design a clamper followed by a half-wave rectifier to shift then rectify a 1kHz 3V peak signal.",
    "Design a bridge rectifier with input from a 230V RMS equivalent (use 325V peak) at 50Hz with 10k load and 1000uF filter.",
    "Design a half-wave rectifier with a forward-biased diode (DGENERIC D) and measure the voltage drop across the diode. 1kHz 5V peak.",
    "Design a full-wave bridge rectifier with a pi-filter (C-L-C: 100uF, 10mH, 100uF) for very smooth DC output. Input: 1kHz 5V peak, 1k load.",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_system_prompt() -> str:
    """Load SYSTEMPROMPT.md from project root."""
    path = Path(__file__).parent.parent / "SYSTEMPROMPT.md"
    if path.exists():
        return path.read_text()
    return "You are an expert SPICE netlist engineer. Output netlists in ```spice code blocks."


def call_llm_no_harness(model: str, system_prompt: str, user_prompt: str) -> str:
    """Single raw LLM call via native Ollama API with think=False."""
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
        resp = requests.post(OLLAMA_NATIVE_URL, json=payload, timeout=180)
        resp.raise_for_status()
        content = resp.json().get("message", {}).get("content", "")
        content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
        return content
    except Exception as e:
        print(f"  [LLM error: {e}]")
        return ""


# ---------------------------------------------------------------------------
# No-Harness Evaluation
# ---------------------------------------------------------------------------

def run_no_harness(prompts: list, system_prompt: str) -> list:
    """
    Evaluate all prompts with raw LLM calls (no agent).
    Returns list of result dicts.
    """
    print(f"\n{'='*60}")
    print(f"PATH 1: NO-HARNESS  (model={MODEL})")
    print(f"{'='*60}")

    results = []
    for i, prompt in enumerate(prompts):
        short = prompt[:60].replace('\n', ' ')
        print(f"  [{i+1:02d}/{len(prompts)}] {short}...", end=" ", flush=True)

        response = call_llm_no_harness(MODEL, system_prompt, prompt)
        reward, reason = calculate_tiered_reward(response, "general", {})
        is_correct = reward >= SUCCESS_THRESHOLD

        label = "CORRECT" if is_correct else "WRONG  "
        print(f"{label}  r={reward:.2f}  ({reason[:45]})")

        results.append({
            "prompt_idx": i + 1,
            "prompt": prompt,
            "response": response,
            "reward": reward,
            "reason": reason,
            "correct": is_correct,
        })

    return results


# ---------------------------------------------------------------------------
# Harness Evaluation (SpiceAgent, max_iterations=1)
# ---------------------------------------------------------------------------

def run_harness(prompts: list) -> list:
    """
    Evaluate all prompts with SpiceAgent (max_iterations=1, Ollama).
    Returns list of result dicts.
    """
    print(f"\n{'='*60}")
    print(f"PATH 2: HARNESS i=1  (model={MODEL})")
    print(f"{'='*60}")

    agent = SpiceAgent(
        model=MODEL,
        api_key="ollama",
        max_iterations=1,
        success_threshold=SUCCESS_THRESHOLD,
        temperature=0.2,
        run_simulation=True,
        verbose=False,
        base_url="http://localhost:11434/v1",
    )

    results = []
    for i, prompt in enumerate(prompts):
        short = prompt[:60].replace('\n', ' ')
        print(f"  [{i+1:02d}/{len(prompts)}] {short}...", end=" ", flush=True)

        try:
            output = agent.generate(prompt)
            # Re-score with calculate_tiered_reward for consistency with no-harness path
            reward, reason = calculate_tiered_reward(
                output.full_response, "general", {}
            )
        except Exception as e:
            print(f"[AGENT ERROR: {e}]")
            reward, reason = 0.0, f"agent exception: {str(e)[:40]}"

        is_correct = reward >= SUCCESS_THRESHOLD
        label = "CORRECT" if is_correct else "WRONG  "
        print(f"{label}  r={reward:.2f}  ({reason[:45]})")

        results.append({
            "prompt_idx": i + 1,
            "prompt": prompt,
            "reward": reward,
            "reason": reason,
            "correct": is_correct,
        })

    return results


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_summary(no_harness_results: list, harness_results: list) -> None:
    n = len(no_harness_results)
    nh_correct = sum(1 for r in no_harness_results if r["correct"])
    h_correct  = sum(1 for r in harness_results  if r["correct"])

    nh_pct = 100 * nh_correct / n if n > 0 else 0
    h_pct  = 100 * h_correct  / n if n > 0 else 0
    gain   = h_pct - nh_pct

    print(f"\n{'='*60}")
    print(f"=== GENERAL CIRCUIT EVAL: Rectifier ({n} prompts) ===")
    print(f"Model: {MODEL}")
    print(f"{'='*60}")
    print(f"No-Harness:  {nh_correct}/{n} ({nh_pct:.1f}%)")
    print(f"Harness i=1: {h_correct}/{n} ({h_pct:.1f}%)")
    gain_sign = "+" if gain >= 0 else ""
    print(f"Agent gain:  {gain_sign}{gain:.1f} pp")
    print()
    print("Per-prompt breakdown:")
    for nh, h in zip(no_harness_results, harness_results):
        idx = nh["prompt_idx"]
        short = nh["prompt"][:55].replace('\n', ' ')
        nh_label = "CORRECT" if nh["correct"] else "WRONG  "
        h_label  = "CORRECT" if h["correct"]  else "WRONG  "
        print(f"  [{idx:02d}] {short}...")
        print(f"        no-harness: {nh_label}  harness: {h_label}")
    print(f"{'='*60}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    prompts = RECTIFIER_PROMPTS
    system_prompt = load_system_prompt()

    print(f"General Circuit Eval — Rectifiers")
    print(f"Model: {MODEL}  |  Prompts: {len(prompts)}  |  Threshold: {SUCCESS_THRESHOLD}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # --- No-Harness path ---
    no_harness_results = run_no_harness(prompts, system_prompt)

    # --- Harness path ---
    harness_results = run_harness(prompts)

    # --- Summary ---
    print_summary(no_harness_results, harness_results)

    # --- Save results ---
    output = {
        "timestamp": datetime.now().isoformat(),
        "model": MODEL,
        "circuit_category": "rectifier",
        "num_prompts": len(prompts),
        "success_threshold": SUCCESS_THRESHOLD,
        "no_harness": {
            "correct": sum(1 for r in no_harness_results if r["correct"]),
            "total": len(no_harness_results),
            "accuracy": 100 * sum(1 for r in no_harness_results if r["correct"]) / len(no_harness_results),
            "results": no_harness_results,
        },
        "harness_i1": {
            "correct": sum(1 for r in harness_results if r["correct"]),
            "total": len(harness_results),
            "accuracy": 100 * sum(1 for r in harness_results if r["correct"]) / len(harness_results),
            "results": harness_results,
        },
    }

    out_path = Path(__file__).parent.parent / OUTPUT_FILE
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n[Saved results to {out_path}]")


if __name__ == "__main__":
    main()
