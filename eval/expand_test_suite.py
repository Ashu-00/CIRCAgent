#!/usr/bin/env python3
"""
Expand the agent evaluation test suite from 50 to 150 prompts.
Generates 30 prompts per circuit type using CircuitPromptGenerator.
Output: eval/agent_test_suite_150.json
"""
import sys
import json
from pathlib import Path

# Allow importing from training/ and project root
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "training"))

from generator import CircuitPromptGenerator

N_PER_TYPE = 30
OUTPUT_FILE = Path(__file__).parent / "agent_test_suite_150.json"
SEED = 99  # Different seed from training data (seed=42) to avoid overlap


def make_id(circuit_type: str, index: int) -> str:
    """Generate IDs matching existing test suite format: filter_001, amp_001, etc."""
    prefixes = {
        "filter": "filter",
        "amplifier": "amp",
        "oscillator": "osc",
        "clipper": "clip",
        "clamper": "clamp",
    }
    prefix = prefixes.get(circuit_type, circuit_type[:5])
    return f"{prefix}_{index + 1:03d}"


def main():
    gen = CircuitPromptGenerator(seed=SEED)

    generators = {
        "filter": gen._generate_filter_prompt,
        "amplifier": gen._generate_amplifier_prompt,
        "oscillator": gen._generate_oscillator_prompt,
        "clipper": gen._generate_clipper_prompt,
        "clamper": gen._generate_clamper_prompt,
    }

    dataset = []
    for circuit_type, generator_fn in generators.items():
        print(f"Generating {N_PER_TYPE} {circuit_type} prompts...")
        for i in range(N_PER_TYPE):
            entry = generator_fn()
            # Flatten to match agent_test_suite.json schema
            dataset.append({
                "id": make_id(circuit_type, i),
                "prompt": entry["prompt"],
                "circuit_type": entry["circuit_type"],
                "parameters": entry["parameters"],
            })

    with open(OUTPUT_FILE, "w") as f:
        json.dump(dataset, f, indent=2)

    print(f"\nSaved {len(dataset)} prompts to {OUTPUT_FILE}")
    by_type = {}
    for item in dataset:
        by_type[item["circuit_type"]] = by_type.get(item["circuit_type"], 0) + 1
    for ct, count in sorted(by_type.items()):
        print(f"  {ct}: {count}")


if __name__ == "__main__":
    main()
