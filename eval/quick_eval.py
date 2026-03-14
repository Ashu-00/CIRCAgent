#!/usr/bin/env python3
"""
Quick test script for the SPICE Agent

The API key is loaded from agent/.env automatically.

Note: Uses retry logic with exponential backoff for rate-limited models.
If qwen/qwen3-coder:free is unavailable, it will retry after waiting.
"""

import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from agent import SpiceAgent

# Test prompts for each circuit type
TEST_PROMPTS = [
    # Filter
    "Design a low-pass filter with cutoff 1kHz.",
    # Amplifier  
    "Design a non-inverting amplifier with gain 20 dB.",
    # Oscillator
    "Design a Wien bridge oscillator with frequency 5kHz.",
    # Clipper
    "Design a positive clipper with clipping level 5V.",
    # Clamper
    "Design a positive clamper with input 5V peak.",
]

def main():
    print("=" * 60)
    print("SPICE AGENT QUICK TEST")
    print("=" * 60)
    print(f"\nTesting with {len(TEST_PROMPTS)} prompts (one per circuit type)")
    print("Max iterations: 3 (reduced for quick test)")
    print("\nNote: Rate-limited models will retry with exponential backoff")
    print()

    # Create agent with Ollama or OpenRouter support
    import os
    use_ollama = os.getenv("USE_OLLAMA", "1") == "1"

    if use_ollama:
        model = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:3b")
        agent = SpiceAgent(
            model=model,
            api_key="ollama",
            base_url="http://localhost:11434/v1",
            max_iterations=3,
            success_threshold=0.5,
            verbose=True,
        )
        print(f"Model: {model} (via Ollama)")
    else:
        model = os.getenv("OPENROUTER_MODEL", "google/gemma-3-4b-it:free")
        agent = SpiceAgent(
            model=model,
            max_iterations=3,
            success_threshold=0.5,
            verbose=True,
        )
        print(f"Model: {model} (via OpenRouter)")
    
    results = []
    
    for i, prompt in enumerate(TEST_PROMPTS, 1):
        print(f"\n\n{'#'*60}")
        print(f"# TEST {i}/{len(TEST_PROMPTS)}")
        print(f"{'#'*60}")
        
        output = agent.generate(prompt)
        
        results.append({
            "prompt": prompt,
            "success": output.success,
            "reward": output.reward,
            "iterations": output.iterations,
            "reason": output.final_reason,
        })
        
        # No rate limiting needed for local Ollama
        # if i < len(TEST_PROMPTS):
        #     print(f"\n[Waiting 15 seconds before next prompt to avoid rate limits...]")
        #     time.sleep(15)
    
    # Summary
    print("\n\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    for i, r in enumerate(results, 1):
        status = "✓" if r["success"] else "✗"
        print(f"\n{i}. {status} Reward: {r['reward']:.2f}, Iterations: {r['iterations']}")
        print(f"   Prompt: {r['prompt'][:50]}...")
        print(f"   Reason: {r['reason'][:60]}")
    
    # Overall stats
    success_count = sum(1 for r in results if r["success"])
    avg_reward = sum(r["reward"] for r in results) / len(results)
    
    print(f"\nOverall: {success_count}/{len(results)} successful ({success_count/len(results)*100:.0f}%)")
    print(f"Average reward: {avg_reward:.2f}")
    print("=" * 60)

if __name__ == "__main__":
    main()
