#!/usr/bin/env python3
"""
Multi-Model SPICE Agent Evaluation

Evaluates multiple OpenRouter models on the SPICE netlist generation task.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any

sys.path.insert(0, str(Path(__file__).parent.parent))

from agent import SpiceAgent


# Models to evaluate
MODELS_TO_EVALUATE = [
    "google/gemma-3-4b-it:free",       # Working, no system prompt
    "meta-llama/llama-3.3-70b-instruct:free",  # Working
    "arcee-ai/trinity-large-preview:free",     # Working
    "qwen/qwen3-4b:free",              # Rate limited but usable
    "qwen/qwen3-coder:free",           # Rate limited but usable  
    "qwen/qwen3-next-80b-a3b-instruct:free",  # Rate limited but usable
]


def load_test_suite(path: str) -> List[Dict[str, Any]]:
    """Load test suite from JSON file"""
    with open(path, 'r') as f:
        return json.load(f)


def run_model_evaluation(
    model: str,
    test_suite: List[Dict[str, Any]],
    api_key: str,
    max_iterations: int = 3,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Evaluate a single model on the test suite"""
    
    print(f"\n{'='*70}")
    print(f"Evaluating: {model}")
    print(f"{'='*70}")
    
    agent = SpiceAgent(
        model=model,
        api_key=api_key,
        max_iterations=max_iterations,
        success_threshold=0.5,
        verbose=verbose,
    )
    
    results = []
    stats = {
        "total": len(test_suite),
        "successful": 0,
        "rewards": [],
        "iterations": [],
        "by_type": {},
    }
    
    start_time = time.time()
    
    for i, item in enumerate(test_suite):
        prompt = item.get("prompt", "")
        circuit_type = item.get("circuit_type", "unknown")
        
        if verbose:
            print(f"\n[{i+1}/{len(test_suite)}] {circuit_type}: {prompt[:50]}...")
        
        try:
            output = agent.generate(prompt)
            
            result = {
                "id": item.get("id", f"item_{i}"),
                "prompt": prompt,
                "circuit_type": circuit_type,
                "success": output.success,
                "reward": output.reward,
                "iterations": output.iterations,
                "reason": output.final_reason,
                "netlist": output.netlist[:500] if output.netlist else None,
            }
            results.append(result)
            
            # Update stats
            if output.success:
                stats["successful"] += 1
            stats["rewards"].append(output.reward)
            stats["iterations"].append(output.iterations)
            
            # By type
            if circuit_type not in stats["by_type"]:
                stats["by_type"][circuit_type] = {"total": 0, "successful": 0, "rewards": []}
            stats["by_type"][circuit_type]["total"] += 1
            if output.success:
                stats["by_type"][circuit_type]["successful"] += 1
            stats["by_type"][circuit_type]["rewards"].append(output.reward)
            
        except Exception as e:
            print(f"  Error: {e}")
            results.append({
                "id": item.get("id", f"item_{i}"),
                "prompt": prompt,
                "circuit_type": circuit_type,
                "success": False,
                "reward": 0.0,
                "iterations": 0,
                "reason": f"Error: {str(e)}",
                "netlist": None,
            })
        
        # Rate limit handling - delay between requests
        if i < len(test_suite) - 1:
            time.sleep(12)  # 5 requests per minute to stay under rate limits
        
        # Progress
        if (i + 1) % 5 == 0:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed * 60
            print(f"  Progress: {i+1}/{len(test_suite)} ({rate:.1f} prompts/min)")
    
    elapsed = time.time() - start_time
    
    # Compile summary
    summary = {
        "model": model,
        "elapsed_seconds": elapsed,
        "prompts_per_minute": len(results) / (elapsed / 60) if elapsed > 0 else 0,
        "success_rate": stats["successful"] / stats["total"] if stats["total"] > 0 else 0,
        "average_reward": sum(stats["rewards"]) / len(stats["rewards"]) if stats["rewards"] else 0,
        "average_iterations": sum(stats["iterations"]) / len(stats["iterations"]) if stats["iterations"] else 0,
        "by_type": {},
    }
    
    for ctype, cstats in stats["by_type"].items():
        summary["by_type"][ctype] = {
            "total": cstats["total"],
            "successful": cstats["successful"],
            "success_rate": cstats["successful"] / cstats["total"] if cstats["total"] > 0 else 0,
            "average_reward": sum(cstats["rewards"]) / len(cstats["rewards"]) if cstats["rewards"] else 0,
        }
    
    return {
        "summary": summary,
        "results": results,
    }


def generate_report(all_results: Dict[str, Any], output_dir: str):
    """Generate human-readable comparison report"""
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Text report
    report_lines = [
        "=" * 80,
        "SPICE AGENT MULTI-MODEL EVALUATION REPORT",
        "=" * 80,
        f"Generated: {datetime.now().isoformat()}",
        "",
    ]
    
    # Overall comparison table
    report_lines.extend([
        "-" * 80,
        "OVERALL PERFORMANCE",
        "-" * 80,
        "",
        f"{'Model':<45} {'Success':<10} {'Avg Reward':<12} {'Avg Iter':<10}",
        "-" * 80,
    ])
    
    summaries = []
    for model, data in all_results.items():
        if "summary" in data:
            s = data["summary"]
            summaries.append((model, s))
            report_lines.append(
                f"{model:<45} {s['success_rate']*100:>6.1f}%    {s['average_reward']:>8.2f}      {s['average_iterations']:>6.2f}"
            )
    
    # Sort by success rate
    summaries.sort(key=lambda x: x[1]["success_rate"], reverse=True)
    
    report_lines.extend([
        "-" * 80,
        "",
        "RANKED BY SUCCESS RATE:",
    ])
    for i, (model, s) in enumerate(summaries, 1):
        report_lines.append(f"  {i}. {model}: {s['success_rate']*100:.1f}% success, {s['average_reward']:.2f} avg reward")
    
    # Per circuit type breakdown
    report_lines.extend([
        "",
        "-" * 80,
        "PERFORMANCE BY CIRCUIT TYPE",
        "-" * 80,
    ])
    
    circuit_types = ["filter", "amplifier", "oscillator", "clipper", "clamper"]
    
    for ctype in circuit_types:
        report_lines.extend([
            "",
            f"{ctype.upper()}:",
            f"{'Model':<45} {'Success':<10} {'Avg Reward':<12}",
            "-" * 70,
        ])
        
        for model, s in summaries:
            if ctype in s.get("by_type", {}):
                ct = s["by_type"][ctype]
                report_lines.append(
                    f"{model:<45} {ct['success_rate']*100:>6.1f}%    {ct['average_reward']:>8.2f}"
                )
    
    # Save text report
    report_path = output_path / "evaluation_report.txt"
    with open(report_path, 'w') as f:
        f.write('\n'.join(report_lines))
    
    print(f"\nText report saved to: {report_path}")
    
    # Save JSON results
    json_path = output_path / "evaluation_results.json"
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"JSON results saved to: {json_path}")
    
    return report_path


def main():
    parser = argparse.ArgumentParser(description="Multi-model SPICE agent evaluation")
    
    parser.add_argument(
        "--test-suite",
        type=str,
        default=str(Path(__file__).parent / "agent_test_suite.json"),
        help="Path to test suite JSON",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=None,
        help="Specific models to evaluate (default: all available)",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=3,
        help="Maximum refinement iterations per prompt",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit prompts per circuit type (for quick testing)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="model_comparison_results",
        help="Output directory for results",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed progress",
    )
    
    args = parser.parse_args()
    
    # Load API key
    env_path = Path(__file__).parent.parent / "agent" / ".env"
    api_key = None
    if env_path.exists():
        with open(env_path, 'r') as f:
            for line in f:
                if line.startswith('OPENROUTER_KEY'):
                    api_key = line.split('=', 1)[1].strip().strip('"\'')
                    break
    
    if not api_key:
        print("ERROR: Could not load API key from agent/.env")
        sys.exit(1)
    
    # Load test suite
    print(f"Loading test suite from: {args.test_suite}")
    test_suite = load_test_suite(args.test_suite)
    
    # Limit if requested
    if args.limit:
        from collections import defaultdict
        by_type = defaultdict(list)
        for item in test_suite:
            by_type[item["circuit_type"]].append(item)
        
        limited_suite = []
        for items in by_type.values():
            limited_suite.extend(items[:args.limit])
        
        test_suite = limited_suite
        print(f"Limited to {len(test_suite)} prompts ({args.limit} per type)")
    
    print(f"Total prompts: {len(test_suite)}")
    
    # Select models
    models = args.models if args.models else MODELS_TO_EVALUATE
    print(f"\nModels to evaluate: {len(models)}")
    for m in models:
        print(f"  - {m}")
    
    # Run evaluations
    all_results = {}
    
    for model in models:
        try:
            result = run_model_evaluation(
                model=model,
                test_suite=test_suite,
                api_key=api_key,
                max_iterations=args.max_iterations,
                verbose=args.verbose,
            )
            all_results[model] = result
            
            # Save intermediate results
            temp_path = Path(args.output_dir) / "intermediate_results.json"
            temp_path.parent.mkdir(parents=True, exist_ok=True)
            with open(temp_path, 'w') as f:
                json.dump(all_results, f, indent=2)
            
        except Exception as e:
            print(f"Error evaluating {model}: {e}")
            all_results[model] = {"error": str(e)}
    
    # Generate report
    generate_report(all_results, args.output_dir)
    
    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)
    print(f"Results directory: {args.output_dir}")


if __name__ == "__main__":
    main()
