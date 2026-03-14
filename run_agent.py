#!/usr/bin/env python3
"""
SPICE Agent CLI - Run the agent on a dataset

Usage:
    python run_agent.py --dataset circuit_training_data.jsonl --limit 20
    python run_agent.py --prompt "Design a low-pass filter with cutoff 1kHz"
    python run_agent.py --model qwen/qwen3-4b:free --max-iterations 5
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any

# Add current directory to path
sys.path.insert(0, os.getcwd())

from agent import SpiceAgent
from agent.planner import CircuitPlanner


def setup_logging(verbose: bool = False):
    """Configure logging"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=level,
    )


def load_dataset(dataset_path: str, limit: int = None) -> List[Dict[str, Any]]:
    """Load dataset from JSON or JSONL file"""
    path = Path(dataset_path)
    
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    
    data = []
    
    if path.suffix == ".jsonl":
        with open(path, 'r') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
    else:
        with open(path, 'r') as f:
            data = json.load(f)
    
    if limit:
        data = data[:limit]
    
    return data


def run_single_prompt(agent: SpiceAgent, prompt: str, output_file: str = None):
    """Run agent on a single prompt"""
    print(f"\n{'='*70}")
    print(f"PROMPT: {prompt}")
    print(f"{'='*70}")
    
    # Generate
    output = agent.generate(prompt)
    
    # Print results
    print(f"\n{'='*70}")
    print("RESULTS")
    print(f"{'='*70}")
    print(f"Success: {output.success}")
    print(f"Iterations: {output.iterations}")
    print(f"Final Reward: {output.reward:.2f}")
    print(f"Reason: {output.final_reason}")
    
    if output.netlist:
        print(f"\nGenerated Netlist ({len(output.netlist)} chars):")
        print("-"*40)
        # Print first 500 chars of netlist
        netlist_preview = output.netlist[:500]
        print(netlist_preview)
        if len(output.netlist) > 500:
            print(f"... ({len(output.netlist) - 500} more characters)")
    
    # Save if requested
    if output_file:
        result = {
            "prompt": prompt,
            "output": output.to_dict(),
        }
        with open(output_file, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"\nResults saved to: {output_file}")
    
    return output


def run_batch(
    agent: SpiceAgent,
    dataset: List[Dict[str, Any]],
    output_file: str,
):
    """Run agent on a batch of prompts"""
    print(f"\n{'='*70}")
    print(f"Running agent on {len(dataset)} prompts")
    print(f"Output will be saved to: {output_file}")
    print(f"{'='*70}")
    
    results = []
    stats = {
        "total": len(dataset),
        "successful": 0,
        "total_iterations": 0,
        "rewards": [],
        "circuit_types": {},
    }
    
    for i, item in enumerate(dataset):
        # Handle both dict and string prompts
        if isinstance(item, dict):
            prompt = item.get("prompt", "")
            circuit_type = item.get("circuit_type", "unknown")
        else:
            prompt = str(item)
            circuit_type = "unknown"
        
        print(f"\n\n>>> Prompt {i+1}/{len(dataset)}")
        
        # Generate
        output = agent.generate(prompt)
        
        # Collect results
        result = {
            "prompt": prompt,
            "circuit_type": circuit_type,
            "output": output.to_dict(),
            "iterations": output.iterations,
            "success": output.success,
            "reward": output.reward,
        }
        results.append(result)
        
        # Update stats
        if output.success:
            stats["successful"] += 1
        stats["total_iterations"] += output.iterations
        stats["rewards"].append(output.reward)
        
        if circuit_type not in stats["circuit_types"]:
            stats["circuit_types"][circuit_type] = {"total": 0, "successful": 0}
        stats["circuit_types"][circuit_type]["total"] += 1
        if output.success:
            stats["circuit_types"][circuit_type]["successful"] += 1
        
        # Save intermediate results
        if (i + 1) % 5 == 0 or (i + 1) == len(dataset):
            save_intermediate_results(results, stats, output_file)
    
    # Print final statistics
    print_final_statistics(stats)
    
    return results, stats


def save_intermediate_results(results: list, stats: dict, output_file: str):
    """Save intermediate results during batch processing"""
    summary = {
        "processed": len(results),
        "successful": stats["successful"],
        "success_rate": stats["successful"] / len(results) if results else 0,
        "average_reward": sum(stats["rewards"]) / len(stats["rewards"]) if stats["rewards"] else 0,
        "average_iterations": stats["total_iterations"] / len(results) if results else 0,
        "circuit_types": stats["circuit_types"],
        "results": results,
    }
    
    # Save to file
    temp_file = output_file.replace(".json", "_partial.json")
    with open(temp_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n[Intermediate results saved to: {temp_file}]")


def print_final_statistics(stats: dict):
    """Print final statistics"""
    print(f"\n{'='*70}")
    print("FINAL STATISTICS")
    print(f"{'='*70}")
    
    print(f"\nOverall:")
    print(f"  Total prompts: {stats['total']}")
    print(f"  Successful: {stats['successful']} ({stats['successful']/stats['total']*100:.1f}%)")
    print(f"  Average reward: {sum(stats['rewards'])/len(stats['rewards']):.2f}")
    print(f"  Average iterations: {stats['total_iterations']/stats['total']:.2f}")
    
    print(f"\nBy Circuit Type:")
    for ctype, cstats in sorted(stats["circuit_types"].items()):
        rate = cstats["successful"] / cstats["total"] * 100 if cstats["total"] > 0 else 0
        print(f"  {ctype}: {cstats['successful']}/{cstats['total']} ({rate:.1f}%)")


def main():
    parser = argparse.ArgumentParser(
        description="Run SPICE agent on dataset or single prompt"
    )
    
    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--dataset",
        type=str,
        help="Path to dataset JSON/JSONL file",
    )
    input_group.add_argument(
        "--prompt",
        type=str,
        help="Single prompt to evaluate",
    )
    
    # Agent configuration
    parser.add_argument(
        "--model",
        type=str,
        default="qwen/qwen3-4b:free",
        help="OpenRouter model (default: qwen/qwen3-4b:free)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="OpenRouter API key (or set OPENROUTER_API_KEY env var)",
    )
    parser.add_argument(
        "--ollama",
        action="store_true",
        help="Use local Ollama instead of OpenRouter (sets base_url and skips API key requirement)",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default="http://localhost:11434/v1",
        help="Ollama API base URL (default: http://localhost:11434/v1)",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=5,
        help="Maximum refinement iterations (default: 5)",
    )
    parser.add_argument(
        "--success-threshold",
        type=float,
        default=0.8,
        help="Success threshold 0.0-1.0 (default: 0.8)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="LLM temperature (default: 0.2)",
    )
    
    # Execution options
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of prompts to process",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="agent_results.json",
        help="Output file for results (default: agent_results.json)",
    )
    parser.add_argument(
        "--no-sim",
        action="store_true",
        help="Skip simulation (faster, heuristic-only rewards)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce output verbosity",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    
    args = parser.parse_args()
    
    # Setup
    setup_logging(args.verbose)
    
    # Configure API backend
    if args.ollama:
        api_key = "ollama"
        base_url = args.ollama_url
        if not args.model or args.model == "qwen/qwen3-4b:free":
            # Override default OpenRouter model with local model
            args.model = "qwen2.5-coder:3b"
    else:
        api_key = args.api_key or os.getenv("OPENROUTER_API_KEY")
        base_url = None
        if not api_key:
            print("Error: OPENROUTER_API_KEY environment variable not set.")
            print("Set it with: export OPENROUTER_API_KEY=your_key_here")
            print("Or use --ollama for local inference.")
            sys.exit(1)
    
    # Create agent
    agent = SpiceAgent(
        model=args.model,
        api_key=api_key,
        max_iterations=args.max_iterations,
        success_threshold=args.success_threshold,
        temperature=args.temperature,
        run_simulation=not args.no_sim,
        verbose=not args.quiet,
        base_url=base_url,
    )
    
    # Run
    if args.prompt:
        # Single prompt mode
        run_single_prompt(agent, args.prompt, args.output)
    else:
        # Batch mode
        try:
            dataset = load_dataset(args.dataset, args.limit)
        except FileNotFoundError as e:
            print(f"Error: {e}")
            sys.exit(1)
        
        run_batch(agent, dataset, args.output)
    
    print(f"\nDone! Results saved to: {args.output}")


if __name__ == "__main__":
    main()
