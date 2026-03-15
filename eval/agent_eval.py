#!/usr/bin/env python3
"""
SPICE Agent Comprehensive Evaluation Script

Evaluates the agent's performance across all circuit types,
compares single-shot vs multi-turn generation, and generates
detailed analysis reports.

Usage:
    python agent_eval.py --dataset circuit_training_data.jsonl --limit 50
    python agent_eval.py --compare-models --limit 20
"""

import os
import sys
import json
import argparse
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from collections import defaultdict
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from agent import SpiceAgent
from evaluation_harness import evaluate_dataset as evaluate_with_harness


def load_dataset(dataset_path: str, limit: int = None, seed: int = 42) -> List[Dict[str, Any]]:
    """Load and optionally shuffle dataset"""
    import random
    random.seed(seed)
    
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    
    if path.suffix == ".jsonl":
        data = []
        with open(path, 'r') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
    else:
        with open(path, 'r') as f:
            data = json.load(f)
    
    # Shuffle for representative sampling
    random.shuffle(data)
    
    if limit:
        data = data[:limit]
    
    return data


class AgentEvaluator:
    """Comprehensive agent evaluation"""
    
    def __init__(
        self,
        model: str = "qwen/qwen3-4b:free",
        api_key: Optional[str] = None,
        output_dir: str = "agent_eval_results",
    ):
        self.model = model
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Results storage
        self.results = []
        self.metadata = {
            "model": model,
            "timestamp": datetime.now().isoformat(),
            "api_key_set": bool(self.api_key),
        }

    def evaluate_single_shot(
        self,
        dataset: List[Dict[str, Any]],
        max_iterations: int = 1,
    ) -> Dict[str, Any]:
        """Evaluate with single-shot generation (no refinement)"""
        print(f"\n{'='*70}")
        print("SINGLE-SHOT EVALUATION (max_iterations=1)")
        print(f"{'='*70}")
        
        agent = SpiceAgent(
            model=self.model,
            api_key=self.api_key,
            max_iterations=max_iterations,
            success_threshold=0.8,
            verbose=False,
        )
        
        return self._run_evaluation(agent, dataset, "single_shot")

    def evaluate_multi_turn(
        self,
        dataset: List[Dict[str, Any]],
        max_iterations: int = 5,
    ) -> Dict[str, Any]:
        """Evaluate with multi-turn refinement"""
        print(f"\n{'='*70}")
        print(f"MULTI-TURN EVALUATION (max_iterations={max_iterations})")
        print(f"{'='*70}")
        
        agent = SpiceAgent(
            model=self.model,
            api_key=self.api_key,
            max_iterations=max_iterations,
            success_threshold=0.8,
            verbose=False,
        )
        
        return self._run_evaluation(agent, dataset, "multi_turn")

    def _run_evaluation(
        self,
        agent: SpiceAgent,
        dataset: List[Dict[str, Any]],
        mode: str,
    ) -> Dict[str, Any]:
        """Run evaluation and collect results"""
        results = []
        stats = defaultdict(lambda: {
            "total": 0,
            "successful": 0,
            "rewards": [],
            "iterations": [],
        })
        
        start_time = time.time()
        
        for i, item in enumerate(dataset):
            prompt = item.get("prompt", "")
            circuit_type = item.get("circuit_type", "unknown")
            expected_params = item.get("parameters", {})
            
            # Generate
            output = agent.generate(prompt)
            
            # Store result
            result = {
                "prompt": prompt,
                "circuit_type": circuit_type,
                "expected_parameters": expected_params,
                "mode": mode,
                "success": output.success,
                "reward": output.reward,
                "iterations": output.iterations,
                "final_reason": output.final_reason,
                "netlist": output.netlist,
                "full_response": output.full_response,
            }
            results.append(result)
            
            # Update stats
            stats["overall"]["total"] += 1
            stats["overall"]["rewards"].append(output.reward)
            stats["overall"]["iterations"].append(output.iterations)
            if output.success:
                stats["overall"]["successful"] += 1
            
            stats[circuit_type]["total"] += 1
            stats[circuit_type]["rewards"].append(output.reward)
            stats[circuit_type]["iterations"].append(output.iterations)
            if output.success:
                stats[circuit_type]["successful"] += 1
            
            # Progress
            if (i + 1) % 10 == 0:
                elapsed = time.time() - start_time
                rate = (i + 1) / elapsed
                eta = (len(dataset) - i - 1) / rate if rate > 0 else 0
                print(f"  Progress: {i+1}/{len(dataset)} ({rate:.2f} prompts/min, ETA: {eta:.0f}s)")
        
        elapsed = time.time() - start_time
        
        # Compile summary
        summary = self._compile_summary(stats, elapsed, mode)
        
        # Store results
        self.results.extend(results)
        
        return {
            "mode": mode,
            "summary": summary,
            "results": results,
            "elapsed_seconds": elapsed,
        }

    def _compile_summary(
        self,
        stats: Dict,
        elapsed: float,
        mode: str,
    ) -> Dict[str, Any]:
        """Compile evaluation summary"""
        summary = {
            "mode": mode,
            "elapsed_seconds": elapsed,
            "prompts_per_minute": len(self.results) / (elapsed / 60) if elapsed > 0 else 0,
            "overall": {},
            "by_circuit_type": {},
        }
        
        # Overall stats
        overall = stats["overall"]
        if overall["total"] > 0:
            summary["overall"] = {
                "total": overall["total"],
                "successful": overall["successful"],
                "success_rate": overall["successful"] / overall["total"],
                "average_reward": sum(overall["rewards"]) / len(overall["rewards"]),
                "min_reward": min(overall["rewards"]),
                "max_reward": max(overall["rewards"]),
                "average_iterations": sum(overall["iterations"]) / len(overall["iterations"]),
            }
        
        # Per circuit type
        for ctype, cstats in stats.items():
            if ctype == "overall" or cstats["total"] == 0:
                continue
            
            summary["by_circuit_type"][ctype] = {
                "total": cstats["total"],
                "successful": cstats["successful"],
                "success_rate": cstats["successful"] / cstats["total"],
                "average_reward": sum(cstats["rewards"]) / len(cstats["rewards"]),
                "average_iterations": sum(cstats["iterations"]) / len(cstats["iterations"]),
            }
        
        return summary

    def compare_modes(
        self,
        dataset: List[Dict[str, Any]],
        single_shot_limit: int = None,
        multi_turn_limit: int = None,
    ) -> Dict[str, Any]:
        """Compare single-shot vs multi-turn performance"""
        print(f"\n{'='*70}")
        print("COMPARISON: Single-Shot vs Multi-Turn")
        print(f"{'='*70}")
        
        # Split dataset if limits differ
        if single_shot_limit and multi_turn_limit:
            single_shot_data = dataset[:single_shot_limit]
            multi_turn_data = dataset[single_shot_limit:single_shot_limit + multi_turn_limit]
        else:
            single_shot_data = dataset
            multi_turn_data = dataset
        
        # Run both evaluations
        single_shot_results = self.evaluate_single_shot(single_shot_data)
        multi_turn_results = self.evaluate_multi_turn(multi_turn_data)
        
        # Compare
        comparison = {
            "single_shot": single_shot_results["summary"],
            "multi_turn": multi_turn_results["summary"],
            "improvement": {},
        }
        
        # Calculate improvement
        ss = single_shot_results["summary"]["overall"]
        mt = multi_turn_results["summary"]["overall"]
        
        if ss and mt:
            comparison["improvement"] = {
                "success_rate_absolute": mt["success_rate"] - ss["success_rate"],
                "success_rate_relative": (
                    (mt["success_rate"] - ss["success_rate"]) / ss["success_rate"] * 100
                    if ss["success_rate"] > 0 else 0
                ),
                "reward_improvement": mt["average_reward"] - ss["average_reward"],
            }
        
        return comparison

    def evaluate_with_harness(
        self,
        results_data: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Evaluate generated netlists using the existing evaluation harness"""
        print(f"\n{'='*70}")
        print("EVALUATION WITH EXISTING HARNESS (new_evaluation.py)")
        print(f"{'='*70}")
        
        # Convert to harness format
        harness_data = []
        for r in results_data:
            item = {
                "category": r["circuit_type"],
                "prompt": r["prompt"],
                "output": r["full_response"],
                "model": f"agent_{self.model.replace('/', '_')}",
            }
            
            # Add expected values
            params = r.get("expected_parameters", {})
            if "cutoff_freq" in params:
                item["expected_value"] = params["cutoff_freq"]
                item["expected_frequency"] = params["cutoff_freq"]
            if "gain_db" in params:
                item["expected_value"] = params["gain_db"]
            if "freq_hz" in params:
                item["expected_frequency"] = params["freq_hz"]
            if "oscillator_type" in params:
                item["oscillator_type"] = params["oscillator_type"]
            
            harness_data.append(item)
        
        # Run evaluation
        output_path = str(self.output_dir / "harness_evaluation.json")
        harness_results = evaluate_with_harness(data=harness_data, op_path=output_path)
        
        return {
            "harness_results": harness_results,
            "output_path": output_path,
        }

    def save_results(self, filename: str = "evaluation_results.json"):
        """Save all results to JSON"""
        output_path = self.output_dir / filename
        
        data = {
            "metadata": self.metadata,
            "results": self.results,
        }
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"\nResults saved to: {output_path}")
        return output_path

    def generate_report(self, comparison: Dict[str, Any] = None):
        """Generate human-readable report"""
        report_lines = [
            "=" * 70,
            "SPICE AGENT EVALUATION REPORT",
            "=" * 70,
            "",
            f"Model: {self.metadata['model']}",
            f"Timestamp: {self.metadata['timestamp']}",
            "",
        ]
        
        if comparison:
            report_lines.extend([
                "-" * 70,
                "COMPARISON: Single-Shot vs Multi-Turn",
                "-" * 70,
                "",
                "Single-Shot Performance:",
            ])
            
            ss = comparison.get("single_shot", {})
            if ss.get("overall"):
                o = ss["overall"]
                report_lines.extend([
                    f"  Success Rate: {o['success_rate']*100:.1f}%",
                    f"  Average Reward: {o['average_reward']:.2f}",
                    f"  Total Prompts: {o['total']}",
                ])
            
            report_lines.extend(["", "Multi-Turn Performance:"])
            
            mt = comparison.get("multi_turn", {})
            if mt.get("overall"):
                o = mt["overall"]
                report_lines.extend([
                    f"  Success Rate: {o['success_rate']*100:.1f}%",
                    f"  Average Reward: {o['average_reward']:.2f}",
                    f"  Average Iterations: {o['average_iterations']:.2f}",
                    f"  Total Prompts: {o['total']}",
                ])
            
            report_lines.extend(["", "Improvement:"])
            imp = comparison.get("improvement", {})
            if imp:
                report_lines.extend([
                    f"  Success Rate: {imp.get('success_rate_absolute', 0)*100:+.1f}% (absolute)",
                    f"  Success Rate: {imp.get('success_rate_relative', 0):+.1f}% (relative)",
                    f"  Reward: {imp.get('reward_improvement', 0):+.2f}",
                ])
        
        # Per circuit type breakdown
        report_lines.extend([
            "",
            "-" * 70,
            "PERFORMANCE BY CIRCUIT TYPE",
            "-" * 70,
        ])
        
        circuit_types = set(r["circuit_type"] for r in self.results)
        for ctype in sorted(circuit_types):
            type_results = [r for r in self.results if r["circuit_type"] == ctype]
            if type_results:
                success_rate = sum(1 for r in type_results if r["success"]) / len(type_results) * 100
                avg_reward = sum(r["reward"] for r in type_results) / len(type_results)
                report_lines.extend([
                    f"\n{ctype.upper()}:",
                    f"  Count: {len(type_results)}",
                    f"  Success Rate: {success_rate:.1f}%",
                    f"  Average Reward: {avg_reward:.2f}",
                ])
        
        # Save report
        report_path = self.output_dir / "evaluation_report.txt"
        with open(report_path, 'w') as f:
            f.write("\n".join(report_lines))
        
        print(f"\nReport saved to: {report_path}")
        return report_path


def main():
    parser = argparse.ArgumentParser(
        description="Comprehensive SPICE Agent Evaluation"
    )
    
    # Data options
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(Path(__file__).parent.parent / "training" / "circuit_training_data.jsonl"),
        help="Path to dataset",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Limit number of prompts to evaluate",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling",
    )
    
    # Agent options
    parser.add_argument(
        "--model",
        type=str,
        default="qwen/qwen3-4b:free",
        help="OpenRouter model",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="OpenRouter API key",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=5,
        help="Maximum iterations for multi-turn",
    )
    
    # Evaluation options
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run comparison (single-shot vs multi-turn)",
    )
    parser.add_argument(
        "--single-shot-only",
        action="store_true",
        help="Run only single-shot evaluation",
    )
    parser.add_argument(
        "--multi-turn-only",
        action="store_true",
        help="Run only multi-turn evaluation",
    )
    parser.add_argument(
        "--with-harness",
        action="store_true",
        help="Also evaluate with existing harness",
    )
    
    # Output options
    parser.add_argument(
        "--output-dir",
        type=str,
        default="agent_eval_results",
        help="Output directory",
    )
    
    args = parser.parse_args()
    
    # Check API key
    api_key = args.api_key or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: OPENROUTER_API_KEY environment variable not set.")
        sys.exit(1)
    
    # Load dataset
    print(f"Loading dataset from: {args.dataset}")
    try:
        dataset = load_dataset(args.dataset, args.limit, args.seed)
        print(f"Loaded {len(dataset)} prompts")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    # Create evaluator
    evaluator = AgentEvaluator(
        model=args.model,
        api_key=api_key,
        output_dir=args.output_dir,
    )
    
    # Run evaluations
    comparison = None
    
    if args.compare:
        comparison = evaluator.compare_modes(dataset)
    elif args.single_shot_only:
        evaluator.evaluate_single_shot(dataset)
    elif args.multi_turn_only:
        evaluator.evaluate_multi_turn(dataset, max_iterations=args.max_iterations)
    else:
        # Default: compare
        comparison = evaluator.compare_modes(dataset)
    
    # Run with harness if requested
    if args.with_harness and evaluator.results:
        evaluator.evaluate_with_harness(evaluator.results)
    
    # Save results
    evaluator.save_results()
    
    # Generate report
    evaluator.generate_report(comparison)
    
    print(f"\n{'='*70}")
    print("EVALUATION COMPLETE")
    print(f"{'='*70}")
    print(f"Results directory: {evaluator.output_dir}")


if __name__ == "__main__":
    main()
