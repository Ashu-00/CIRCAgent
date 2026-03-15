# NEWLIFE — SPICE Netlist Generation Agent

An agentic system that generates SPICE netlists from natural language descriptions. The agent uses an iterative **PLAN → ACT → OBSERVE → EVALUATE → REFLECT → REFINE** loop, running a local or cloud LLM against an ngspice simulation backend to iteratively improve the generated circuit until it passes simulation.

Comes with a Streamlit GUI for interactive prompt-to-circuit visualization.

---

## Features

- **Natural language → SPICE netlist** for filters, amplifiers, oscillators, clippers, and clampers
- **Iterative refinement** — the agent diagnoses simulation failures and refines the netlist across up to N iterations
- **Streamlit GUI** — live agent step visualization, schematic diagram (schemdraw), component table, and LTSpice-compatible `.sp` download
- **Ollama support** — runs fully offline with local models (no API key needed)
- **Eval pipeline** — 150-prompt benchmark suite across 5 circuit types; results at 90% pass rate for `qwen2.5-coder:3b`

---

## Quick Start

### Prerequisites

```bash
sudo apt install ngspice
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5-coder:3b
```

### Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install openai numpy scipy pandas tqdm streamlit schemdraw matplotlib
```

### Run the GUI

```bash
streamlit run gui.py
```

Opens at `http://localhost:8501`. Type a prompt, select your backend (Ollama or OpenRouter), and click **Run Agent**.

### Run the CLI

```bash
# Single prompt (Ollama)
python run_agent.py --ollama --prompt "Design a low-pass filter with cutoff 1kHz"

# With more iterations
python run_agent.py --ollama --prompt "Design a Wien bridge oscillator at 5kHz" --max-iterations 5

# Cloud via OpenRouter
export OPENROUTER_KEY=sk-or-...
python run_agent.py --prompt "Design an inverting amplifier with gain 10"
```

---

## Project Structure

```
newlife/
├── gui.py                  # Streamlit GUI
├── gui_utils.py            # Netlist parser + schemdraw renderer
├── run_agent.py            # CLI entry point
├── circuit_utils.py        # Shared: netlist extraction, ngspice runner, reward calc
├── comparer.py             # CircuitComparator (ideal vs simulated)
├── SYSTEMPROMPT.md         # Expert SPICE designer persona for LLM prompts
│
├── agent/
│   ├── agent.py            # SpiceAgent — main orchestration loop
│   ├── actor.py            # NetlistActor — LLM API calls (OpenRouter / Ollama)
│   ├── planner.py          # CircuitPlanner — NL → structured plan + topology
│   ├── observer.py         # SimulationObserver — ngspice execution
│   ├── evaluator.py        # RewardEvaluator — tiered reward (0.0 → 0.05 → 0.50+)
│   ├── reflector.py        # FailureReflector — diagnoses failures, suggests fixes
│   └── memory.py           # AgentMemory — episode and iteration tracking
│
└── eval/
    ├── agent_test_suite.json       # 50-prompt test dataset
    ├── agent_test_suite_150.json   # 150-prompt test dataset (30 per type)
    ├── quick_eval.py               # Smoke test: 5 prompts
    ├── model_eval.py               # Single/multi-model eval with binary scoring
    ├── model_comparison.py         # Multi-model benchmark with per-type breakdown
    ├── agent_eval.py               # Single-shot vs multi-turn comparison
    ├── evaluation_harness.py       # Circuit-specific metric analysis
    ├── no_harness_eval.py          # Baseline evaluator (raw LLM, no agent)
    └── general_circuit_eval.py     # Eval for circuit types outside the 5 known types
```

---

## Supported Circuit Types

| Type | Subtypes |
|------|----------|
| Filter | low-pass, high-pass, band-pass |
| Amplifier | inverting, non-inverting, differential, instrumentation |
| Oscillator | Wien bridge, RC phase shift, LC, Colpitts, Hartley |
| Clipper | positive, negative, bilateral |
| Clamper | positive, negative |

---

## Eval Results

**Config:** 150 prompts (30 per type), 3 iterations max, `qwen2.5-coder:3b` via Ollama, success threshold ≥ 0.80

| Circuit Type | Accuracy |
|---|---|
| Filter | 77% |
| Amplifier | 90% |
| Oscillator | 83% |
| Clipper | 100% |
| Clamper | 100% |
| **Overall** | **90%** |

**Agent value-add (no harness → harness iter=3):**

| Model | No Harness | Harness iter=3 | Gain |
|---|---|---|---|
| qwen2.5-coder:3b | 80.7% | **90.0%** | +9.3pp |
| ministral-3:3b | 61.3% | **68.0%** | +6.7pp |
| qwen3.5:2b | 48.0% | **61.3%** | +13.3pp |

Full results in `eval_results_no_harness.json`.

---

## Agent Architecture

```
Input Prompt
    ↓
[PLAN]     CircuitPlanner  → CircuitPlan (type, topology, component values)
    ↓
[ACT]      NetlistActor    → LLM generates SPICE netlist
    ↓
[OBSERVE]  SimulationObserver → ngspice execution, captures output/errors
    ↓
[EVALUATE] RewardEvaluator → Tiered reward 0.0 / 0.05 / 0.50 / 0.50+
    ↓
[REFLECT]  FailureReflector → Diagnoses failure mode, suggests fixes
    ↓
[REFINE]   CircuitPlanner.refine() → Updated plan for next iteration
    ↓
Repeat until reward ≥ threshold OR max iterations reached
```

### Reward Tiers

| Tier | Reward | Condition |
|------|--------|-----------|
| 0 | 0.00 | No ` ```spice ` code block |
| 1 | 0.05 | Code block found but invalid/empty netlist |
| 2 | 0.50 | Netlist compiles in ngspice |
| 3 | 0.50+ | Simulation produces valid output |

---

## Configuration

### Ollama (recommended — offline, no API key)

```bash
python run_agent.py --ollama --model qwen2.5-coder:3b --prompt "..."
```

### OpenRouter (cloud)

```bash
# Set key in agent/.env:  OPENROUTER_KEY=sk-or-...
python run_agent.py --prompt "..." --model "meta-llama/llama-3.3-70b-instruct:free"
```

### Thinking models (Ollama)

Models like `qwen3.5:2b` that have a thinking mode must be called via the native Ollama API with `think: false`. The agent handles this automatically when `base_url` contains `11434`.

---

## License

Academic / research use. Final Year Project — not for production deployment.
