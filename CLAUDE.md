# NEWLIFE — SPICE Netlist Generation Agent

## Project Overview

NEWLIFE is a Final Year Project (FYP) that builds an **agentic system** for generating SPICE netlists from natural language descriptions. The agent uses an iterative PLAN-ACT-OBSERVE-EVALUATE-REFLECT-REFINE loop to generate and improve circuit netlists via LLM APIs (OpenRouter/Ollama), with ngspice as the simulation backend.

> **Note:** The project started as an RL/GRPO fine-tuning experiment (see `training/`) but pivoted to the agentic approach. The agent architecture is complete in code but **has not been fully tested end-to-end**. Nothing has been validated in production yet.

---

## Project Structure

```
newlife/
├── agent/                      # Core agent system
│   ├── agent.py                # SpiceAgent — main PLAN-ACT-OBSERVE-EVALUATE-REFLECT-REFINE loop
│   ├── actor.py                # NetlistActor — calls LLM via OpenRouter/Ollama
│   ├── planner.py              # CircuitPlanner — parses specs, selects topology
│   ├── observer.py             # SimulationObserver — runs ngspice
│   ├── evaluator.py            # RewardEvaluator — tiered reward (0.0–1.0)
│   ├── reflector.py            # FailureReflector — diagnoses failures, suggests fixes
│   ├── memory.py               # AgentMemory — tracks episode/iteration history
│   ├── __init__.py
│   └── .env                    # API keys (not committed) — set OPENROUTER_KEY here
│
├── eval/                       # Evaluation scripts
│   ├── quick_eval.py           # Smoke test: 5 prompts, single model
│   ├── model_eval.py           # Single/multi-model evaluation with binary scoring
│   ├── model_comparison.py     # Full multi-model benchmark with per-type breakdown
│   ├── agent_eval.py           # Single-shot vs multi-turn comparison
│   ├── evaluation_harness.py   # Circuit-specific analysis (filter/gain/osc/clipper/clamper)
│   └── agent_test_suite.json   # 50-prompt test dataset (10 per circuit type)
│
├── training/                   # Old RL training artifacts (archived, not active)
│   ├── train.py                # GRPO training with GRPOTrainer
│   ├── generator.py            # Training data generation
│   ├── circuit_training_data.json/jsonl  # 500-prompt dataset
│   └── QWEN.md                 # Old project docs for Qwen/RL approach
│
├── circuit_utils.py            # Shared: netlist extraction, ngspice runner, reward calc
├── comparer.py                 # Shared: CircuitComparator (ideal vs simulated)
├── run_agent.py                # CLI entry point for the agent
└── SYSTEMPROMPT.md             # Expert SPICE designer persona used in LLM prompts
```

---

## Agent Architecture

```
Input Prompt
    ↓
[PLAN]    CircuitPlanner  → CircuitPlan (circuit type, topology, component values)
    ↓
[ACT]     NetlistActor    → LLM generates SPICE netlist via OpenRouter API
    ↓
[OBSERVE] SimulationObserver → ngspice execution, captures output/errors
    ↓
[EVALUATE] RewardEvaluator  → Tiered reward (0.0 / 0.05 / 0.50 / 0.50+)
    ↓
[REFLECT] FailureReflector  → Diagnoses failure mode, suggests specific fixes
    ↓
[REFINE]  CircuitPlanner.refine() + memory context → updated plan for next iteration
    ↓
Repeat until reward >= success_threshold OR max_iterations reached
```

### Reward Tiers

| Tier | Reward | Condition |
|------|--------|-----------|
| 0 | 0.00 | No `\`\`\`spice` code block found |
| 1 | 0.05 | Code block found but invalid/empty netlist |
| 2 | 0.50 | Netlist compiles in ngspice |
| 3 | 0.50+ | Simulation produces valid output |

---

## Supported Circuit Types

| Type | Subtypes | Key Parameters |
|------|----------|----------------|
| Filter | low-pass, high-pass, band-pass | cutoff_freq, passband_gain_db |
| Amplifier | inverting, non-inverting, differential, instrumentation | gain_db, f_low, f_high |
| Oscillator | Wien bridge, RC phase shift, LC, Colpitts, Hartley | freq_hz, v_peak |
| Clipper | positive, negative, bilateral | clip_voltage, direction |
| Clamper | positive, negative | v_in_peak, clamp_level |

---

## Setup

### Prerequisites

- Python 3.12+
- ngspice: `sudo apt install ngspice`
- Ollama (recommended for local use): `curl -fsSL https://ollama.com/install.sh | sh`
- Local model: `ollama pull qwen2.5-coder:3b` (~2GB, fits in 4GB VRAM)
- Or OpenRouter API key (cloud): set in `agent/.env` as `OPENROUTER_KEY=sk-or-...`

### Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install openai numpy scipy pandas tqdm datasets
```

---

## Running the Agent

### Local Ollama (recommended — no API key needed)

```bash
# Single prompt
python run_agent.py --ollama --prompt "Design a low-pass filter with cutoff 1kHz"

# With more iterations
python run_agent.py --ollama --prompt "Design a Wien bridge oscillator at 5kHz" --max-iterations 5

# Custom Ollama model
python run_agent.py --ollama --model "qwen2.5-coder:3b" --prompt "..."

# Batch mode from test suite
python run_agent.py --ollama --dataset eval/agent_test_suite.json --limit 10
```

### Cloud via OpenRouter

```bash
# Single prompt (from project root)
python run_agent.py --prompt "Design a low-pass filter with cutoff 1kHz"

# With specific model and more iterations
python run_agent.py --prompt "Design a Wien bridge oscillator at 5kHz" \
    --model "meta-llama/llama-3.3-70b-instruct:free" --iterations 5

# Export results
python run_agent.py --prompt "..." --output results.json
```

---

## Running Evaluations

All eval scripts must be run from the **project root**:

```bash
# Quick smoke test (5 prompts, Ollama by default)
python eval/quick_eval.py                        # uses USE_OLLAMA=1 env var by default
USE_OLLAMA=0 python eval/quick_eval.py           # use OpenRouter instead

# Full 50-prompt eval via Ollama
python eval/model_eval.py --ollama --models "qwen2.5-coder:3b" --data test_suite --delay 0

# Evaluate specific OpenRouter models (binary scoring)
python eval/model_eval.py --models "google/gemma-3-4b-it:free,qwen/qwen3-4b:free"

# Full 50-prompt test suite comparison across 6 models
python eval/model_comparison.py

# Single-shot vs multi-turn comparison
python eval/agent_eval.py --limit 20

# With harness (circuit-specific metric analysis)
python eval/agent_eval.py --limit 20 --with-harness
```

---

## Key Files to Understand First

If you're new to this codebase, read in this order:
1. `agent/agent.py` — the main loop
2. `agent/actor.py` — how LLM calls are made
3. `circuit_utils.py` — shared reward/simulation utilities
4. `agent/evaluator.py` — how rewards are calculated
5. `eval/quick_eval.py` — how to run a quick test

---

## Current Status

### Done
- [x] Full agent loop: `SpiceAgent` with PLAN-ACT-OBSERVE-EVALUATE-REFLECT-REFINE
- [x] `CircuitPlanner` — natural language → structured plan with topology and component values
- [x] `NetlistActor` — OpenRouter API calls with retry/backoff, Ollama support
- [x] `SimulationObserver` — ngspice execution with timeout, error extraction (uses per-run temp files)
- [x] `RewardEvaluator` — tiered reward (0.0 → 0.05 → 0.50 → 0.50+)
- [x] `FailureReflector` — failure mode diagnosis with circuit-type-specific checks
- [x] `AgentMemory` — episode and iteration tracking, mistake prevention
- [x] `CircuitComparator` — frequency/time-domain comparison of ideal vs simulated
- [x] `eval/evaluation_harness.py` — filter cutoff, gain, oscillator freq, clipper/clamper analysis
- [x] `run_agent.py` — CLI entry point with `--ollama` flag for local inference
- [x] `eval/agent_test_suite.json` — 50-prompt test dataset
- [x] `SYSTEMPROMPT.md` — expert SPICE persona
- [x] **End-to-end tested** — full agent loop validated locally with Ollama + ngspice
- [x] **Evaluation pipeline** — `quick_eval.py` and `model_eval.py` both run successfully

### Not Done / Needs Work
- [ ] **Reward tier 3+** — `calculate_tiered_reward()` calls ngspice but the similarity scoring
      against ideal circuits (`CircuitComparator`) is not wired into the main reward path
- [ ] **`CircuitPlanner` accuracy** — component value formulas need verification against
      known-correct netlists (oscillators especially generate invalid netlists)
- [ ] **`comparer.py` integration** — `CircuitComparator` is built but not used by
      `RewardEvaluator`; full similarity-based reward (tier 3+) is incomplete
- [ ] **Filter accuracy on harder prompts** — filter dropped to 77% on 150-prompt suite
      (band-pass and high-gain active filters fail); add active filter examples to SYSTEMPROMPT

---

## Eval Results

**Model:** `qwen2.5-coder:3b` via Ollama (local, 4GB VRAM laptop)
**Date:** 2026-03-14
**Config:** 150 prompts (30 per type), 3 iterations max, success threshold ≥ 0.80

| Circuit Type | v1 (baseline) | v3 (50-prompt) | v4 (150-prompt) | Notes |
|---|---|---|---|---|
| Filter | 90% | **100%** | **77%** | Slight drop on harder generated prompts |
| Amplifier | 20% | **90%** | **90%** | Stable |
| Oscillator | 0% | **90%** | **83%** | Stable |
| Clipper | 0% | **100%** | **100%** | Perfect |
| Clamper | 10% | **10%** | **100%** | Fixed: two root-cause bugs |
| **Overall** | **24%** (0.49) | **74%** (0.70) | **90%** (0.75) | 150 prompts, threshold ≥ 0.80 |

**What improved v4 (clamper fix):**
1. `circuit_utils.py`: `'amp' in 'clamper'` substring match caused clampers to get AC
   analysis instead of transient — fixed by reordering normalization to check 'clamper' first
2. `SYSTEMPROMPT.md`: floating `vout` node in both clamper examples (`RL vmid vout 10k`
   → `RL vout 0 100k`); renamed `vmid` → `vout` throughout
3. `agent/actor.py`: added explicit C1/D1/RL topology hint in clamper prompt
4. `agent/reflector.py`: added specific node and diode orientation hints for clampers

**What improved v3 (earlier fixes):**
1. Few-shot examples in `SYSTEMPROMPT.md` for all 5 circuit types
2. Auto-inject `.model DGENERIC D` for diode circuits (clippers/clampers)
3. Oscillator IC injection (`.ic V(node)=0.1`) on capacitor nodes to kick-start VCVS
4. Fixed evaluator: flat-at-nonzero (ideal amplifier) now correctly counts as success
5. Topology hints in actor prompts (VCVS op-amp, no Vin for oscillators, diode model)

**Remaining gap:** Filter (77%) drops on the 150-prompt suite's harder generated prompts
(band-pass, high-gain active). Next steps: add active filter examples to SYSTEMPROMPT
or investigate the specific failing cases.

---

## Known Issues / Gotchas

1. ~~**`output.dat` collision**~~ — fixed: `SimulationObserver` uses `tempfile.TemporaryDirectory()`
   so each run gets its own isolated directory. Concurrent evals are safe.

2. **`eval_openrouter.py` was deleted** — it imported from `train.py` which moved to
   `training/`. Its functionality is covered by `eval/model_eval.py`.

3. **API rate limits** — free-tier OpenRouter models (especially Qwen) hit rate limits fast.
   The agent has retry with exponential backoff but long delays may be needed between prompts.

4. **Gemma models don't support system prompts** — `actor.py` handles this specifically;
   system prompt content is prepended to the user message instead.

5. **ngspice must be on PATH** — install with `sudo apt install ngspice`. The evaluator
   will return Tier 0/1 rewards if ngspice is not found.

---

## Development Notes

- Run everything from the **project root** — eval scripts use `sys.path.insert(0, parent)` to find `agent/` and `circuit_utils.py`
- API key goes in `agent/.env` as `OPENROUTER_KEY=...`
- Prefer `circuit_utils.py` functions over reimplementing netlist/simulation logic
- Add new circuit types by extending `CircuitPlanner._select_topology()` and updating `generator.py` if generating training data
