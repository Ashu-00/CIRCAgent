# Local Ollama Agent Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the SPICE netlist agent run fully locally using Ollama with `qwen2.5-coder:3b`, and produce evaluation numbers.

**Architecture:** Add an `--ollama` flag to `run_agent.py` that auto-configures `base_url` and `api_key` for Ollama's OpenAI-compatible API. Fix `actor.py` to accept `"ollama"` as a valid API key. Update eval scripts with the same flag. Run the loop, find bugs, fix them. Run eval for numbers.

**Tech Stack:** Python 3.12, Ollama (OpenAI-compatible API at `http://localhost:11434/v1`), ngspice-42, `qwen2.5-coder:3b`

---

## Chunk 1: Ollama wiring + smoke test

### Task 1: Pull the model

**Files:**
- No code changes — shell command only

- [ ] **Step 1: Pull qwen2.5-coder:3b**

```bash
ollama pull qwen2.5-coder:3b
```

Expected: Model downloads (~2GB). Verify with `ollama list`.

- [ ] **Step 2: Verify the model responds**

```bash
ollama run qwen2.5-coder:3b "Write a hello world in Python" --nowordwrap
```

Expected: Prints Python code. Exit with Ctrl+D.

---

### Task 2: Verify actor.py needs no change

**Files:**
- Read only: `agent/actor.py` (lines 113–161)

`run_agent.py` will pass `api_key="ollama"` explicitly when `--ollama` is used (Task 3), which satisfies `actor.py`'s key check without any modification to `actor.py`. This task confirms that before proceeding.

- [ ] **Step 1: Confirm actor.py key check is satisfied by caller**

```bash
cd /home/ashed/Documents/Fyp/newlife
grep -n "if not self.api_key\|raise ValueError" agent/actor.py
```

Expected: The raise is conditional on `not self.api_key`. Since Task 3 passes `api_key="ollama"`, the condition is never triggered. No change needed to `actor.py`.

- [ ] **Step 2: Skip this task if confirmed — proceed to Task 3**

---

### Task 3: Add --ollama flag to run_agent.py

**Files:**
- Modify: `run_agent.py`

- [ ] **Step 1: Add --ollama argument to the argparse block**

Find the argument parser section (around line 205+). After the existing `--api-key` argument, add:

```python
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
```

- [ ] **Step 2: Replace the hard API key check with an Ollama-aware check**

Find this block (around line 289):

```python
    # Check API key
    api_key = args.api_key or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: OPENROUTER_API_KEY environment variable not set.")
        print("Set it with: export OPENROUTER_API_KEY=your_key_here")
        sys.exit(1)
```

Replace with:

```python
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
```

- [ ] **Step 3: Pass base_url to SpiceAgent constructor**

Find the SpiceAgent instantiation (around line 297):

```python
    agent = SpiceAgent(
        model=args.model,
        api_key=api_key,
        max_iterations=args.max_iterations,
        success_threshold=args.success_threshold,
        temperature=args.temperature,
        run_simulation=not args.no_sim,
        verbose=not args.quiet,
    )
```

Replace with:

```python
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
```

- [ ] **Step 4: Verify the diff looks right**

```bash
cd /home/ashed/Documents/Fyp/newlife
grep -n "ollama\|base_url\|api_key" run_agent.py
```

Expected: `--ollama` flag, `base_url` variable, and `base_url=base_url` in the constructor call.

---

### Task 4: First smoke test

- [ ] **Step 1: Run a single prompt with Ollama**

```bash
cd /home/ashed/Documents/Fyp/newlife
python run_agent.py --ollama --prompt "Design a low-pass filter with cutoff 1kHz" --max-iterations 2
```

Expected: Agent runs PLAN → ACT → OBSERVE → EVALUATE loop and prints a netlist. Look for any Python exceptions.

- [ ] **Step 2: If it crashes, read the error and fix it**

Common issues to expect:
- Import errors (missing module on path)
- `reflector.diagnose()` called with wrong args (line 337 in `agent.py` — `reflector.diagnose(eval_result)` missing `sim_result` and `circuit_type`)
- ngspice path issues (verify with `which ngspice`)

Fix whatever error appears, then re-run until the loop completes.

- [ ] **Step 3: Commit working Ollama wiring**

```bash
cd /home/ashed/Documents/Fyp/newlife
git init  # if not already a repo
git add agent/actor.py run_agent.py
git commit -m "feat: add --ollama flag for local inference via Ollama API"
```

---

## Chunk 2: Bug fixes from smoke test

### Task 5: Fix reflector.diagnose() signature mismatch

**Files:**
- Modify: `agent/agent.py` (line 267–271)
- Modify: `agent/agent.py` (line 337)

The `reflector.diagnose()` call in the main loop (line 267) passes `eval_result`, `sim_result`, and `circuit_type`. But the call in `_get_feedback_for_iteration` (line 337) only passes `eval_result`. Check the reflector's actual signature and make both call sites match.

- [ ] **Step 1: Check reflector.diagnose() signature**

```bash
cd /home/ashed/Documents/Fyp/newlife
grep -n "def diagnose" agent/reflector.py
```

Note the exact parameters.

- [ ] **Step 2: Fix the call in _get_feedback_for_iteration if mismatched**

In `agent/agent.py` around line 337, the call is:
```python
        diagnosis = self.reflector.diagnose(eval_result)
```

If the signature requires `sim_result` and `circuit_type`, fix to:
```python
        diagnosis = self.reflector.diagnose(
            eval_result=eval_result,
            sim_result=None,
            circuit_type=plan.circuit_type if self.current_plan else "",
        )
```

But first confirm what the signature actually is before changing anything.

- [ ] **Step 3: Re-run smoke test to confirm fixed**

```bash
cd /home/ashed/Documents/Fyp/newlife
python run_agent.py --ollama --prompt "Design a low-pass filter with cutoff 1kHz" --max-iterations 3
```

Expected: Runs 3 iterations without Python exceptions. May still get low rewards — that's OK for now.

- [ ] **Step 4: Commit bug fixes**

```bash
git add agent/agent.py agent/reflector.py
git commit -m "fix: correct reflector.diagnose() call site in _get_feedback_for_iteration"
```

---

### Task 6: Fix any remaining runtime bugs

This task is intentionally open-ended — the smoke test will reveal other bugs. Common ones to watch for:

- [ ] **Step 1: Run with --verbose to see full output**

```bash
cd /home/ashed/Documents/Fyp/newlife
python run_agent.py --ollama --prompt "Design a Wien bridge oscillator at 5kHz" --max-iterations 2 --verbose 2>&1 | tee /tmp/agent_run.log
```

- [ ] **Step 2: Check the log for errors**

```bash
grep -i "error\|exception\|traceback" /tmp/agent_run.log
```

Fix any errors found. Common suspects:
- `circuit_utils.py` import issues (missing `sys.path` setup in observer/evaluator)
- ngspice timeout issues (oscillators can be slow — increase `timeout_ms` in observer)
- `wrdata` command failures in ngspice (check ngspice version supports it)

- [ ] **Step 3: Run all 5 circuit types once**

```bash
for prompt in \
  "Design a low-pass filter with cutoff 1kHz" \
  "Design a non-inverting amplifier with gain 20 dB" \
  "Design a Wien bridge oscillator at 5kHz" \
  "Design a positive clipper with clipping level 5V" \
  "Design a positive clamper with input 5V peak"; do
  echo "=== $prompt ==="
  python run_agent.py --ollama --prompt "$prompt" --max-iterations 1 --quiet
  echo ""
done
```

Expected: All 5 complete without Python crashes (reward may be low).

- [ ] **Step 4: Commit any additional fixes**

```bash
git add -p  # stage only relevant changes
git commit -m "fix: resolve runtime errors in agent loop"
```

---

## Chunk 3: Eval scripts + numbers

### Task 7: Fix quick_eval.py for Ollama

**Files:**
- Modify: `eval/quick_eval.py`

Currently `quick_eval.py` hardcodes `google/gemma-3-4b-it:free` and relies on the `.env` API key. We need to make it work with Ollama.

- [ ] **Step 1: Add Ollama support to quick_eval.py**

Replace the `SpiceAgent` instantiation block (around line 42):

```python
    agent = SpiceAgent(
        model="google/gemma-3-4b-it:free",
        max_iterations=3,
        success_threshold=0.5,
        verbose=True,
    )
```

With:

```python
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
```

Also remove the `time.sleep(15)` delay (line 68) — no rate limits with local inference:

```python
        # No delay needed for local Ollama
        # if i < len(TEST_PROMPTS):
        #     time.sleep(15)
```

- [ ] **Step 2: Run quick_eval.py**

```bash
cd /home/ashed/Documents/Fyp/newlife
python eval/quick_eval.py 2>&1 | tee /tmp/quick_eval.log
```

Expected: 5 prompts run, summary table printed with rewards. Note down the numbers.

- [ ] **Step 3: Commit**

```bash
git add eval/quick_eval.py
git commit -m "feat: add Ollama support to quick_eval.py"
```

---

### Task 8: Verify model_eval.py already has Ollama support

**Files:**
- Read only: `eval/model_eval.py`

`model_eval.py` already has `--ollama`, `--ollama-base-url`, and `--ollama-api-key` flags. This task confirms they work correctly before running the full eval.

- [ ] **Step 1: Confirm existing Ollama flags**

```bash
cd /home/ashed/Documents/Fyp/newlife
grep -n "ollama\|base_url" eval/model_eval.py | head -20
```

Expected: Flags `--ollama`, `--ollama-base-url`, `--ollama-api-key` are present in argparse. The `evaluate_model()` function accepts and passes `base_url`.

- [ ] **Step 2: Run a mini eval (10 prompts) to verify it works**

```bash
cd /home/ashed/Documents/Fyp/newlife
python eval/model_eval.py --ollama --models "qwen2.5-coder:3b" --limit 10 2>&1 | tee /tmp/model_eval.log
```

Expected: Runs 10 prompts via Ollama, prints per-circuit-type success rates.

- [ ] **Step 3: Fix any issues found and commit if changes were needed**

```bash
git add eval/model_eval.py
git commit -m "fix: correct Ollama flag wiring in model_eval.py"
```

---

### Task 9: Run full 50-prompt eval for final numbers

- [ ] **Step 1: Run the full test suite**

```bash
cd /home/ashed/Documents/Fyp/newlife
python eval/model_eval.py --ollama --models "qwen2.5-coder:3b" --output eval_results_qwen25coder3b.json 2>&1 | tee /tmp/full_eval.log
```

This may take 20–30 minutes. If it's too slow, limit to 25 prompts with `--limit 25`.

- [ ] **Step 2: Extract and record the numbers**

```bash
tail -30 /tmp/full_eval.log
```

Record:
- Overall success rate (reward >= 0.5)
- Per circuit type breakdown
- Average reward
- Average iterations

---

### Task 10: Update CLAUDE.md

**Files:**
- Modify: `CLAUDE.md`

- [ ] **Step 1: Update the Setup section**

Add to the Prerequisites section:

```markdown
- Ollama: `curl -fsSL https://ollama.com/install.sh | sh`
- Local model: `ollama pull qwen2.5-coder:3b`
```

- [ ] **Step 2: Update Running the Agent section**

Add Ollama examples:

```markdown
## Running with Local Ollama (Recommended for offline use)

```bash
# Single prompt
python run_agent.py --ollama --prompt "Design a low-pass filter with cutoff 1kHz"

# With more iterations
python run_agent.py --ollama --prompt "Design a Wien bridge oscillator at 5kHz" --iterations 5

# Batch eval
python eval/quick_eval.py       # uses Ollama by default (USE_OLLAMA=1)
python eval/model_eval.py --ollama --limit 10
```
```

- [ ] **Step 3: Update Current Status section**

Mark the following as done:
- End-to-end testing (once Task 6 is complete)
- Evaluation pipeline (once Task 9 is complete)

Add a new "Eval Results" section with the numbers from Task 9.

- [ ] **Step 4: Commit CLAUDE.md**

```bash
git add CLAUDE.md
git commit -m "docs: update CLAUDE.md with Ollama setup and eval results"
```

---

## Summary of files changed

| File | Change |
|------|--------|
| `agent/actor.py` | Allow `"ollama"` as API key when `base_url` is localhost |
| `run_agent.py` | Add `--ollama` / `--ollama-url` flags, Ollama-aware key check |
| `agent/agent.py` | Fix `reflector.diagnose()` call site (if signature mismatch found) |
| `eval/quick_eval.py` | Ollama-aware instantiation, remove rate-limit sleep |
| `eval/model_eval.py` | Add `--ollama` / `--ollama-url` flags |
| `CLAUDE.md` | Update setup docs, add eval results |
