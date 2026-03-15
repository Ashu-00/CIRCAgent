# NEWLIFE GUI — Design Spec

**Date:** 2026-03-15
**Status:** Approved
**Scope:** Interactive Streamlit GUI for the SPICE netlist generation agent

---

## Overview

A local Streamlit web app that wraps the existing `SpiceAgent` and makes the prompt-to-circuit workflow visible and interactive. The primary goal is **prompt → circuit visualization**; agent internals are collapsible secondary information.

---

## Files

Two new files added to the project root. No changes to existing agent code.

| File | Purpose |
|---|---|
| `gui.py` | Streamlit app — layout, state management, agent orchestration |
| `gui_utils.py` | Netlist parser + schemdraw renderer — circuit visualization logic |

---

## Layout

### Sidebar (300px fixed)

Top to bottom:

1. **Prompt textarea** — multi-line, placeholder text with an example prompt
2. **Config section**
   - Backend toggle: Ollama / OpenRouter
   - Model name (text input, default `qwen2.5-coder:3b` for Ollama)
   - Max iterations (slider 1–5, default 3)
   - Success threshold (slider 0.5–1.0, default 0.80)
3. **Run button** — triggers agent; disabled while agent is running
4. **Divider**
5. **Agent Steps** — live-updating section, appears once Run is pressed
   - One `st.status` block per iteration, labelled "Iter N — ✓ / ✗ reward"
   - `st.status` shows a spinner while running, then a check/cross when `status.update(state="complete"/"error")` is called
   - Inside each status block: `st.write()` lines emitted live for each phase (PLAN, ACT, OBSERVE, EVALUATE, REFLECT)
   - After the run completes, all status blocks remain visible showing the final state of each iteration
6. **Divider**
7. **Simulation Results block** — appears after run completes
   - Key/value rows: status, analysis type, measured cutoff/gain/freq (where applicable), tier

### Main Panel

Top to bottom:

1. **Circuit header**
   - Circuit title (e.g. "Low-Pass RC Filter")
   - Type tag + success/fail badge
   - Spec chips row: cutoff, topology, gain, iterations used
2. **Reward banner** — green on success, red on failure; shows reward score and short reason
3. **Two-column grid**
   - Left: **Schematic panel** — `schemdraw` PNG rendered inline via `st.image`
   - Right: **Component table panel** — parsed netlist as `st.dataframe` with fixed columns: `Name`, `Type`, `Nodes`, `Value`; Download `.sp` button (`st.download_button`) in panel header
4. **Netlist code block** — `st.code(netlist, language="spice")` — full raw netlist, always shown

---

## Live Streaming (st.status pattern)

`gui.py` does **not** call `SpiceAgent.generate()`. That method is a single blocking call with no yield points — it cannot emit per-phase updates. Instead, `gui.py` instantiates and orchestrates the agent's sub-components directly, which allows inserting `st.write()` calls between phases. No changes to any existing agent code are required.

**Components instantiated in gui.py:**
```python
from agent.planner import CircuitPlanner
from agent.actor import NetlistActor
from agent.observer import SimulationObserver
from agent.evaluator import RewardEvaluator
from agent.reflector import FailureReflector
```

Components are constructed once per Run press inside the Run button's `if`-block (not at module scope), so model/config changes take effect immediately. `@st.cache_resource` is not used — components are lightweight and config-dependent.

**Full loop pseudocode (all variables explicit):**

```python
# Initialized before the loop
plan = None
prev_response = None   # None on iter 1; set to current response after each iteration
feedback = None        # None on iter 1; set from reflector.generate_feedback() after each iteration
diagnosis = None       # None on iter 1; set from reflector.diagnose() after each iteration
best_netlist = ""
best_reward = 0.0
# sim_result is a SimulationResult dataclass; stored as-is in local scope, flattened to dict for session_state

try:
    for i in range(1, max_iterations + 1):
        phases = []

        with st.sidebar:
            with st.status(f"Iteration {i}...", expanded=True) as iter_status:
                # PLAN
                st.write("Planning...")
                if i == 1:
                    plan = planner.analyze(prompt)
                else:
                    # planner.refine() takes a dict — pass diagnosis.to_dict(), not the Diagnosis object
                    plan = planner.refine(plan, diagnosis.to_dict(), i)
                phases.append({"name": "PLAN", "text": f"{plan.circuit_type} / {plan.topology}"})
                st.write(f"→ {plan.circuit_type}, {plan.topology}")
                st.session_state.circuit_type = plan.circuit_type
                st.session_state.topology = plan.topology
                st.session_state.specifications = plan.specifications

                # ACT
                st.write("Generating netlist...")
                response = actor.generate(plan=plan, previous_response=prev_response, feedback=feedback)
                netlist = actor.extract_netlist(response)
                phases.append({"name": "ACT", "text": f"Netlist {'extracted' if netlist else 'missing'} ({len(netlist)} chars)"})

                # OBSERVE — sim_result threaded through to EVALUATE and REFLECT below
                st.write("Running simulation...")
                sim_result = observer.run(netlist or "* empty", plan.circuit_type, plan.specifications)
                phases.append({"name": "OBSERVE", "text": "ngspice OK" if sim_result.success else sim_result.error_message[:60]})

                # EVALUATE — receives the same sim_result from OBSERVE
                st.write("Evaluating...")
                eval_result = evaluator.evaluate(response, prompt, plan.circuit_type, plan.specifications, sim_result)
                phases.append({"name": "EVAL", "text": f"Tier {eval_result.tier} — {eval_result.reason[:60]}"})

                # Update best netlist (highest reward seen so far)
                if eval_result.reward > best_reward:
                    best_reward = eval_result.reward
                    best_netlist = netlist

                # REFLECT (only if not success and more iterations remain)
                if eval_result.reward < success_threshold and i < max_iterations:
                    st.write("Reflecting...")
                    # reflector.diagnose() also receives sim_result from OBSERVE
                    diagnosis = reflector.diagnose(eval_result, sim_result, plan.circuit_type)
                    feedback = reflector.generate_feedback(diagnosis, i)
                    phases.append({"name": "REFLECT", "text": f"{diagnosis.failure_mode} — {diagnosis.suggested_fixes[0][:50] if diagnosis.suggested_fixes else ''}"})

                label = f"Iter {i} — {'✓' if eval_result.reward >= success_threshold else '✗'} {eval_result.reward:.2f}"
                iter_status.update(label=label, state="complete" if eval_result.reward >= success_threshold else "error")

        # Update loop variables for next iteration
        prev_response = response

        # Append iteration record to session state
        st.session_state.iterations.append({
            "iteration": i,
            "phases": phases,
            "netlist": netlist,
            "reward": eval_result.reward,
            "tier": eval_result.tier,
            "reason": eval_result.reason,
            "failure_mode": eval_result.details.get("failure_mode", ""),
        })
        # Store flattened sim_result for sidebar simulation block.
        # SimulationResult has no analysis_type field; infer from circuit_type.
        _ANALYSIS_MAP = {"filter": ".ac", "amplifier": ".ac", "oscillator": ".tran",
                         "clipper": ".tran", "clamper": ".tran"}
        st.session_state.sim_result = {
            "success": sim_result.success,
            "analysis": _ANALYSIS_MAP.get(plan.circuit_type, ".tran"),
            "error": sim_result.error_message,
            "tier": eval_result.tier,
            "reason": eval_result.reason,
        }

        # Update main panel placeholder in place after each iteration.
        # render_circuit() is a gui.py helper that calls gui_utils functions
        # and writes directly into the placeholder's context:
        #   components = parse_netlist(best_netlist)
        #   png = render_schematic(components)   # None on fallback
        #   st.session_state.components = components
        #   st.session_state.schematic_png = png
        #   [render st.image(png) + st.dataframe(components) + st.code(best_netlist)]
        circuit_placeholder.empty()
        with circuit_placeholder:
            render_circuit(best_netlist)

        if eval_result.reward >= success_threshold:
            break

    st.session_state.best_netlist = best_netlist
    st.session_state.final_reward = best_reward
    st.session_state.success = best_reward >= success_threshold

except Exception as e:
    st.error(f"Agent error: {e}")
finally:
    st.session_state.running = False
```

**Note on `st.status` in sidebar:** `with st.sidebar: with st.status(...)` is valid Streamlit — status contexts nest correctly inside sidebar. Verified against Streamlit ≥ 1.28.

The main panel uses `st.empty()` placeholders so circuit viz updates in place with each iteration rather than appending.

**st.status behavior:** Each iteration's `st.status` block starts expanded (spinner visible) while running, and stays expanded showing phase text after `status.update()` marks it complete or errored. The user can collapse them manually. This is the native behavior of `st.status` — no custom expander logic needed.

---

## Circuit Visualization (`gui_utils.py`)

### Netlist Parser

Regex-based line-by-line parser. Returns a list of component dicts:

```python
{
    "name": "R1",
    "type": "Resistor",   # normalized human label
    "nodes": ["in", "mid"],
    "value": "10k",
    "raw": "R1 in mid 10k"
}
```

Component type detection by first character of name (SPICE convention):
- `R` → Resistor
- `C` → Capacitor
- `L` → Inductor
- `D` → Diode
- `V` → Voltage Source
- `I` → Current Source
- `E` → VCVS (op-amp model)
- `X` → Subcircuit
- Lines starting with `.` or `*` → skipped

### Schemdraw Renderer

Maps parsed components to `schemdraw` elements and lays them out left-to-right along the signal path (Vin → output):

| Component | schemdraw element |
|---|---|
| R | `elm.Resistor` |
| C | `elm.Capacitor` |
| L | `elm.Inductor` |
| D | `elm.Diode` |
| V/I | `elm.SourceSin` / `elm.SourceI` |
| E (VCVS) | `elm.Opamp` |
| X / unknown | skipped; schematic falls back to table-only if unrecognized elements are present |

Rendered to PNG via `matplotlib` backend (`schemdraw` → `fig.savefig(buf)`), returned as bytes for `st.image`.

**Fallback:** If `schemdraw` raises any exception (unparseable topology, unsupported element), only the component table is shown. The schematic panel displays a `st.info("Schematic unavailable for this topology")` message. No crash.

### Download

`st.download_button(label="⬇ Download .sp", data=netlist, file_name="circuit.sp", mime="text/plain")`

The netlist is already valid SPICE syntax and opens directly in LTSpice, ngspice, or any SPICE simulator.

---

## Session State

```python
st.session_state = {
    "running": bool,           # True while agent is executing
    "iterations": [            # Appended after each iteration completes (see Live Streaming)
        {
            "iteration": int,
            "phases": [{"name": str, "text": str}],  # Synthesized in gui.py during the loop
            "netlist": str,
            "reward": float,
            "tier": int,
            "reason": str,
            "failure_mode": str,
        }
    ],
    "best_netlist": str,       # Best netlist seen so far (updated each iteration)
    "components": [dict],      # Parsed from best_netlist by gui_utils.parse_netlist()
    "schematic_png": bytes,    # Rendered by gui_utils.render_schematic(); None if fallback
    "circuit_type": str,       # From CircuitPlan after PLAN phase
    "topology": str,
    "specifications": dict,
    "final_reward": float,
    "success": bool,
    "sim_result": {            # Flattened from SimulationResult dataclass (see loop pseudocode)
        "success": bool,
        "analysis": str,       # ".ac" or ".tran" — inferred from circuit_type via _ANALYSIS_MAP
        "error": str,
        "tier": int,
        "reason": str,
    },
}
```

**Phase text synthesis:** `phases` strings are constructed inline in `gui.py` during the loop from the actual return values of each sub-component call (plan fields, netlist char count, sim_result.error_message, eval_result.reason, diagnosis.failure_mode). No external source required.

**Simulation block data:** The sidebar simulation block shows fields available from `sim_result` and `eval_result` directly: success/fail, analysis command used, tier, and `eval_result.reason`. Measured electrical metrics (exact cutoff frequency, gain in dB) are **not** shown — the evaluator does not return these values and the harness is out of scope for this GUI. The simulation block instead shows: status, analysis type (`.ac` / `.tran`), tier, and reason string.

State is cleared and re-initialized on each new Run press before the agent loop starts:

```python
# At the top of the Run button's if-block
st.session_state.update({
    "running": True, "iterations": [], "best_netlist": "",
    "components": [], "schematic_png": None, "circuit_type": "",
    "topology": "", "specifications": {}, "final_reward": 0.0,
    "success": False, "sim_result": {},
})
```

---

## Dependencies

New dependencies (add to install instructions):

```bash
pip install streamlit schemdraw matplotlib
```

`matplotlib` is required by `schemdraw` for rendering. Add it explicitly even if already present in the venv.

---

## Running the GUI

```bash
# From project root
source .venv/bin/activate
streamlit run gui.py
```

Opens at `http://localhost:8501` by default.

---

## Error Handling

| Error | Handling |
|---|---|
| ngspice not found | Evaluator returns Tier 0/1; simulation block shows "ngspice not on PATH" |
| Ollama not running | Actor raises connection error; shown as `st.error` in sidebar |
| OpenRouter API key missing | Caught before agent starts; `st.error` with instructions |
| schemdraw render failure | Fallback to table-only; `st.info` in schematic panel |
| Agent max iterations reached without success | Reward banner shows failure; best netlist still displayed |

---

## Out of Scope

- **AgentMemory** — the GUI tracks iteration state in `st.session_state`; `AgentMemory` is not used or imported in `gui.py`

- Simulation waveform plots (frequency/time domain graphs) — future work
- Batch mode / multiple prompts — CLI (`run_agent.py`) handles this
- Model comparison / eval pipeline — existing `eval/` scripts handle this
- Saving/loading session history
