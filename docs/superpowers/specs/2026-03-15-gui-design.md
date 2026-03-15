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
   - One `st.expander` per iteration, labelled "Iter N — ✓ / ✗ / ⚠"
   - Expander opens automatically as each iteration completes
   - Inside each expander: phase rows (PLAN / ACT / OBSERVE / EVALUATE / REFLECT / REFINE), each as a bullet with a colored dot and short text summary
   - Reward score shown in the expander header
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
   - Right: **Component table panel** — parsed netlist as `st.dataframe`; Download `.sp` button (`st.download_button`) in panel header
4. **Netlist code block** — `st.code(netlist, language="spice")` — full raw netlist, always shown

---

## Live Streaming (st.status pattern)

The agent runs synchronously inside the Streamlit script execution using Streamlit's native status/placeholder pattern. No threading required.

**Pattern per iteration:**

```python
with st.sidebar:
    with st.status(f"Iteration {i}...", expanded=True) as status:
        st.write("Planning...")
        plan = planner.analyze(prompt)
        st.write(f"→ {plan.circuit_type} / {plan.topology}")

        st.write("Generating netlist...")
        response = actor.generate(plan)

        st.write("Evaluating...")
        eval_result = evaluator.evaluate(...)

        status.update(label=f"Iter {i} — reward {eval_result.reward:.2f}", state="complete")

# Update main panel placeholder after each iteration
circuit_placeholder.empty()
with circuit_placeholder:
    render_circuit(netlist)
```

The main panel uses `st.empty()` placeholders so circuit viz updates in place with each iteration rather than appending.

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
| X / unknown | labeled box (`elm.IcPin` or custom) |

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
    "result": AgentOutput,     # Final output after completion
    "iterations": [            # Accumulated per-iteration data for sidebar
        {
            "iteration": int,
            "plan": CircuitPlan,
            "netlist": str,
            "reward": float,
            "tier": int,
            "reason": str,
            "failure_mode": str,
            "phases": [{"name": str, "text": str}],
        }
    ],
    "components": [dict],      # Parsed component list for table
    "schematic_png": bytes,    # Rendered schematic image
}
```

State is cleared on each new Run press before the agent starts.

---

## Dependencies

New dependencies (add to install instructions):

```bash
pip install streamlit schemdraw
```

`matplotlib` is already in the venv (required by `schemdraw`).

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

- Simulation waveform plots (frequency/time domain graphs) — future work
- Batch mode / multiple prompts — CLI (`run_agent.py`) handles this
- Model comparison / eval pipeline — existing `eval/` scripts handle this
- Saving/loading session history
