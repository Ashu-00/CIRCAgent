#!/usr/bin/env python3
"""
NEWLIFE GUI — Streamlit interface for the SPICE netlist generation agent.

Run from project root:
    streamlit run gui.py
"""

import os
import sys

import pandas as pd
import streamlit as st

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gui_utils import parse_netlist, render_schematic

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="NEWLIFE — SPICE Agent",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Load API key from agent/.env if present (no dotenv dependency)
# ---------------------------------------------------------------------------
_env_path = os.path.join(os.path.dirname(__file__), "agent", ".env")
if os.path.exists(_env_path):
    with open(_env_path) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip())

# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
_DEFAULTS: dict = {
    "running": False,
    "iterations": [],
    "best_netlist": "",
    "circuit_type": "",
    "topology": "",
    "specifications": {},
    "final_reward": 0.0,
    "success": False,
    "sim_result": {},
    "threshold": 0.80,
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ---------------------------------------------------------------------------
# Analysis type map (SimulationResult has no analysis_type field)
# ---------------------------------------------------------------------------
_ANALYSIS_MAP = {
    "filter": ".ac",
    "amplifier": ".ac",
    "oscillator": ".tran",
    "clipper": ".tran",
    "clamper": ".tran",
}

# ---------------------------------------------------------------------------
# Sidebar — config + live agent steps
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚡ NEWLIFE")
    st.caption("SPICE Netlist Generation Agent")
    st.divider()

    prompt = st.text_area(
        "Prompt",
        placeholder="Design a low-pass RC filter with 1kHz cutoff and unity gain buffer",
        height=110,
    )

    st.markdown("**Config**")
    backend = st.radio("Backend", ["Ollama", "OpenRouter"], horizontal=True)

    if backend == "Ollama":
        model = st.text_input("Model", value="qwen2.5-coder:3b")
        ollama_url = st.text_input("Ollama URL", value="http://localhost:11434/v1")
        _api_key = "ollama"
        _base_url = ollama_url
    else:
        model = st.text_input("Model", value="meta-llama/llama-3.3-70b-instruct:free")
        _api_key = st.text_input(
            "OpenRouter API Key",
            type="password",
            value=os.getenv("OPENROUTER_KEY", ""),
        )
        _base_url = None

    col_a, col_b = st.columns(2)
    with col_a:
        max_iter = st.slider("Max iterations", 1, 5, 3)
    with col_b:
        threshold = st.slider("Threshold", 0.5, 1.0, 0.80, step=0.05)
    st.session_state.threshold = threshold

    run_btn = st.button(
        "▶  Run Agent",
        use_container_width=True,
        disabled=st.session_state.running,
        type="primary",
    )

    # Historical agent steps — shown on re-renders after run completes
    if st.session_state.iterations and not st.session_state.running:
        st.divider()
        st.caption("AGENT STEPS")
        for _iter in st.session_state.iterations:
            _reward = _iter["reward"]
            _icon = "✓" if _reward >= threshold else "✗"
            with st.expander(
                f"Iter {_iter['iteration']} — {_icon} {_reward:.2f}",
                expanded=False,
            ):
                for _phase in _iter["phases"]:
                    st.markdown(f"**{_phase['name']}**: {_phase['text']}")

        # Simulation block
        _sim = st.session_state.sim_result
        if _sim:
            st.divider()
            st.caption("SIMULATION")
            _ok = _sim.get("success", False)
            st.markdown(f"**Status:** {'✓ Converged' if _ok else '✗ Failed'}")
            st.markdown(f"**Analysis:** `{_sim.get('analysis', '—')}`")
            st.markdown(f"**Tier:** {_sim.get('tier', '—')}")
            if not _ok and _sim.get("error"):
                st.error(_sim["error"][:200])
            else:
                st.caption(_sim.get("reason", ""))

# ---------------------------------------------------------------------------
# Main panel helpers
# ---------------------------------------------------------------------------

def _render_circuit_panel() -> None:
    """Render circuit viz + netlist from current session state."""
    netlist = st.session_state.best_netlist
    if not netlist:
        return

    ctype = (st.session_state.circuit_type or "circuit").title()
    topo = st.session_state.topology or ""
    reward = st.session_state.final_reward
    success = st.session_state.success
    specs = st.session_state.specifications
    sim = st.session_state.sim_result

    # --- Header ---
    col_title, col_badge = st.columns([5, 1])
    with col_title:
        st.markdown(f"### {ctype}")
        chips = []
        if topo:
            chips.append(f"`topology: {topo}`")
        for k, v in list(specs.items())[:4]:
            if k not in ("prompt", "original_prompt"):
                chips.append(f"`{k}: {v}`")
        st.write("  ".join(chips))
    with col_badge:
        if success:
            st.success(f"✓ {reward:.2f}")
        elif reward > 0:
            st.warning(f"~ {reward:.2f}")
        else:
            st.error(f"✗ {reward:.2f}")

    # Reason banner
    reason = sim.get("reason", "")
    if reason:
        if success:
            st.success(reason)
        elif reward >= 0.5:
            st.warning(reason)
        else:
            st.error(reason)

    st.divider()

    # --- Two-column: schematic | component table ---
    components = parse_netlist(netlist)
    col_schema, col_table = st.columns(2)

    with col_schema:
        st.markdown("**⚡ Schematic**")
        png = render_schematic(components)
        if png:
            st.image(png, use_container_width=True)
        else:
            st.info("Schematic unavailable for this topology")

    with col_table:
        col_th, col_dl = st.columns([2, 1])
        with col_th:
            st.markdown("**📋 Components**")
        with col_dl:
            st.download_button(
                "⬇ .sp",
                data=netlist,
                file_name="circuit.sp",
                mime="text/plain",
                help="Download LTSpice-compatible SPICE netlist",
            )
        if components:
            df = pd.DataFrame([
                {
                    "Name": c["name"],
                    "Type": c["type"],
                    "Nodes": " → ".join(c["nodes"]),
                    "Value": c["value"],
                }
                for c in components
            ])
            st.dataframe(df, hide_index=True, use_container_width=True)
        else:
            st.caption("No components parsed from netlist")

    # --- Netlist code block ---
    st.markdown("**📄 Netlist**")
    st.code(netlist, language="text")


# ---------------------------------------------------------------------------
# Main panel — placeholder
# ---------------------------------------------------------------------------
circuit_placeholder = st.empty()

if st.session_state.best_netlist and not st.session_state.running:
    with circuit_placeholder.container():
        _render_circuit_panel()
elif not st.session_state.running:
    with circuit_placeholder.container():
        st.info(
            "Enter a prompt in the sidebar and click **▶ Run Agent** to generate a circuit."
        )

# ---------------------------------------------------------------------------
# Run logic
# ---------------------------------------------------------------------------
if run_btn:
    if not prompt.strip():
        st.sidebar.error("Please enter a prompt.")
    elif backend == "OpenRouter" and not _api_key:
        st.sidebar.error("OpenRouter API key is required.")
    else:
        from agent.planner import CircuitPlanner
        from agent.actor import NetlistActor
        from agent.observer import SimulationObserver
        from agent.evaluator import RewardEvaluator
        from agent.reflector import FailureReflector

        # Reset state
        st.session_state.update({
            "running": True,
            "iterations": [],
            "best_netlist": "",
            "circuit_type": "",
            "topology": "",
            "specifications": {},
            "final_reward": 0.0,
            "success": False,
            "sim_result": {},
        })
        circuit_placeholder.empty()

        # Instantiate components
        planner = CircuitPlanner()
        actor = NetlistActor(
            model=model,
            api_key=_api_key,
            base_url=_base_url,
        )
        observer = SimulationObserver()
        evaluator = RewardEvaluator(run_simulation=True)
        reflector = FailureReflector()

        plan = None
        prev_response = None
        feedback = None
        diagnosis = None
        best_netlist = ""
        best_reward = 0.0

        try:
            for i in range(1, max_iter + 1):
                phases = []

                with st.sidebar:
                    with st.status(
                        f"Iteration {i} / {max_iter}", expanded=True
                    ) as iter_status:

                        # PLAN
                        st.write("Planning…")
                        if i == 1:
                            plan = planner.analyze(prompt)
                        else:
                            plan = planner.refine(plan, diagnosis.to_dict(), i)

                        phases.append({
                            "name": "PLAN",
                            "text": f"{plan.circuit_type} / {plan.topology}",
                        })
                        st.write(f"→ {plan.circuit_type}, {plan.topology}")

                        st.session_state.circuit_type = plan.circuit_type
                        st.session_state.topology = plan.topology
                        st.session_state.specifications = plan.specifications

                        # ACT
                        st.write("Generating netlist…")
                        response = actor.generate(
                            plan=plan,
                            previous_response=prev_response,
                            feedback=feedback,
                        )
                        netlist = actor.extract_netlist(response)
                        phases.append({
                            "name": "ACT",
                            "text": (
                                f"Netlist extracted ({len(netlist)} chars)"
                                if netlist
                                else "No netlist block found"
                            ),
                        })

                        # OBSERVE
                        st.write("Simulating…")
                        sim_result = observer.run(
                            netlist or "* empty",
                            plan.circuit_type,
                            plan.specifications,
                        )
                        phases.append({
                            "name": "OBSERVE",
                            "text": (
                                "ngspice OK"
                                if sim_result.success
                                else sim_result.error_message[:80]
                            ),
                        })

                        # EVALUATE
                        st.write("Evaluating…")
                        eval_result = evaluator.evaluate(
                            response,
                            prompt,
                            plan.circuit_type,
                            plan.specifications,
                            sim_result,
                        )
                        phases.append({
                            "name": "EVAL",
                            "text": f"Tier {eval_result.tier} — {eval_result.reason[:80]}",
                        })

                        # Update best
                        if eval_result.reward > best_reward:
                            best_reward = eval_result.reward
                            best_netlist = netlist or ""

                        # REFLECT (only if not success and more iterations remain)
                        if eval_result.reward < threshold and i < max_iter:
                            st.write("Reflecting…")
                            diagnosis = reflector.diagnose(
                                eval_result, sim_result, plan.circuit_type
                            )
                            feedback = reflector.generate_feedback(diagnosis, i)
                            fix = (
                                diagnosis.suggested_fixes[0][:60]
                                if diagnosis.suggested_fixes
                                else "—"
                            )
                            phases.append({
                                "name": "REFLECT",
                                "text": f"{diagnosis.failure_mode} — {fix}",
                            })

                        _icon = "✓" if eval_result.reward >= threshold else "✗"
                        iter_status.update(
                            label=f"Iter {i} — {_icon} {eval_result.reward:.2f}",
                            state="complete" if eval_result.reward >= threshold else "error",
                            expanded=False,
                        )

                # Update loop variable
                prev_response = response

                # Persist iteration to session state
                st.session_state.iterations.append({
                    "iteration": i,
                    "phases": phases,
                    "netlist": netlist,
                    "reward": eval_result.reward,
                    "tier": eval_result.tier,
                    "reason": eval_result.reason,
                    "failure_mode": eval_result.details.get("failure_mode", ""),
                })
                st.session_state.sim_result = {
                    "success": sim_result.success,
                    "analysis": _ANALYSIS_MAP.get(plan.circuit_type, ".tran"),
                    "error": sim_result.error_message,
                    "tier": eval_result.tier,
                    "reason": eval_result.reason,
                }
                st.session_state.best_netlist = best_netlist
                st.session_state.final_reward = best_reward
                st.session_state.success = best_reward >= threshold

                # Refresh main panel in place
                circuit_placeholder.empty()
                with circuit_placeholder.container():
                    _render_circuit_panel()

                if eval_result.reward >= threshold:
                    break

        except Exception as e:
            st.sidebar.error(f"Agent error: {e}")
            raise
        finally:
            st.session_state.running = False
