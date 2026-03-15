#!/usr/bin/env python3
"""
Circuit Utilities Module

Shared utilities for netlist handling, simulation, and reward calculation.
Used by train.py, new_evaluation.py, eval_openrouter.py, and sample_generations.py.
"""

import os
import re
import subprocess
import tempfile
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Any, Optional

# ------------------------------------------------------------------------------
# Netlist Extraction
# ------------------------------------------------------------------------------

def extract_netlist(text: str) -> str:
    """
    Extract SPICE netlist from generated text.
    Looks for ```spice ... ``` or generic ``` ... ``` blocks.
    
    Returns:
        Extracted netlist string, or empty string if not found.
    """
    if not text:
        return ""
    
    # Try to find ```spice ... ``` block
    pattern = r"```\s*spice\s*\n(.+?)```"
    match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    
    # Try generic code block
    pattern = r"```\n(.+?)```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    
    # No code block found
    return ""


def has_netlist_block(text: str) -> bool:
    """Check if text contains a ```spice or ``` code block."""
    if not text:
        return False
    return bool(re.search(r"```\s*(spice)?\s*\n", text, re.IGNORECASE))


# ------------------------------------------------------------------------------
# Netlist Validation
# ------------------------------------------------------------------------------

def check_netlist_valid(netlist: str) -> bool:
    """
    Check if a netlist has actual components (not just comments or empty).
    
    Returns:
        True if netlist contains real SPICE components.
    """
    if not netlist or not netlist.strip():
        return False
    
    lines = netlist.strip().split('\n')
    component_count = 0
    
    for line in lines:
        line = line.strip()
        
        # Skip empty lines and comments
        if not line or line.startswith('*') or line.startswith('.'):
            continue
        
        # Check for component lines (start with R, C, L, V, I, Q, M, D, X, E, G, F, H, etc.)
        first_char = line[0].upper()
        if first_char in 'RCLVIQMDXEGHFBKSTU':
            component_count += 1
    
    return component_count >= 1


def clean_netlist(netlist: str) -> str:
    """
    Clean the netlist by removing control blocks and simulation commands.
    The simulation commands will be injected separately.
    Also auto-injects a generic diode model if D elements are present but no .model.
    """
    lines = netlist.splitlines()
    clean_lines = []
    skip_block = False
    has_diode = False
    has_diode_model = False

    for line in lines:
        sline = line.strip().lower()

        # Skip control blocks
        if sline.startswith('.control'):
            skip_block = True
            continue
        if sline.startswith('.endc'):
            skip_block = False
            continue
        if skip_block:
            continue

        # Skip simulation commands
        if sline.startswith(('.tran', '.ac', '.dc', '.op', '.save', '.plot', '.print')):
            continue

        # Skip .end (we add it ourselves)
        if sline == '.end':
            continue

        # Track diode usage
        if sline and sline[0] == 'd' and len(sline) > 1 and sline[1].isalnum():
            has_diode = True
        if sline.startswith('.model') and ' d' in sline:
            has_diode_model = True

        clean_lines.append(line)

    result = '\n'.join(clean_lines)

    # Auto-inject generic diode model if needed
    if has_diode and not has_diode_model:
        result += '\n.model DGENERIC D'

    return result


# ------------------------------------------------------------------------------
# Simulation Commands Generation
# ------------------------------------------------------------------------------

def get_simulation_commands(circuit_type: str, params: Dict[str, Any] = None) -> str:
    """
    Generate appropriate simulation control block based on circuit type.
    
    Args:
        circuit_type: One of 'filter', 'amplifier', 'oscillator', 'clipper', 'clamper'
        params: Optional parameters dict with output_node, frequencies, etc.
    
    Returns:
        SPICE control block string to append to netlist.
    """
    params = params or {}
    output_node = params.get('output_node', 'vout')
    
    # Normalize circuit type — check 'clamper' before 'amp' since 'amp' is a substring of 'clamper'
    ctype = circuit_type.lower()
    if 'clamper' in ctype:
        ctype = 'clamper'
    elif 'clipper' in ctype:
        ctype = 'clipper'
    elif 'filter' in ctype:
        ctype = 'filter'
    elif 'amplifier' in ctype or 'amp' in ctype:
        ctype = 'amplifier'
    elif 'oscillator' in ctype or 'osc' in ctype:
        ctype = 'oscillator'
    
    if ctype in ['filter', 'amplifier']:
        # AC analysis for frequency response
        start_freq = params.get('start_freq', 1)
        stop_freq = params.get('stop_freq', 1e6)
        return f"""
.control
ac dec 20 {start_freq} {stop_freq}
wrdata output.dat vdb({output_node})
quit
.endc
.end
"""
    
    elif ctype in ['oscillator']:
        # Transient for oscillators - need longer time to see oscillation
        freq = params.get('freq_hz', params.get('frequency', 1000))
        # Run for at least 10 cycles
        t_stop = max(0.01, 10 / freq) if freq > 0 else 0.01
        t_step = t_stop / 1000
        # uic uses .ic directives injected by the caller (run_simulation patches the netlist)
        return f"""
.control
tran {t_step:.2e} {t_stop:.2e} uic
wrdata output.dat v({output_node})
quit
.endc
.end
"""
    
    elif ctype in ['clipper', 'clamper']:
        # Transient for clippers/clampers
        input_freq = params.get('input_freq', 1000)
        t_stop = max(0.005, 5 / input_freq) if input_freq > 0 else 0.005
        t_step = t_stop / 1000
        return f"""
.control
tran {t_step:.2e} {t_stop:.2e}
wrdata output.dat v({output_node})
quit
.endc
.end
"""
    
    else:
        # Default transient
        return f"""
.control
tran 1u 10m
wrdata output.dat v({output_node})
quit
.endc
.end
"""


def get_input_source(circuit_type: str, params: Dict[str, Any] = None) -> str:
    """
    Generate an input source if one might be missing.
    Only used if the netlist doesn't have an input source.
    """
    params = params or {}
    
    ctype = circuit_type.lower()
    if 'filter' in ctype or 'amplifier' in ctype:
        # AC source for frequency analysis
        return "Vin vin 0 AC 1\n"
    
    elif 'oscillator' in ctype:
        # Oscillators generate their own signal, might need DC supply
        return ""  # Usually has its own
    
    elif 'clipper' in ctype or 'clamper' in ctype:
        # Need a sine wave input
        freq = params.get('input_freq', 1000)
        amplitude = params.get('v_in_peak', params.get('amplitude', 5))
        return f"Vin vin 0 SIN(0 {amplitude} {freq})\n"
    
    return ""


# ------------------------------------------------------------------------------
# Simulation Execution
# ------------------------------------------------------------------------------

STANDARD_MODELS = [
    (".model DGENERIC D",   "dgeneric"),   # generic diode
    (".model QNPN NPN",     "qnpn"),       # generic NPN BJT
    (".model QPNP PNP",     "qpnp"),       # generic PNP BJT
    (".model MNMOS NMOS",   "mnmos"),      # generic N-channel MOSFET
    (".model MPMOS PMOS",   "mpmos"),      # generic P-channel MOSFET
]


def _inject_standard_models(netlist: str) -> str:
    """Inject standard component model definitions into a netlist if not already present.

    Used for general/unknown circuit types so the LLM doesn't need to write
    model cards — it just references DGENERIC, QNPN, QPNP, MNMOS, MPMOS by name.
    Unused model definitions are silently ignored by ngspice.
    """
    netlist_lower = netlist.lower()
    lines_to_add = [
        line for line, name in STANDARD_MODELS if name not in netlist_lower
    ]
    if lines_to_add:
        return netlist + "\n" + "\n".join(lines_to_add) + "\n"
    return netlist


def _oscillator_ic_lines(netlist: str) -> str:
    """Return .ic directives for capacitor positive nodes to kick-start VCVS oscillators."""
    ic_nodes = set()
    for line in netlist.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith('*'):
            continue
        m = re.match(r'^[Cc]\S+\s+(\S+)\s+(\S+)\s+', stripped)
        if m:
            pos_node = m.group(1).lower()
            neg_node = m.group(2).lower()
            if pos_node not in ('0', 'gnd'):
                ic_nodes.add(pos_node)
            elif neg_node not in ('0', 'gnd'):
                ic_nodes.add(neg_node)
    return '\n'.join(f'.ic V({n})=0.1' for n in sorted(ic_nodes))


def run_simulation(netlist: str, circuit_type: str, params: Dict[str, Any] = None,
                   ngspice_path: str = "ngspice") -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Run ngspice simulation on a netlist.
    
    Args:
        netlist: Raw netlist from model (may contain control blocks)
        circuit_type: Type of circuit for simulation setup
        params: Circuit parameters
        ngspice_path: Path to ngspice executable
    
    Returns:
        Tuple of (success, x_data, y_data)
        - success: True if simulation completed without errors
        - x_data: Time or frequency array
        - y_data: Output voltage/magnitude array
    """
    params = params or {}
    
    with tempfile.TemporaryDirectory() as tmpdir:
        cir_file = Path(tmpdir) / "circuit.cir"
        out_file = Path(tmpdir) / "output.dat"
        
        # Clean the netlist and add our simulation commands
        clean = clean_netlist(netlist)
        sim_commands = get_simulation_commands(circuit_type, params)

        # For oscillators, inject .ic on capacitor nodes so VCVS circuits self-start
        if 'oscillator' in circuit_type.lower():
            ic_lines = _oscillator_ic_lines(clean)
            if ic_lines:
                clean = clean + "\n" + ic_lines

        # For general circuits, inject all standard model definitions so the LLM
        # doesn't need to write model cards — it just references them by name.
        if circuit_type.lower() == 'general':
            clean = _inject_standard_models(clean)

        # Check if netlist needs an input source
        netlist_lower = clean.lower()
        if 'vin' not in netlist_lower and circuit_type.lower() not in ['oscillator']:
            input_source = get_input_source(circuit_type, params)
            clean = clean + "\n" + input_source

        full_netlist = clean + sim_commands
        
        # Fix output.dat path in the control block
        full_netlist = full_netlist.replace("output.dat", str(out_file))
        
        with open(cir_file, 'w') as f:
            f.write(full_netlist)
        
        try:
            result = subprocess.run(
                [ngspice_path, '-b', str(cir_file)],
                capture_output=True,
                text=True,
                timeout=30
            )
            
            # Check if output file was created
            if out_file.exists():
                try:
                    data = np.loadtxt(out_file)
                    if data.ndim == 1:
                        return True, np.arange(len(data)), data
                    elif data.ndim == 2 and data.shape[1] >= 2:
                        return True, data[:, 0], data[:, 1]
                except Exception:
                    pass
            
            # Output file missing or unreadable - simulation failed
            return False, None, None
            
        except subprocess.TimeoutExpired:
            return False, None, None
        except Exception:
            return False, None, None


def compile_check(netlist: str, ngspice_path: str = "ngspice") -> bool:
    """
    Check if a netlist compiles without running a full simulation.
    Uses ngspice's parser mode.
    
    Returns:
        True if netlist parses successfully.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        cir_file = Path(tmpdir) / "circuit.cir"
        
        # Clean netlist and add minimal simulation for syntax check
        clean = clean_netlist(netlist)
        
        # Add minimal required elements if missing
        if 'vin' not in clean.lower():
            clean += "\nVin vin 0 DC 0\n"
        
        # Add a simple .op to force parsing
        full = clean + "\n.op\n.end\n"
        
        with open(cir_file, 'w') as f:
            f.write(full)
        
        try:
            result = subprocess.run(
                [ngspice_path, '-b', str(cir_file)],
                capture_output=True,
                text=True,
                timeout=10
            )
            
            stderr = result.stderr.lower() if result.stderr else ""
            stdout = result.stdout.lower() if result.stdout else ""
            
            # Check for common error indicators
            error_indicators = [
                'error', 'fatal', 'undefined', 'unknown', 
                'can\'t find', 'no such', 'missing'
            ]
            
            for indicator in error_indicators:
                if indicator in stderr or indicator in stdout:
                    return False
            
            # If exit code is 0, likely compiled OK
            return result.returncode == 0
            
        except Exception:
            return False


# ------------------------------------------------------------------------------
# Similarity Scoring
# ------------------------------------------------------------------------------

def calculate_similarity_score(sim_data: np.ndarray, ideal_data: np.ndarray) -> float:
    """
    Calculate similarity between simulated and ideal responses.
    
    Returns:
        Score from 0.0 (no match) to 1.0 (perfect match)
    """
    if sim_data is None or ideal_data is None:
        return 0.0
    
    if len(sim_data) == 0 or len(ideal_data) == 0:
        return 0.0
    
    # Ensure same length
    min_len = min(len(sim_data), len(ideal_data))
    sim = sim_data[:min_len]
    ideal = ideal_data[:min_len]
    
    # Normalize both
    sim_range = np.max(sim) - np.min(sim)
    ideal_range = np.max(ideal) - np.min(ideal)
    
    if sim_range == 0 or ideal_range == 0:
        return 0.0
    
    sim_norm = (sim - np.min(sim)) / sim_range
    ideal_norm = (ideal - np.min(ideal)) / ideal_range
    
    # Calculate RMSE
    rmse = np.sqrt(np.mean((sim_norm - ideal_norm) ** 2))
    
    # Convert to similarity (1 = perfect, 0 = terrible)
    # RMSE of 1.0 (max possible for normalized) -> 0 similarity
    similarity = max(0.0, 1.0 - rmse)
    
    return similarity


# ------------------------------------------------------------------------------
# Main Reward Function
# ------------------------------------------------------------------------------

def calculate_tiered_reward(
    text: str, 
    circuit_type: str, 
    params: Dict[str, Any] = None,
    run_sim: bool = True
) -> Tuple[float, str]:
    """
    Calculate tiered reward for generated text.
    
    Tiers:
        0.00: No netlist block found
        0.05: Netlist block found but invalid (empty/only comments)
        0.50: Netlist compiles successfully
        0.50 + x: Simulation runs and produces output (x based on validity)
    
    Args:
        text: Full generated text from model
        circuit_type: Type of circuit being generated
        params: Circuit parameters
        run_sim: Whether to run actual simulation (False = fast mode)
    
    Returns:
        Tuple of (reward, reason_string)
    """
    params = params or {}
    
    # Tier 0: No netlist block
    if not has_netlist_block(text):
        return 0.0, "no netlist block"
    
    # Extract netlist
    netlist = extract_netlist(text)
    
    # Tier 1: Empty or invalid netlist
    if not check_netlist_valid(netlist):
        return 0.05, "netlist block present but invalid"
    
    # If not running simulation, stop here with partial reward
    if not run_sim:
        return 0.3, "netlist valid (sim skipped)"
    
    # Tier 2: Check if it compiles
    compiles = compile_check(netlist)
    if not compiles:
        return 0.05, "netlist present but does not compile"
    
    # Tier 3: Compiles - base reward 0.5
    base_reward = 0.5
    
    # Tier 4: Run simulation and score
    try:
        success, x_data, y_data = run_simulation(netlist, circuit_type, params)
        
        if not success or y_data is None:
            return base_reward, "compiles but simulation failed"
        
        # Check if output has meaningful variation OR a meaningful non-zero level.
        # Flat-at-zero means no signal (bad). Flat-at-20dB means ideal amplifier (good).
        y_range = np.max(y_data) - np.min(y_data) if len(y_data) > 0 else 0
        y_mean_abs = np.mean(np.abs(y_data)) if len(y_data) > 0 else 0

        if y_range < 1e-9 and y_mean_abs < 1.0:
            # Flat AND near zero — circuit produced no signal
            return base_reward, "compiles but flat output"
        
        # Give bonus for producing actual output
        # Full similarity scoring would need ideal response from comparer.py
        # For now, give bonus for non-trivial output
        bonus = 0.3  # Up to 0.5 bonus possible with full similarity
        
        return min(1.0, base_reward + bonus), f"compiles and simulates (range={y_range:.2e})"
        
    except Exception as e:
        return base_reward, f"compiles but sim error: {str(e)[:30]}"


# ------------------------------------------------------------------------------
# Convenience Functions
# ------------------------------------------------------------------------------

def quick_reward(text: str, circuit_type: str) -> float:
    """Quick reward without simulation (for training speed)."""
    reward, _ = calculate_tiered_reward(text, circuit_type, run_sim=False)
    return reward


def full_reward(text: str, circuit_type: str, params: Dict[str, Any] = None) -> float:
    """Full reward with simulation."""
    reward, _ = calculate_tiered_reward(text, circuit_type, params, run_sim=True)
    return reward
