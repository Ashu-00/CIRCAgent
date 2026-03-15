import json
import sys
import os
import subprocess
import re
import numpy as np
import pandas as pd
import argparse
from tqdm import tqdm

# Import shared utilities
from circuit_utils import (
    extract_netlist as cu_extract_netlist,
    has_netlist_block,
    check_netlist_valid,
    clean_netlist as cu_clean_netlist,
    get_simulation_commands,
    run_simulation as cu_run_simulation,
    calculate_tiered_reward
)

ngpath = "ngspice"


OSCILLATOR_LIMITS = {
    "wien": 5e6,
    "rc_phase_shift": 10e6,
    "relaxation": 50e6,
    "lc": 5e9,
    "ring": 20e9
}
# ---------------------------------------
# Oscillator feasibility rules
# ---------------------------------------

def is_oscillator_feasible(osc_type, freq):
    """
    Check whether the requested oscillator type can
    reasonably achieve the target frequency.
    """
    if osc_type is None or freq is None:
        return True  # Don't block unknown cases

    osc_type = osc_type.lower()

    max_freq = OSCILLATOR_LIMITS.get(osc_type)
    if max_freq is None:
        return True  # Unknown oscillator type → allow

    return freq <= max_freq

def calculate_frequency_from_file(
    filepath,
    default_dt=0.1e-9,
    min_samples=1000,
    min_amplitude=1e-9
):
    try:
        data = np.loadtxt(filepath)
    except Exception:
        return None

    # Voltage-only file
    if data.ndim == 1:
        v = data
        t = np.arange(len(v)) * default_dt

    # Time + voltage
    elif data.ndim == 2 and data.shape[1] >= 2:
        t = data[:, 0]
        v = data[:, -1]

    else:
        return None

    if len(v) < min_samples:
        return None

    # Remove DC
    v = v - np.mean(v)

    if np.max(np.abs(v)) < min_amplitude:
        return None

    # Discard startup
    n = len(v)
    v = v[n//2:]
    t = t[n//2:]

    dt_arr = np.diff(t)
    dt = np.mean(dt_arr[dt_arr > 0]) if np.any(dt_arr > 0) else default_dt

    if dt <= 0:
        return None

    # DEBUG
    # print(f"DEBUG: freq calc. dt={dt}, duration={len(v)*dt}")

    freqs = np.fft.rfftfreq(len(v), dt)
    mag = np.abs(np.fft.rfft(v))
    mag[0] = 0

    idx = np.argmax(mag)
    freq = freqs[idx]
    
    # print(f"DEBUG: max mag at {freq}, idx={idx}")

    return float(freq) if freq > 0 else None

# --- From gain.py ---
def calculate_gain_from_file(filepath):
    """
    Reads a SPICE simulation output file and calculates the amplifier gain.
    """
    try:
        # Handles files with 2 or 4 columns for V(in) and V(out)
        data = np.loadtxt(filepath)
        
        v_in = None
        v_out = None
        
        if data.ndim == 1:
             return None
             
        # Check standard ngspice wrdata formats
        # 4 cols: time1 vin time2 vout
        if data.shape[1] == 4:
             # Check if col 0 and 2 are time
             if np.allclose(data[:, 0], data[:, 2], rtol=1e-5):
                  v_in = data[:, 1]
                  v_out = data[:, 3]
             else:
                  # Maybe frequency real imag? Unclear.
                  # Assume t1 v1 t2 v2
                  v_in = data[:, 1]
                  v_out = data[:, 3]
        
        # 3 cols: time vin vout
        elif data.shape[1] == 3:
             v_in = data[:, 1]
             v_out = data[:, 2]
        
        # 2 cols: vin vout (no time?) OR time vout (if analyzing single signal?)
        # But for gain we NEED vin.
        # If the file is only 2 cols, it's ambiguous.
        # However, previous code assumed col0=vin, col1=vout.
        elif data.shape[1] == 2:
             v_in = data[:, 0]
             v_out = data[:, 1]
        else:
            return None
            
        if v_in is None or v_out is None:
            return None

    except (FileNotFoundError, ValueError, IndexError):
        return None

    input_amplitude = np.max(v_in) - np.min(v_in)
    output_amplitude = np.max(v_out) - np.min(v_out)
    
    # Use P2P (max-min) to avoid DC offset issues
    # If using absolute max, DC offset biases result.
    # Previous code used max().
    # "input_amplitude = np.max(v_in)"
    # If sine wave centered at 0, max is amplitude.
    # If centered at 5V, max is 5+A.
    # Gain should be change in out / change in in.
    
    if input_amplitude == 0:
         return None

    return output_amplitude / input_amplitude

# --- From filter.py ---
def interpolate_freq(df, target_gain, idx1, idx2):
    """Interpolate frequency at a target gain (linear interpolation in log-frequency space)."""
    f1, g1 = df['frequency'].iloc[idx1], df['gain_db'].iloc[idx1]
    f2, g2 = df['frequency'].iloc[idx2], df['gain_db'].iloc[idx2]

    # Work in log10 frequency space
    logf1, logf2 = np.log10(f1), np.log10(f2)

    # Avoid division by zero
    if g1 == g2:
        return f1

    logf_target = logf1 + (logf2 - logf1) * (target_gain - g1) / (g2 - g1)
    return 10 ** logf_target


def analyze_filter(file_path: str, filter_type: str):
    """
    Analyze ngspice AC analysis data (.wrdata output.dat vdb(...))
    and compute the -3dB cutoff frequency.
    """
    try:
        # Read file. Handle potentially 3 columns (freq, real, imag) or 2 (freq, mag/db)
        # We read without names first to see shape
        df = pd.read_csv(file_path, sep=r'\s+', header=None)
        
        if df.shape[1] == 3:
            # Freq, Real, Imag
            freq = df.iloc[:, 0]
            real = df.iloc[:, 1]
            imag = df.iloc[:, 2]
            mag = np.sqrt(real**2 + imag**2)
            gain_db = 20 * np.log10(mag)
            df = pd.DataFrame({'frequency': freq, 'gain_db': gain_db})
        elif df.shape[1] == 2:
            df.columns = ['frequency', 'gain_db']
        else:
             # Try first two
             df = df.iloc[:, :2]
             df.columns = ['frequency', 'gain_db']

        # Remove NaN or inf rows
        df = df.replace([np.inf, -np.inf], np.nan).dropna()

        # Detect if gain is already in dB (heuristic)
        if df['gain_db'].max() > 100:  # unlikely for dB if it's passive/active typical
             # However, if it's linear magnitude, convert to dB
             # But if it was mag > 100 (gain > 40dB), fine.
             # Wait, if data is linear, values are like 1, 10, 100.
             # If data is dB, values are 0, 20, 40.
             # If max > 100, might be linear gain of > 100 ?
             # Or it might be extremely high gain opamp? 
             # Let's assume if we calculated from Real/Imag it is correct.
             # Only convert if we read raw 2-col and suspect it needs conversion.
             pass
        elif df['gain_db'].max() < 0.001 and df['gain_db'].min() > -0.001:
             # Zero gain?
             pass 
        else:
             # Check if we didn't calculate it ourselves
             pass

        # If we read 2 cols, check if linear
        if df.shape[1] == 2 and not 'mag' in locals():
             # Heuristic: if max is small (e.g. 1.0 for passive), might be linear
             if df['gain_db'].max() <= 10 and df['gain_db'].min() >= 0:
                 # Likely linear
                 df['gain_db'] = 20 * np.log10(df['gain_db'])


    except Exception as e:
        print(f"❌ Error reading {file_path}: {e}")
        return None

    # Compute passband and cutoff gain
    passband_gain_db = df['gain_db'].max()
    cutoff_gain_db = passband_gain_db - 3

    try:
        if filter_type.lower() == 'lowpass':
            # Last point above cutoff
            above_indices = np.where(df['gain_db'] >= cutoff_gain_db)[0]
            if len(above_indices) == 0:
                 return None
            above_idx = above_indices[-1]
            # If at end, cannot interpolate
            if above_idx + 1 >= len(df):
                fc = df['frequency'].iloc[above_idx]
            else:
                fc = interpolate_freq(df, cutoff_gain_db, above_idx, above_idx + 1)
            print(f"✅ Low-pass cutoff frequency ≈ {fc:.3f} Hz")

        elif filter_type.lower() == 'highpass':
            above_indices = np.where(df['gain_db'] >= cutoff_gain_db)[0]
            if len(above_indices) == 0:
                 return None
            above_idx = above_indices[0]
            if above_idx == 0:
                fc = df['frequency'].iloc[0]
            else:
                fc = interpolate_freq(df, cutoff_gain_db, above_idx - 1, above_idx)
            print(f"✅ High-pass cutoff frequency ≈ {fc:.3f} Hz")

        elif filter_type.lower() == 'bandpass':
            peak_idx = df['gain_db'].idxmax()
            rising_df = df.iloc[:peak_idx + 1]
            falling_df = df.iloc[peak_idx:]

            # Rising edge (High Pass side)
            rising_above = np.where(rising_df['gain_db'] >= cutoff_gain_db)[0]
            if len(rising_above) == 0: fc1 = rising_df['frequency'].iloc[-1]
            else:
                fc1_idx = rising_above[0]
                if fc1_idx == 0: fc1 = rising_df['frequency'].iloc[0]
                else: fc1 = interpolate_freq(rising_df, cutoff_gain_db, fc1_idx - 1, fc1_idx)

            # Falling edge (Low Pass side)
            falling_above = np.where(falling_df['gain_db'] >= cutoff_gain_db)[0]
            if len(falling_above) == 0: fc2 = falling_df['frequency'].iloc[-1]
            else:
                fc2_idx = falling_above[-1]
                # Adjust index relative to falling_df
                # falling_df starts at peak_idx. 
                # actually falling_above indices are relative to falling_df start (0)
                # But interpolate needs global df indices? No, uses df passed.
                
                # Let's use falling_df directly for interpolation if possible or map back
                # interpolate_freq takes 'df' and indices.
                # Use failing_df for safety
                if fc2_idx + 1 >= len(falling_df):
                    fc2 = falling_df['frequency'].iloc[fc2_idx]
                else:
                    fc2 = interpolate_freq(falling_df, cutoff_gain_db, fc2_idx, fc2_idx + 1)

            fc = np.sqrt(fc1 * fc2)
            print(f"✅ Band-pass center frequency ≈ {fc:.3f} Hz (fc1={fc1:.3f}, fc2={fc2:.3f})")

        else:
            print("❌ Unknown filter type. Use 'lowpass', 'highpass', or 'bandpass'.")
            return None

        return fc

    except Exception as e:
        print(f"⚠️ Could not compute cutoff frequency: {e}")
        return None

def analyze_clipper(file_path: str):
    """
    Analyzes a clipper circuit waveform and computes clipping levels.
    """
    try:
        df = pd.read_csv(file_path, delim_whitespace=True, header=None)
    except Exception:
        return None

    if df.shape[1] == 4:
        t1, t2 = df.iloc[:, 0], df.iloc[:, 2]
        if np.allclose(t1, t2, rtol=1e-9, atol=1e-12):
            time, vin, vout = t1, df.iloc[:, 1], df.iloc[:, 3]
        else:
            time, vin, vout = df.iloc[:, 0], df.iloc[:, 1], df.iloc[:, 2]
    elif df.shape[1] == 3:
        time, vin, vout = df.iloc[:, 0], df.iloc[:, 1], df.iloc[:, 2]
    else:
        return None

    vin, vout = np.array(vin), np.array(vout)
    abs_vin = np.abs(vin)
    vin_max = abs_vin.max()
    thr = 0.85 * vin_max

    pos_mask = vin > thr
    neg_mask = vin < -thr

    pos_clip = np.median(vout[pos_mask]) if np.any(pos_mask) else np.nan
    neg_clip = np.median(vout[neg_mask]) if np.any(neg_mask) else np.nan

    return {'vin_max': vin_max, 'pos_clip': pos_clip, 'neg_clip': neg_clip}


# ================================
# --- Clamper Analysis ---
# ================================
def analyze_clamper(file_path: str):
    """
    Analyzes a clamper circuit waveform and computes DC shift and clamp level.
    """
    try:
        df = pd.read_csv(file_path, delim_whitespace=True, header=None)
    except Exception:
        return None

    if df.shape[1] == 4:
        t1, t2 = df.iloc[:, 0], df.iloc[:, 2]
        if np.allclose(t1, t2, rtol=1e-9, atol=1e-12):
            time, vin, vout = t1, df.iloc[:, 1], df.iloc[:, 3]
        else:
            time, vin, vout = df.iloc[:, 0], df.iloc[:, 1], df.iloc[:, 2]
    elif df.shape[1] == 3:
        time, vin, vout = df.iloc[:, 0], df.iloc[:, 1], df.iloc[:, 2]
    else:
        return None

    vin, vout = np.array(vin), np.array(vout)
    vin_mean = np.median(vin)
    vout_mean = np.median(vout)
    dc_shift = vout_mean - vin_mean
    direction = "Positive Clamper" if dc_shift > 0 else "Negative Clamper"
    clamp_level = vout.min() if dc_shift > 0 else vout.max()

    return {'vin_mean': vin_mean, 'vout_mean': vout_mean, 'dc_shift': dc_shift,
            'type': direction, 'clamp_level': clamp_level}


# --- Evaluation Logic ---
'''def extract_spice_netlist(output_text):
    """Extracts SPICE code from markdown-style code blocks."""
    match = re.search(r'```spice\s*\n(.*?)```', output_text, re.DOTALL)
    return match.group(1).strip() if match else None
'''
'''def extract_spice_netlist(output_text):
    """
    Extracts a ```spice ... ``` fenced code block from model output.
    """
    pattern = r"```[ \t]*spice[ \t]*[\r\n]+(.*?)```"
    match = re.search(pattern, output_text, re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    netlist = match.group(1).strip()
    netlist = netlist.replace('\r', '')
    return netlist'''

def extract_spice_netlist(output_text):
    """
    Extract a ```spice ... ``` fenced code block.
    Robust against CRLF, unicode, BOM, arrows, smart quotes, etc.
    """

    pattern = r"```[ \t]*spice[ \t]*[\r\n]+(.+?)```"
    match = re.search(pattern, output_text, re.IGNORECASE | re.DOTALL)
    if not match:
        return None

    block = match.group(1)
    block = block.encode("ascii", "ignore").decode()
    block = block.replace("\r", "")
    block = block.strip()

    return block

def extract_expected_value(prompt):
    """Extracts the numerical value and unit from a prompt string."""
    # Frequency
    match = re.search(r'(\d+\.?\d*)\s*(k|M|G)?Hz', prompt, re.IGNORECASE)
    if match:
        value = float(match.group(1))
        unit = match.group(2)
        if unit:
            if unit.lower() == 'k': value *= 1e3
            elif unit.lower() == 'm': value *= 1e6
            elif unit.lower() == 'g': value *= 1e9
        return value
    
    # Gain in dB
    match = re.search(r'(\d+\.?\d*)\s*dB', prompt, re.IGNORECASE)
    if match:
        return float(match.group(1))
        
    # Gain (linear)
    match = re.search(r'gain (?:of )?(\d+\.?\d*)', prompt, re.IGNORECASE)
    if match:
        return float(match.group(1))
    
    # Voltage
    match = re.search(r'(\d+\.?\d*)\s*V', prompt, re.IGNORECASE)
    if match:
        return float(match.group(1))
        
    return None

def get_filter_type(prompt):
    """Determines filter type from prompt."""
    if 'low-pass' in prompt or 'lowpass' in prompt: return 'lowpass'
    if 'high-pass' in prompt or 'highpass' in prompt: return 'highpass'
    if 'band-pass' in prompt or 'bandpass' in prompt: return 'bandpass'
    if 'band-stop' in prompt or 'notch' in prompt: return 'bandstop'
    return None

def run_simulation(netlist_content, output_file='output.dat'):
    """Runs ngspice simulation and returns a tuple (success, output)."""
    cir_file = 'temp_eval.cir'
    
    # Ensure the wrdata command uses the correct output file
    #netlist_content = re.sub(r'wrdata\s+\S+', f'wrdata {output_file}', netlist_content, flags=re.IGNORECASE)
    netlist_content = re.sub(
    r'(wrdata\s+)(\S+)',
    rf'\1{output_file}',
    netlist_content,
    flags=re.IGNORECASE
    )
    with open(cir_file, 'w', encoding="utf-8") as f:
        f.write(netlist_content)

    try:
        result = subprocess.run([ngpath, '-b', cir_file], check=True, capture_output=True, text=True, timeout=30)
        return True, result.stdout + "\n" + result.stderr
    except subprocess.CalledProcessError as e:
        return False, e.stdout + "\n" + e.stderr
    except subprocess.TimeoutExpired as e:
        return False, f"Timeout expired after 30s: {e.stdout}\n{e.stderr}"
    except FileNotFoundError:
        return False, "ngspice command not found. Please ensure it is installed and in your PATH."
    


def clean_and_prepare_netlist(netlist_str: str, commands: list = None) -> str:
    """
    Clean netlist and append extraction commands.
    Consistent with comparer.py's approach but tailored for the specific evaluation needs here.
    """
    lines = netlist_str.splitlines()
    clean_lines = []
    
    # Directive handling
    skip_block = False
    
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
            
        if sline == '.end':
            continue
            
        clean_lines.append(line)
    
    # Defaults if no commands provided
    if commands is None:
        # Default fallback (mainly for oscillators if not specified)
        commands = [
            ".tran 0.1n 1u uic",
            ".option method=gear reltol=1e-3",
            ".control",
            "run",
            "wrdata output.dat v(out)",
            ".endc"
        ]
        
    return "\n".join(clean_lines + commands)

def enforce_oscillator_spice(netlist: str) -> str:
    # Wrapper to maintain compatibility with existing main() logic 
    # but use the cleaner implementation
    return clean_and_prepare_netlist(netlist)



def evaluate_dataset(json_path=None, data=None, op_path="evaluation_results.json"):
    """Main evaluation loop."""
    if data is None:
        if json_path is None:
             print("Error: Provide either json_path or data list.")
             return
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Error loading JSON file: {e}")
            return

    results = []
    # If evaluating a large set from training, we might want to suppress tqdm or make it optional
    iterator = tqdm(enumerate(data), total=len(data), desc="Evaluating models")
    
    for i, item in iterator:
        category = item.get('category')
        prompt = item.get('prompt')
        output = item.get('output')
        model = item.get('model', 'unknown')

        if not all([category, prompt, output]):
            # print("Skipping item due to missing fields.")
            continue

        netlist = extract_spice_netlist(output)
        # print("DEBUG: netlist extracted =", bool(netlist))

        expected_value = extract_expected_value(prompt)

        if not netlist:
            results.append({
                'model': model,
                'prompt': prompt,
                'expected': expected_value,
                'simulated': 'Netlist Extraction Failed',
                'netlist': None
            })
            continue
        
        if category == 'oscillator':
            osc_type = item.get('oscillator_type')
            expected_freq = item.get('expected_frequency', 0)

            if not is_oscillator_feasible(osc_type, expected_freq):
                results.append({
                    'model': model,
                    'prompt': prompt,
                    'expected': expected_freq,
                    'simulated': 'Invalid topology for requested frequency',
                    'netlist': netlist
                })
                continue

            netlist = enforce_oscillator_spice(netlist)
            # print("DEBUG: enforced netlist:\n", netlist)

        simulation_success, sim_output = run_simulation(netlist)

        if not simulation_success:
            results.append({
                'model': model,
                'prompt': prompt,
                'expected': expected_value,
                'simulated': 'Simulation Failed',
                'netlist': netlist,
                'simulation_output': sim_output
            })
            continue

        # print("DEBUG: output.dat preview:")
        # with open("output.dat", "r") as f:
        #     for _ in range(10):
        #         print(f.readline().strip())
        
        # data = np.loadtxt("output.dat")
        # print("DEBUG: data ndim =", data.ndim)

        if simulation_success:
            simulated_value = None
            if category == 'filter':
                filter_type = get_filter_type(prompt)
                if filter_type:
                    simulated_value = analyze_filter('output.dat', filter_type)
            elif category == 'gain':
                simulated_value = calculate_gain_from_file('output.dat')
            elif category == 'oscillator':
                simulated_value = calculate_frequency_from_file('output.dat',default_dt=0.1e-9)
            elif category == 'clipper':
                res = analyze_clipper('output.dat')
                if res:
                    if 'positive' in prompt.lower():
                        simulated_value = res.get('pos_clip')
                    elif 'negative' in prompt.lower():
                        simulated_value = res.get('neg_clip')
                    else:
                        simulated_value = res.get('pos_clip') 
            
            elif category == 'clamper':
                res = analyze_clamper('output.dat')
                if res:
                    simulated_value = res.get('clamp_level')

            
            results.append({
                'model': model,
                'prompt': prompt,
                'expected': expected_value,
                'simulated': simulated_value,
                'netlist': netlist,
                # 'simulation_output': sim_output # Too verbose for summary usually
            })
        else:
            results.append({
                'model': model,
                'prompt': prompt,
                'expected': expected_value,
                'simulated': 'Simulation Failed',
                'netlist': netlist,
                'simulation_output': sim_output
            })  

    # Save results to a JSON file
    output_json_path = op_path
    try:
        with open(output_json_path, 'w') as f:
            json.dump(results, f, indent=4)
        print(f"\nResults saved to {output_json_path}")
    except IOError as e:
        print(f"\nError saving results to JSON file: {e}")

    # Optionally print a brief summary to console
    print("\n--- Evaluation Summary ---")
    correct_count = 0
    valid_count = 0
    
    for res in results:
        # Basic metric: check if simulated is close to expected
        sim = res['simulated']
        exp = res['expected']
        if isinstance(sim, (int, float)) and isinstance(exp, (int, float)):
            valid_count += 1
            # 10% tolerance?
            if exp != 0:
                if abs(sim - exp) / abs(exp) < 0.2: # 20% tolerance
                    correct_count += 1
            else:
                if abs(sim) < 0.1: # absolute for 0
                    correct_count += 1
        
        # Print first few
        if results.index(res) < 5:
             print(f"Model: {res.get('model', 'N/A')}, Prompt: {res['prompt'][:40]}...\n  - Expected: {res['expected']}\n  - Simulated: {res['simulated']}\n")

    if valid_count > 0:
        print(f"Accuracy (within 20%): {correct_count}/{valid_count} = {correct_count/valid_count:.2f}")
    
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate SPICE models from a JSON file.')
    parser.add_argument('json_file', type=str, help='Path to the input JSON file (e.g., outputs_eval.json)')
    args = parser.parse_args()
    evaluate_dataset(json_path=args.json_file)