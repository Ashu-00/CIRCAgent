#!/usr/bin/env python3
"""
SPICE Netlist vs Ideal Circuit Comparison Tool
Compares ngspice simulation results with ideal circuit models
"""

import numpy as np
import subprocess
import tempfile
import os
import re
from scipy import signal
from typing import Dict, Callable, Tuple, Optional, Any
from pathlib import Path


class CircuitComparator:
    """Compare SPICE simulations with ideal circuit models"""
    
    def __init__(self, netlist_path: str):
        self.netlist_path = Path(netlist_path)
        if not self.netlist_path.exists():
            raise FileNotFoundError(f"Netlist not found: {netlist_path}")
    
    def _run_ngspice(self, commands: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run ngspice with given commands and extract data
        Returns: (x_data, y_data) where x is freq/time, y is magnitude/voltage
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create control file
            control_file = Path(tmpdir) / "control.cir"
            output_file = Path(tmpdir) / "output.txt"
            
            # Read netlist
            
            # Read netlist
            if os.path.exists(self.netlist_path):
                with open(self.netlist_path, 'r') as f:
                    netlist_content = f.read()
            else:
                 # Support passing netlist content directly instead of path
                 netlist_content = str(self.netlist_path)

            # Clean netlist
            netlist_content = self.clean_netlist(netlist_content)
            
            # Combine netlist with commands
            full_script = f"{netlist_content}\n\n{commands}\n"
            
            with open(control_file, 'w') as f:
                f.write(full_script)
            
            # Run ngspice in batch mode
            try:
                # On Linux/standard installs, binary is usually 'ngspice'
                # If specifically D:\Spice64\bin\ngspice_con.exe was needed for user, we should check, 
                # but user said OS is Linux. sticking to 'ngspice'.
                cmd = ['ngspice', '-b', str(control_file), '-o', str(output_file)]
                
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=30
                )
                
                if result.returncode != 0:
                    # Don't raise, just return empty data for reward function to handle
                    print(f"ngspice failed: {result.stderr}")
                    return np.array([]), np.array([])
                
                # Parse output
                return self._parse_ngspice_output(output_file)
                
            except subprocess.TimeoutExpired:
                print("ngspice simulation timed out")
                return np.array([]), np.array([])
            except Exception as e:
                print(f"Simulation error: {e}")
                return np.array([]), np.array([])

    @staticmethod
    def clean_netlist(netlist_str: str) -> str:
        """
        Clean the netlist by removing control blocks and interactive commands
        to ensure integrity when injecting our own test harness.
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

            # Skip simulation commands we will provide ourselves
            if sline.startswith(('.tran', '.ac', '.dc', '.op', '.save', '.plot', '.print')):
                continue
            
            # Skip end (we might add it later or it doesn't matter)
            if sline == '.end':
                continue
                
            clean_lines.append(line)
            
        return "\n".join(clean_lines)

    def calculate_reward(self, netlist_content: str, target_specs: Dict[str, Any]) -> float:
        """
        Calculate a reward score (0.0 to 1.0) for a generated netlist against target specs.
        """
        # Update self.netlist_path to be the content (hacky but avoids file IO churn)
        # Ideally we refactor __init__ but this keeps compat
        self.netlist_path = netlist_content
        
        circuit_type = target_specs.get('circuit_type')
        if not circuit_type:
             return 0.0

        # Map 'low-pass filter' -> 'filter' + type='low', etc.
        # This normalization should match what compare() expects
        
        # Base reward for validity
        valid_syntax = True # We assume it's syntax valid if it runs, check later
        
        try:
            # Extract params for compare()
            params = target_specs.get('parameters', {}).copy()
            
            # Run comparison
            # We use Normalized RMSE or Correlation to get a loose score 
            # and invert it to get a reward.
            
            # circuit_type string might be "low-pass filter", need just "filter"
            ctype_core = circuit_type.split()[-1] # "filter", "amplifier", "oscillator"
            if ctype_core not in ['filter', 'amplifier', 'oscillator', 'clipper', 'clamper']:
                 # Try to guess
                 if 'filter' in circuit_type: ctype_core = 'filter'
                 elif 'amplifier' in circuit_type: ctype_core = 'amplifier'
                 elif 'oscillator' in circuit_type: ctype_core = 'oscillator'
            
            # Metric: Normalized RMSE is good because it's scale-independent-ish
            # range is usually 0 (perfect) to >1 (bad).
            # Reward = 1 / (1 + error)
            
            score = self.compare(circuit_type=ctype_core, metric=self.normalized_rmse, **params)
            
            # Safe reward calculation
            if np.isnan(score) or np.isinf(score):
                return 0.0
                
            reward = 1.0 / (1.0 + score)
            return reward
            
        except Exception as e:
            # print(f"Reward calc failed: {e}")
            return 0.0
    
    def _parse_ngspice_output(self, output_file: Path) -> Tuple[np.ndarray, np.ndarray]:
        """Parse ngspice output file to extract data"""
        with open(output_file, 'r') as f:
            content = f.read()
        
        # Look for data in the output
        # Pattern for frequency/time and magnitude/voltage pairs
        x_data = []
        y_data = []
        
        # Find the data section (usually after "Index" line)
        lines = content.split('\n')
        in_data = False
        
        for line in lines:
            # Detect start of data
            if 'Index' in line or 'index' in line:
                in_data = True
                continue
            
            if in_data and line.strip():
                # Try to parse numerical data
                parts = line.split()
                if len(parts) >= 3:  # Index, x_value, y_value
                    try:
                        # Skip index, take x and y
                        x_val = float(parts[1].replace(',', ''))
                        y_val = float(parts[2].replace(',', ''))
                        x_data.append(x_val)
                        y_data.append(y_val)
                    except (ValueError, IndexError):
                        continue
        
        if not x_data:
            raise ValueError("No data found in ngspice output")
        
        return np.array(x_data), np.array(y_data)
    
    def _get_ideal_filter_response(self, filter_type: str, cutoff_freq: float, 
                                   passband_gain_db: float, bandwidth: Optional[float],
                                   freq_points: np.ndarray) -> np.ndarray:
        """Generate ideal filter magnitude response in dB"""
        K = 10**(passband_gain_db / 20)
        wc = 2 * np.pi * cutoff_freq
        
        if filter_type == 'low':
            num = [K * wc]
            den = [1, wc]
        elif filter_type == 'high':
            num = [K, 0]
            den = [1, wc]
        elif filter_type == 'band':
            if bandwidth is None:
                bandwidth = cutoff_freq / 5
            w0 = wc
            bw = 2 * np.pi * bandwidth
            num = [K * bw, 0]
            den = [1, bw, w0**2]
        else:
            raise ValueError(f"Unknown filter type: {filter_type}")
        
        system = signal.TransferFunction(num, den)
        w = 2 * np.pi * freq_points
        _, mag, _ = signal.bode(system, w)
        
        return mag
    
    def _get_ideal_amplifier_response(self, gain_db: float, f_low: Optional[float],
                                     f_high: Optional[float], 
                                     freq_points: np.ndarray) -> np.ndarray:
        """Generate ideal amplifier magnitude response in dB"""
        Av = 10**(gain_db / 20)
        w_H = 2 * np.pi * f_high if f_high else 1e9
        
        if f_low and f_low > 0:
            w_L = 2 * np.pi * f_low
            num = [Av * w_H, 0]
            den = np.convolve([1, w_L], [1, w_H])
        else:
            num = [Av * w_H]
            den = [1, w_H]
        
        system = signal.TransferFunction(num, den)
        w = 2 * np.pi * freq_points
        _, mag, _ = signal.bode(system, w)
        
        return mag
    
    def _get_ideal_oscillator_output(self, freq_hz: float, v_peak: float,
                                    time_points: np.ndarray) -> np.ndarray:
        """Generate ideal oscillator output"""
        return v_peak * np.sin(2 * np.pi * freq_hz * time_points)
    
    def _get_ideal_clipper_output(self, v_in: np.ndarray, limit: float,
                                  direction: str) -> np.ndarray:
        """Generate ideal clipper output"""
        if direction == 'positive':
            return np.where(v_in > limit, limit, v_in)
        elif direction == 'negative':
            neg_limit = -abs(limit)
            return np.where(v_in < neg_limit, neg_limit, v_in)
        elif direction == 'both':
            return np.clip(v_in, -abs(limit), abs(limit))
        else:
            raise ValueError(f"Unknown direction: {direction}")
    
    def _get_ideal_clamper_output(self, v_in: np.ndarray, v_in_peak: float,
                                 direction: str) -> np.ndarray:
        """Generate ideal clamper output"""
        if direction == 'positive':
            return v_in + v_in_peak
        else:
            return v_in - v_in_peak
    
    def compare(self, circuit_type: str, metric: Callable = None, **params) -> float:
        """
        Main comparison function
        
        Args:
            circuit_type: Type of circuit ('filter', 'amplifier', 'oscillator', 'clipper', 'clamper')
            metric: Comparison function (default: MSE). Should accept (ideal, simulated) arrays
            **params: Circuit-specific parameters
        
        Returns:
            Comparison score (lower is better for MSE-like metrics)
        """
        if metric is None:
            metric = self.mse
        
        if circuit_type in ['filter', 'amplifier']:
            return self._compare_frequency_domain(circuit_type, metric, **params)
        elif circuit_type in ['oscillator', 'clipper', 'clamper']:
            return self._compare_time_domain(circuit_type, metric, **params)
        else:
            raise ValueError(f"Unknown circuit type: {circuit_type}")
    
    def _compare_frequency_domain(self, circuit_type: str, metric: Callable, **params) -> float:
        """Compare frequency domain circuits (filters, amplifiers)"""
        # Generate AC analysis commands
        start_freq = params.get('start_freq', 1)
        stop_freq = params.get('stop_freq', 1e6)
        points_per_decade = params.get('points_per_decade', 20)
        output_node = params.get('output_node', 'vout')
        input_node = params.get('input_node', 'vin')
        
        commands = f"""
.control
ac dec {points_per_decade} {start_freq} {stop_freq}
print frequency vdb({output_node})
quit
.endc
"""
        
        # Run simulation
        freq_sim, mag_sim = self._run_ngspice(commands)
        
        # Generate ideal response
        if circuit_type == 'filter':
            filter_type = params.get('filter_type', 'low')
            cutoff_freq = params.get('cutoff_freq', 1000)
            passband_gain_db = params.get('passband_gain_db', 0)
            bandwidth = params.get('bandwidth', None)
            
            mag_ideal = self._get_ideal_filter_response(
                filter_type, cutoff_freq, passband_gain_db, bandwidth, freq_sim
            )
        
        elif circuit_type == 'amplifier':
            gain_db = params.get('gain_db', 20)
            f_low = params.get('f_low', None)
            f_high = params.get('f_high', None)
            
            mag_ideal = self._get_ideal_amplifier_response(
                gain_db, f_low, f_high, freq_sim
            )
        
        # Calculate metric
        return metric(mag_ideal, mag_sim)
    
    def _compare_time_domain(self, circuit_type: str, metric: Callable, **params) -> float:
        """Compare time domain circuits (oscillators, clippers, clampers)"""
        # Generate transient analysis commands
        t_start = params.get('t_start', 0)
        t_stop = params.get('t_stop', 0.01)
        t_step = params.get('t_step', None)
        output_node = params.get('output_node', 'vout')
        input_node = params.get('input_node', 'vin')
        
        # Auto-calculate step if not provided
        if t_step is None:
            t_step = (t_stop - t_start) / 1000
        
        commands = f"""
.control
tran {t_step} {t_stop} {t_start}
print time v({output_node})
quit
.endc
"""
        
        # Run simulation
        time_sim, v_out_sim = self._run_ngspice(commands)
        
        # Generate ideal response
        if circuit_type == 'oscillator':
            freq_hz = params.get('freq_hz', 1000)
            v_peak = params.get('v_peak', 5)
            
            v_out_ideal = self._get_ideal_oscillator_output(freq_hz, v_peak, time_sim)
        
        elif circuit_type == 'clipper':
            # Need to get input signal for clipper
            commands_in = f"""
.control
tran {t_step} {t_stop} {t_start}
print time v({input_node})
quit
.endc
"""
            time_in, v_in_sim = self._run_ngspice(commands_in)
            
            limit = params.get('param_voltage', 5)
            direction = params.get('direction', 'positive')
            
            v_out_ideal = self._get_ideal_clipper_output(v_in_sim, limit, direction)
        
        elif circuit_type == 'clamper':
            # Need input signal for clamper
            commands_in = f"""
.control
tran {t_step} {t_stop} {t_start}
print time v({input_node})
quit
.endc
"""
            time_in, v_in_sim = self._run_ngspice(commands_in)
            
            v_in_peak = params.get('v_in_peak', 5)
            direction = params.get('direction', 'positive')
            
            v_out_ideal = self._get_ideal_clamper_output(v_in_sim, v_in_peak, direction)
        
        # Calculate metric
        return metric(v_out_ideal, v_out_sim)
    
    # ==========================================
    # Comparison Metrics
    # ==========================================
    
    @staticmethod
    def mse(ideal: np.ndarray, simulated: np.ndarray) -> float:
        """Mean Squared Error"""
        # Ensure same length
        min_len = min(len(ideal), len(simulated))
        return np.mean((ideal[:min_len] - simulated[:min_len])**2)
    
    @staticmethod
    def rmse(ideal: np.ndarray, simulated: np.ndarray) -> float:
        """Root Mean Squared Error"""
        return np.sqrt(CircuitComparator.mse(ideal, simulated))
    
    @staticmethod
    def mae(ideal: np.ndarray, simulated: np.ndarray) -> float:
        """Mean Absolute Error"""
        min_len = min(len(ideal), len(simulated))
        return np.mean(np.abs(ideal[:min_len] - simulated[:min_len]))
    
    @staticmethod
    def max_error(ideal: np.ndarray, simulated: np.ndarray) -> float:
        """Maximum Absolute Error"""
        min_len = min(len(ideal), len(simulated))
        return np.max(np.abs(ideal[:min_len] - simulated[:min_len]))
    
    @staticmethod
    def correlation(ideal: np.ndarray, simulated: np.ndarray) -> float:
        """Pearson Correlation Coefficient (higher is better, so return 1-r for minimization)"""
        min_len = min(len(ideal), len(simulated))
        corr = np.corrcoef(ideal[:min_len], simulated[:min_len])[0, 1]
        return 1 - corr  # Return 1-r so lower is still better
    
    @staticmethod
    def normalized_rmse(ideal: np.ndarray, simulated: np.ndarray) -> float:
        """Normalized RMSE (RMSE / range of ideal)"""
        rmse = CircuitComparator.rmse(ideal, simulated)
        ideal_range = np.max(ideal) - np.min(ideal)
        if ideal_range == 0:
            return rmse
        return rmse / ideal_range


# ==========================================
# Example Usage
# ==========================================

if __name__ == "__main__":
    # Example: Compare a low-pass filter
    netlist_file = "rc.cir"
    
    # Check if example netlist exists
    if not Path(netlist_file).exists():
        print(f"Example netlist '{netlist_file}' not found.")
        print("\nExample usage:")
        print("="*60)
        print("""
# Create a netlist file (e.g., lowpass_filter.cir):
# Low Pass RC Filter
.title RC Low Pass Filter
Vin vin 0 AC 1
R1 vin vout 1k
C1 vout 0 159n
.end

# Then run:
comparator = CircuitComparator('lowpass_filter.cir')

# For frequency domain (filter/amplifier):
score = comparator.compare(
    circuit_type='filter',
    metric=CircuitComparator.mse,  # or rmse, mae, max_error, etc.
    filter_type='low',
    cutoff_freq=1000,
    passband_gain_db=0,
    output_node='vout',
    input_node='vin',
    start_freq=1,
    stop_freq=1e6
)
print(f"MSE Score: {score}")

# For time domain (oscillator/clipper/clamper):
score = comparator.compare(
    circuit_type='oscillator',
    metric=CircuitComparator.rmse,
    freq_hz=1000,
    v_peak=5,
    output_node='vout',
    t_stop=0.005,
    t_step=1e-6
)
print(f"RMSE Score: {score}")
        """)
        print("="*60)
    else:
        # Run comparison
        comparator = CircuitComparator(netlist_file)
        
        score = comparator.compare(
            circuit_type='filter',
            metric=CircuitComparator.mse,
            filter_type='low',
            cutoff_freq=1000,
            passband_gain_db=0,
            output_node='vout',
            input_node='vin',
            start_freq=1,
            stop_freq=1e6
        )
        
        print(f"Comparison Score (MSE): {score:.6f}")