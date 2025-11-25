#!/usr/bin/env python3
"""
main.py
Combined EEG visualization tool with both Streamlit and standalone matplotlib modes.
Streamlit mode: streamlit run main.py
Standalone mode: python main.py --port /dev/tty.usbmodemXXXXX --channels 10 --fs 500
"""

import argparse
import datetime
import os
import sys
import threading
import time
from collections import deque

import matplotlib

# STREAMLIT DETECTION
try:
    import streamlit as st
    HAVE_STREAMLIT = True
    matplotlib.use('Agg')  # set backend before importing pyplot
except ImportError:
    HAVE_STREAMLIT = False

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import serial


# SCIPY DETECTION
try:
    from scipy import signal
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False
    print("[WARN] SciPy not found. Advanced filtering disabled.")


# DIRECTORY SETUP
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

OUTPUT_DIR = "captures"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)


# DEFAULT PARAMETERS
DEFAULT_SAMPLING_RATE = 500.0  # Hz
DEFAULT_WINDOW_SECONDS = 5.0   # Display window
DEFAULT_HISTORY_SECONDS = 120.0  # Total buffer size
DEFAULT_LAG = 0.5

# Filter parameters
NOTCH_FREQUENCY = 60.0  # Hz, powerline noise
BANDPASS_LOW = 0.5      # Hz
BANDPASS_HIGH = 40.0    # Hz

# Display parameters
CHANNEL_VERTICAL_SPACING = 4.0  # Standard units between channels
MAX_SMOOTHING_FACTOR = 0.5      # Maximum smoothing as fraction of sampling rate
ARTIFACT_THRESHOLD = 7.0


# THREAD-SAFE BUFFER
class EegBuffer:
    """Thread-safe ring buffer for streaming EEG data."""
    
    def __init__(self, num_channels, sampling_rate, window_seconds, history_seconds=DEFAULT_HISTORY_SECONDS):
        self.num_channels = num_channels
        self.sampling_rate = sampling_rate
        self.window_seconds = window_seconds
        self.history_seconds = max(history_seconds, window_seconds)
        self.max_length = int(self.history_seconds * self.sampling_rate)
        
        self._buffer = deque(maxlen=self.max_length)
        self._lock = threading.Lock()
    
    def append_sample(self, sample):
        """Add single sample to buffer."""
        value_array = np.asarray(sample, dtype=float)
        with self._lock:
            self._buffer.append(value_array)
    
    def get_snapshot(self):
        """Return copy of current buffer as numpy array."""
        with self._lock:
            if not self._buffer:
                return np.empty((0, self.num_channels), dtype=float)
            return np.stack(self._buffer, axis=0)
    
    def get_last_seconds(self, seconds):
        """Retrieve last N seconds of data."""
        num_samples = int(seconds * self.sampling_rate)
        with self._lock:
            if not self._buffer:
                return np.empty((0, self.num_channels), dtype=float)
            data = np.stack(self._buffer, axis=0)
        
        if len(data) < num_samples:
            return data
        return data[-num_samples:]


# SERIAL READER THREAD
def serial_reader_thread(port, baud_rate, num_channels, buffer, stop_event, enable_csv=True):
    """Background thread for reading serial data without blocking UI."""
    
    print(f"[THREAD] Serial reader started for {port}")
    
    # Attempt connection
    try:
        serial_connection = serial.Serial(port, baudrate=baud_rate, timeout=1.0)
        time.sleep(1.0)  # Stabilization delay
    except serial.SerialException as e:
        print(f"[ERROR] Could not open serial port {port}: {e}")
        stop_event.set()
        return
    
    # Send CSV mode command
    if enable_csv:
        try:
            serial_connection.write(b"csv_on\n")
            serial_connection.flush()
        except Exception as e:
            print(f"[WARN] Failed to send start command: {e}")
    
    # Main reading loop
    while not stop_event.is_set():
        try:
            raw_line = serial_connection.readline()
            if not raw_line:
                continue
            
            # Decode with error handling
            try:
                decoded_line = raw_line.decode("utf-8", errors="ignore").strip()
            except UnicodeDecodeError:
                continue
            
            if not decoded_line:
                continue
            
            # Parse CSV line
            line_parts = decoded_line.split(",")
            
            if len(line_parts) < num_channels:
                continue
            
            # Convert to floats
            parsed_values = []
            for part in line_parts[:num_channels]:
                try:
                    parsed_values.append(float(part))
                except ValueError:
                    parsed_values.append(0.0)
            
            buffer.append_sample(parsed_values)
            
        except serial.SerialException:
            print("[ERROR] Serial connection lost.")
            break
        except Exception:
            # Silent recovery from individual line errors
            continue
    
    serial_connection.close()
    print("[THREAD] Serial reader stopped.")


# SIGNAL PROCESSING - FILTER DESIGN
def design_digital_filters(sampling_rate, notch_freq=NOTCH_FREQUENCY, 
                          bandpass_range=(BANDPASS_LOW, BANDPASS_HIGH)):
    """Design notch and bandpass filters for EEG processing."""
    
    filter_dict = {
        "notch_b": None, "notch_a": None,
        "bandpass_b": None, "bandpass_a": None
    }
    
    if not HAVE_SCIPY:
        return filter_dict
    
    nyquist_freq = 0.5 * sampling_rate
    
    # Notch filter for powerline noise
    normalized_notch = notch_freq / nyquist_freq
    quality_factor = 30.0
    try:
        coeff_b, coeff_a = signal.iirnotch(normalized_notch, quality_factor)
        filter_dict["notch_b"], filter_dict["notch_a"] = coeff_b, coeff_a
    except Exception as e:
        print(f"[WARN] Notch filter design failed: {e}")
    
    # Bandpass filter for EEG frequency range
    low_cutoff, high_cutoff = bandpass_range
    normalized_band = [low_cutoff / nyquist_freq, high_cutoff / nyquist_freq]
    try:
        coeff_b, coeff_a = signal.butter(4, normalized_band, btype="bandpass")
        filter_dict["bandpass_b"], filter_dict["bandpass_a"] = coeff_b, coeff_a
    except Exception as e:
        print(f"[WARN] Bandpass filter design failed: {e}")
    
    return filter_dict


# SIGNAL PROCESSING
def apply_signal_processing(data_array, sampling_rate, processing_state):
    """Apply active filters and smoothing to data snapshot."""
    
    if data_array.size == 0:
        return data_array
    
    processed_data = np.asarray(data_array, dtype=float)
    
    # Apply digital filters if available
    if HAVE_SCIPY:
        # Notch filter
        if processing_state["notch_enabled"] and processing_state["notch_b"] is not None:
            processed_data = signal.lfilter(
                processing_state["notch_b"],
                processing_state["notch_a"],
                processed_data,
                axis=0
            )
        
        # Bandpass filter
        if processing_state["bandpass_enabled"] and processing_state["bandpass_b"] is not None:
            processed_data = signal.lfilter(
                processing_state["bandpass_b"],
                processing_state["bandpass_a"],
                processed_data,
                axis=0
            )
    
    # Moving average smoothing
    window_size = processing_state["smoothing_window"]
    if window_size > 1:
        kernel = np.ones(window_size) / window_size
        for channel_idx in range(processed_data.shape[1]):
            processed_data[:, channel_idx] = np.convolve(
                processed_data[:, channel_idx],
                kernel,
                mode="same"
            )
    
    return processed_data


def detect_artifacts(data):
    """Detect channels with artifacts."""
    
    if data.size == 0:
        return np.array([], dtype=bool)
    
    rms = np.sqrt(np.mean(data**2, axis=0) + 1e-6)
    ptp = data.max(axis=0) - data.min(axis=0)
    
    return ptp > (ARTIFACT_THRESHOLD * rms)


# DATA SAVING
def save_capture_to_file(buffer, duration_seconds, num_channels, sampling_rate):
    """Save requested duration of buffer data to CSV file."""
    
    data_to_save = buffer.get_last_seconds(duration_seconds)
    
    if len(data_to_save) == 0:
        print("[WARN] No data available to save.")
        return None, "no data"
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(
        OUTPUT_DIR,
        f"eeg_capture_{int(duration_seconds)}s_{timestamp}.csv"
    )
    
    # Create CSV with time column
    header_line = "time_offset," + ",".join([f"ch{i+1}" for i in range(num_channels)])
    time_column = np.linspace(-len(data_to_save)/sampling_rate, 0, len(data_to_save))
    output_data = np.column_stack((time_column, data_to_save))
    
    np.savetxt(filename, output_data, delimiter=",", header=header_line, comments="")
    print(f"[SAVE] Wrote {len(data_to_save)} samples to {filename}")
    
    return filename, f"saved {len(data_to_save)} samples"


def save_screenshot_to_file(figure):
    """Save current figure as PNG screenshot."""
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(OUTPUT_DIR, f"screenshot_{timestamp}.png")
    figure.savefig(filename, dpi=150)
    print(f"[SAVE] Screenshot saved: {filename}")


#######################################################
# MATPLOTLIB STANDALONE MODE
#######################################################

def create_visualization_figure(num_channels, sampling_rate, window_seconds):
    """Create matplotlib figure with time and frequency domain plots."""
    
    plt.style.use("default")
    fig = plt.figure(figsize=(12, 8))
    grid_spec = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.3)
    
    # Time domain plot
    axis_time = fig.add_subplot(grid_spec[0, 0])
    axis_time.set_title(f"Live EEG ({num_channels} channels) | {sampling_rate} Hz")
    axis_time.set_xlabel("Time (s)")
    axis_time.set_ylabel("Amplitude (normalized)")
    axis_time.grid(True, alpha=0.3)
    
    # Frequency domain plot
    axis_fft = fig.add_subplot(grid_spec[1, 0])
    axis_fft.set_title("Spectrum Analysis (Focus Channel)")
    axis_fft.set_xlabel("Frequency (Hz)")
    axis_fft.set_ylabel("Magnitude")
    axis_fft.grid(True, alpha=0.3)
    
    # Create line objects for time domain
    channel_offsets = np.arange(num_channels) * CHANNEL_VERTICAL_SPACING
    lines_time = []
    
    for channel_idx in range(num_channels):
        line_obj, = axis_time.plot([], [], lw=1.2)
        lines_time.append(line_obj)
        
        # Channel labels
        axis_time.text(
            -window_seconds, channel_offsets[channel_idx],
            f"Ch{channel_idx+1}",
            va="center", fontsize=8, fontweight="bold"
        )
    
    # Create FFT line
    line_fft, = axis_fft.plot([], [], color="orange", lw=1.5)
    
    # Set axis limits
    axis_time.set_xlim(-window_seconds, 0)
    axis_time.set_ylim(-2, channel_offsets[-1] + 4)
    axis_fft.set_xlim(0, 60)
    
    return fig, axis_time, axis_fft, lines_time, line_fft, channel_offsets


def create_keyboard_handler(processing_state, buffer, figure, num_channels, 
                           sampling_rate, stop_event):
    """Create keyboard event handler for interactive controls."""
    
    def on_key_press(event):
        if not event.key:
            return
        
        key_pressed = event.key.lower()
        
        # Pause/Resume
        if key_pressed == ' ':
            processing_state["paused"] = not processing_state["paused"]
            print(f"[UI] Paused: {processing_state['paused']}")
        
        # Toggle notch filter
        elif key_pressed == 'n':
            if HAVE_SCIPY:
                processing_state["notch_enabled"] = not processing_state["notch_enabled"]
                print(f"[UI] Notch (60Hz): {processing_state['notch_enabled']}")
            else:
                print("[UI] SciPy missing, cannot toggle Notch.")
        
        # Toggle bandpass filter
        elif key_pressed == 'f':
            if HAVE_SCIPY:
                processing_state["bandpass_enabled"] = not processing_state["bandpass_enabled"]
                print(f"[UI] Bandpass (0.5-40Hz): {processing_state['bandpass_enabled']}")
            else:
                print("[UI] SciPy missing, cannot toggle Bandpass.")
        
        # Decrease gain
        elif key_pressed == 'g':
            processing_state["display_gain"] *= 0.8
            print(f"[UI] Gain decreased: {processing_state['display_gain']:.2f}")
        
        # Increase gain
        elif key_pressed == 'h':
            processing_state["display_gain"] *= 1.25
            print(f"[UI] Gain increased: {processing_state['display_gain']:.2f}")
        
        # Decrease smoothing
        elif key_pressed == '[':
            processing_state["smoothing_window"] = max(1, processing_state["smoothing_window"] - 1)
            print(f"[UI] Smoothing window: {processing_state['smoothing_window']}")
        
        # Increase smoothing
        elif key_pressed == ']':
            max_smoothing = int(sampling_rate * MAX_SMOOTHING_FACTOR)
            processing_state["smoothing_window"] = min(
                max_smoothing,
                processing_state["smoothing_window"] + 1
            )
            print(f"[UI] Smoothing window: {processing_state['smoothing_window']}")
        
        # Cycle focus channel
        elif key_pressed == 'c':
            processing_state["focus_channel"] = (processing_state["focus_channel"] + 1) % num_channels
            print(f"[UI] Focus channel: {processing_state['focus_channel'] + 1}")
        
        # Save 5 seconds
        elif key_pressed == '1':
            save_capture_to_file(buffer, 5.0, num_channels, sampling_rate)
        
        # Save 30 seconds
        elif key_pressed == '2':
            save_capture_to_file(buffer, 30.0, num_channels, sampling_rate)
        
        # Save 60 seconds
        elif key_pressed == '3':
            save_capture_to_file(buffer, 60.0, num_channels, sampling_rate)
        
        # Screenshot
        elif key_pressed == 's':
            save_screenshot_to_file(figure)
        
        # Quit
        elif key_pressed == 'q':
            print("[UI] Quitting...")
            stop_event.set()
            plt.close(figure)
    
    return on_key_press


def create_animation_updater(buffer, processing_state, sampling_rate, window_seconds,
                            lines_time, line_fft, axis_fft, channel_offsets, num_channels):
    """Create animation update function for matplotlib."""
    
    def update_animation_frame(frame):
        if processing_state["paused"]:
            return lines_time + [line_fft]
        
        # Get data snapshot
        raw_data = buffer.get_snapshot()
        if len(raw_data) < 2:
            return lines_time + [line_fft]
        
        # Slice to display window
        samples_needed = int(sampling_rate * window_seconds)
        if len(raw_data) > samples_needed:
            display_data = raw_data[-samples_needed:]
        else:
            display_data = raw_data
        
        # Apply signal processing
        processed_data = apply_signal_processing(display_data, sampling_rate, processing_state)
        
        # Normalize for display
        channel_means = np.mean(processed_data, axis=0)
        channel_stds = np.std(processed_data, axis=0) + 1e-6
        
        # Update time domain lines
        time_axis = np.linspace(-len(processed_data)/sampling_rate, 0, len(processed_data))
        
        for channel_idx in range(num_channels):
            normalized_signal = (
                (processed_data[:, channel_idx] - channel_means[channel_idx])
                / channel_stds[channel_idx]
            )
            scaled_signal = (
                normalized_signal * processing_state["display_gain"]
                + channel_offsets[channel_idx]
            )
            lines_time[channel_idx].set_data(time_axis, scaled_signal)
        
        # Update FFT for focus channel
        focus_idx = processing_state["focus_channel"]
        focus_signal = processed_data[:, focus_idx]
        
        if len(focus_signal) > sampling_rate:
            # Remove DC offset
            focus_signal = focus_signal - np.mean(focus_signal)
            
            # Compute FFT
            frequencies = np.fft.rfftfreq(len(focus_signal), 1/sampling_rate)
            magnitudes = np.abs(np.fft.rfft(focus_signal))
            magnitudes = magnitudes / (len(focus_signal) * 0.5)
            
            line_fft.set_data(frequencies, magnitudes)
            
            # Auto-scale y-axis
            max_magnitude = np.max(magnitudes[1:]) if len(magnitudes) > 1 else 1.0
            axis_fft.set_ylim(0, max_magnitude * 1.2)
            
            # Update title with filter status
            status_string = f"Ch{focus_idx+1} FFT"
            if processing_state["notch_enabled"]:
                status_string += " | Notch"
            if processing_state["bandpass_enabled"]:
                status_string += " | Bandpass"
            axis_fft.set_title(status_string)
        
        return lines_time + [line_fft]
    
    return update_animation_frame


def run_eeg_visualizer(args):
    """Main application entry point for matplotlib mode."""
    
    print("\n" + "="*60)
    print("REAL-TIME EEG VISUALIZER")
    print("="*60)
    
    num_channels = args.channels
    sampling_rate = args.fs
    window_seconds = args.window
    
    # Initialize buffer
    eeg_buffer = EegBuffer(
        num_channels=num_channels,
        sampling_rate=sampling_rate,
        window_seconds=window_seconds,
        history_seconds=DEFAULT_HISTORY_SECONDS
    )
    
    # Start serial reader thread
    stop_event = threading.Event()
    serial_thread = threading.Thread(
        target=serial_reader_thread,
        args=(args.port, args.baud, num_channels, eeg_buffer, stop_event, True),
        daemon=True
    )
    serial_thread.start()
    
    # Design filters
    filter_coefficients = design_digital_filters(sampling_rate)
    
    # Initialize processing state
    processing_state = {
        "paused": False,
        "notch_enabled": False,
        "bandpass_enabled": False,
        "smoothing_window": 1,
        "display_gain": 1.0,
        "focus_channel": 0,
        "notch_b": filter_coefficients["notch_b"],
        "notch_a": filter_coefficients["notch_a"],
        "bandpass_b": filter_coefficients["bandpass_b"],
        "bandpass_a": filter_coefficients["bandpass_a"]
    }
    
    # Create visualization
    fig, ax_time, ax_fft, lines_time, line_fft, channel_offsets = create_visualization_figure(
        num_channels, sampling_rate, window_seconds
    )
    
    # Setup keyboard handler
    key_handler = create_keyboard_handler(
        processing_state, eeg_buffer, fig, num_channels, sampling_rate, stop_event
    )
    fig.canvas.mpl_connect('key_press_event', key_handler)
    
    # Create animation updater
    animation_updater = create_animation_updater(
        eeg_buffer, processing_state, sampling_rate, window_seconds,
        lines_time, line_fft, ax_fft, channel_offsets, num_channels
    )
    
    # Start animation
    anim = animation.FuncAnimation(
        fig, animation_updater, interval=50, blit=False
    )
    
    # Print controls
    print("\n[INFO] Keyboard Controls:")
    print("  [SPACE]  Pause/Resume")
    print("  [N]      Toggle Notch Filter (60Hz)")
    print("  [F]      Toggle Bandpass Filter (0.5-40Hz)")
    print("  [G/H]    Decrease/Increase Gain")
    print("  [[/]]    Decrease/Increase Smoothing")
    print("  [C]      Cycle Focus Channel")
    print("  [1/2/3]  Save last 5s/30s/60s to CSV")
    print("  [S]      Save Screenshot")
    print("  [Q]      Quit")
    print("\n[INFO] Visualization started. Close window or press Q to stop.")
    
    # Run visualization
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        serial_thread.join(timeout=1.0)
        print("\n[INFO] Cleanup complete. Exiting.")


#######################################################
# STREAMLIT MODE
#######################################################

if HAVE_STREAMLIT:
    
    def plot_time_domain(data, time_axis, num_channels, state):
        """Create detailed matplotlib time domain plot."""
        
        fig = plt.figure(figsize=(14, 8), facecolor='white')
        ax = fig.add_subplot(111)
        
        # calculate offsets and scaling
        offsets = np.arange(num_channels) * CHANNEL_VERTICAL_SPACING
        artifacts = detect_artifacts(data)
        
        if state["auto_scale"]:
            scales = np.sqrt(np.mean(data**2, axis=0) + 1e-6)
        else:
            scales = np.std(data, axis=0) + 1e-6
        
        means = np.mean(data, axis=0)
        
        # plot each channel
        for ch in range(num_channels):
            normalized = (data[:, ch] - means[ch]) / scales[ch]
            scaled = normalized * state["display_gain"] + offsets[ch]
            
            color = '#d62728' if artifacts[ch] else '#1f77b4'
            linewidth = 1.8 if artifacts[ch] else 1.0
            alpha = 0.9 if artifacts[ch] else 0.8
            
            ax.plot(time_axis, scaled, color=color, linewidth=linewidth, alpha=alpha)
            
            # channel label in axis coords (x=0 means left edge)
            ax.text(
                0.0, offsets[ch], f'Ch{ch+1}',
                transform=ax.get_yaxis_transform(),
                va='center', ha='right',
                fontsize=9, fontweight='bold',
                color=color if artifacts[ch] else 'black'
            )
        
        # styling
        ax.set_xlim(time_axis[0], time_axis[-1])
        ax.set_ylim(offsets[0] - 2, offsets[-1] + 2)
        ax.set_xlabel('Time (seconds)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Amplitude', fontsize=11, fontweight='bold')
        
        # title with filter status
        title = f'EEG Time Domain - {num_channels} Channels @ {state["fs"]:.0f} Hz'
        if state["notch_enabled"]:
            title += ' | Notch'
        if state["bandpass_enabled"]:
            title += ' | Bandpass'
        ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
        
        # grid
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.axvline(x=time_axis[-1], color='red', linestyle='--', linewidth=1.5, alpha=0.5)
        
        # clean up
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        return fig
    
    
    def plot_fft(data, fs, focus_channel, state):
        """Create detailed matplotlib fft plot."""
        
        fig = plt.figure(figsize=(14, 4), facecolor='white')
        ax = fig.add_subplot(111)
        
        signal_data = data[:, focus_channel]
        signal_data = signal_data - np.mean(signal_data)
        
        if len(signal_data) > fs:
            # compute fft
            freqs = np.fft.rfftfreq(len(signal_data), 1/fs)
            mags = np.abs(np.fft.rfft(signal_data))
            mags = mags / (len(signal_data) * 0.5)
            
            # limit to 60 Hz
            mask = freqs <= 60
            freqs = freqs[mask]
            mags = mags[mask]
            
            # plot spectrum
            ax.plot(freqs, mags, color='#ff7f0e', linewidth=1.5, alpha=0.8)
            ax.fill_between(freqs, mags, alpha=0.3, color='#ff7f0e')
            
            # show frequency bands if enabled
            if state["show_bands"]:
                bands = [
                    ("Delta", 0.5, 3.0, '#e0f2f1'),
                    ("Theta", 4.0, 7.0, '#b2dfdb'),
                    ("Alpha", 8.0, 12.0, '#80cbc4'),
                    ("Beta", 13.0, 30.0, '#4db6ac'),
                    ("Gamma", 30.0, 45.0, '#26a69a')
                ]
                
                y_max = np.max(mags[1:]) if len(mags) > 1 else 1.0
                
                for name, low, high, color in bands:
                    ax.axvspan(low, high, alpha=0.2, color=color, label=name)
                    mid = (low + high) / 2
                    ax.text(mid, y_max * 0.95, name, ha='center', va='top',
                           fontsize=8, fontweight='bold')
        
        # styling
        ax.set_xlim(0, 60)
        ax.set_xlabel('Frequency (Hz)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Magnitude', fontsize=11, fontweight='bold')
        
        title = f'Power Spectrum - Channel {focus_channel + 1}'
        ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
        
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        if state["show_bands"]:
            ax.legend(loc='upper right', fontsize=8, framealpha=0.9)
        
        plt.tight_layout()
        return fig
    
    
    def create_state(fs, gain, smooth_window, filters, lag_seconds=DEFAULT_LAG, window_seconds=DEFAULT_WINDOW_SECONDS):
        """Create processing state dict."""
        
        return {
            "notch_enabled": False,
            "bandpass_enabled": False,
            "smoothing_window": smooth_window,
            "display_gain": gain,
            "focus_channel": 0,
            "notch_b": filters["notch_b"],
            "notch_a": filters["notch_a"],
            "bandpass_b": filters["bandpass_b"],
            "bandpass_a": filters["bandpass_a"],
            "auto_scale": False,
            "show_bands": False,
            "lag_seconds": lag_seconds,
            "window_seconds": window_seconds,
            "fs": fs
        }
    
    
    @st.fragment(run_every=0.3)
    def visualization_loop(num_channels, fs, window_seconds):
        """Auto-refreshing visualization with lag compensation."""
        
        if not st.session_state.running or st.session_state.buffer is None:
            return
        
        # get data snapshot
        data = st.session_state.buffer.get_snapshot()
        
        if len(data) < 2:
            st.warning("waiting for data...")
            return
        
        # apply lag compensation with smooth scrolling
        state = st.session_state.processing_state
        lag_sec = float(state.get("lag_seconds", 0.0))
        
        samples_needed = int(fs * window_seconds)
        lag_samples = int(fs * lag_sec)
        num_samples = len(data)
        
        # Not enough data yet: just use the latest chunk
        if num_samples <= samples_needed + lag_samples:
            display_data = data[-samples_needed:] if num_samples > samples_needed else data
        else:
            # Initialize end index the first time we have enough samples
            if st.session_state.plot_end_index is None:
                st.session_state.plot_end_index = num_samples - lag_samples
                st.session_state.start_plot_time = time.time()
            
            # Advance end index based on elapsed time (smooth scrolling)
            if not st.session_state.paused:
                elapsed = time.time() - st.session_state.start_plot_time
                advance_samples = int(elapsed * fs)
                
                target_end = num_samples - lag_samples  # can't go past live-lag edge
                end_idx = min(st.session_state.plot_end_index + advance_samples, target_end)
                
                # commit new position + reset timer for next frame
                st.session_state.plot_end_index = end_idx
                st.session_state.start_plot_time = time.time()
            else:
                # paused: keep showing same window
                end_idx = st.session_state.plot_end_index
            
            start_idx = max(0, end_idx - samples_needed)
            display_data = data[start_idx:end_idx]
        
        # process signal
        processed = apply_signal_processing(display_data, fs, state)
        
        # optional lightweight downsampling for plotting only
        max_points = 1200
        if len(processed) > max_points:
            step = len(processed) // max_points
            processed = processed[::step]
        
        # create time axis - always span full window width
        n = len(processed)
        time_axis = np.linspace(-window_seconds, 0, n)
        
        # plot time domain
        fig_time = plot_time_domain(processed, time_axis, num_channels, state)
        st.pyplot(fig_time, width="stretch")
        plt.close(fig_time)
        
        # plot fft
        if len(processed) > fs:
            fig_fft = plot_fft(processed, fs, state["focus_channel"], state)
            st.pyplot(fig_fft, width="stretch")
            plt.close(fig_fft)
    
    
    def run_streamlit_app():
        """Streamlit main function."""
        
        st.set_page_config(page_title="EEG Viewer", layout="wide")
        
        # initialize session state
        if "running" not in st.session_state:
            st.session_state.running = False
        if "paused" not in st.session_state:
            st.session_state.paused = False
        if "buffer" not in st.session_state:
            st.session_state.buffer = None
        if "stop_event" not in st.session_state:
            st.session_state.stop_event = threading.Event()
        if "processing_state" not in st.session_state:
            st.session_state.processing_state = None
        if "serial_thread" not in st.session_state:
            st.session_state.serial_thread = None
        if "plot_end_index" not in st.session_state:
            st.session_state.plot_end_index = None
        if "start_plot_time" not in st.session_state:
            st.session_state.start_plot_time = None
        
        st.title("Real-Time EEG Visualization")
        
        # sidebar configuration
        with st.sidebar:
            st.header("Configuration")
            
            # connection settings
            with st.expander("Connection", expanded=True):
                port = st.text_input("Serial Port", value="/dev/tty.usbmodem155143201")
                baud = st.number_input("Baud Rate", value=115200, step=9600)
                num_channels = st.number_input("Channels", value=10, min_value=1, max_value=32)
                fs = st.number_input("Sampling Rate (Hz)", value=500.0, min_value=1.0)
                window_seconds = st.number_input("Window (s)", value=5.0, min_value=1.0, max_value=30.0)
            
            # display settings
            with st.expander("Display", expanded=True):
                gain = st.slider("Gain", 0.1, 10.0, 2.0)
                smooth_ms = st.slider("Smoothing (ms)", 0, 100, 20)
                lag_sec = st.slider("Display Lag (s)", 0.0, 3.0, 0.5, 0.1)
                
                if st.session_state.processing_state:
                    # reset scroll state if window or lag changed
                    if st.session_state.running:
                        if (window_seconds != st.session_state.processing_state["window_seconds"] or
                            lag_sec != st.session_state.processing_state["lag_seconds"]):
                            st.session_state.plot_end_index = None
                            st.session_state.start_plot_time = time.time()
                    
                    st.session_state.processing_state["display_gain"] = gain
                    st.session_state.processing_state["smoothing_window"] = max(1, int((smooth_ms/1000)*fs))
                    st.session_state.processing_state["lag_seconds"] = lag_sec
                    st.session_state.processing_state["window_seconds"] = window_seconds
            
            # filters
            with st.expander("Filters"):
                notch_enabled = st.checkbox("Notch Filter (60 Hz)", False)
                bandpass_enabled = st.checkbox("Bandpass (0.5-40 Hz)", False)
                
                if st.session_state.processing_state:
                    st.session_state.processing_state["notch_enabled"] = notch_enabled
                    st.session_state.processing_state["bandpass_enabled"] = bandpass_enabled
            
            # analysis
            with st.expander("Analysis"):
                focus_channel = st.number_input("Focus Channel", 1, int(num_channels), 1) - 1
                auto_scale = st.checkbox("Auto-scale", False)
                show_bands = st.checkbox("Show Frequency Bands", False)
                
                if st.session_state.processing_state:
                    st.session_state.processing_state["focus_channel"] = focus_channel
                    st.session_state.processing_state["auto_scale"] = auto_scale
                    st.session_state.processing_state["show_bands"] = show_bands
            
            st.divider()
            
            # control buttons
            col1, col2, col3 = st.columns(3)
            start_btn = col1.button("Start", type="primary", disabled=st.session_state.running)
            pause_btn = col2.button("Pause" if not st.session_state.paused else "Resume", 
                                     disabled=not st.session_state.running)
            stop_btn = col3.button("Stop", type="secondary", disabled=not st.session_state.running)
            
            # save controls
            if st.session_state.running and st.session_state.buffer:
                st.divider()
                st.subheader("Save Data")
                
                col1, col2, col3 = st.columns(3)
                if col1.button("5s"):
                    fn, msg = save_capture_to_file(st.session_state.buffer, 5.0, int(num_channels), float(fs))
                    st.success(msg)
                if col2.button("30s"):
                    fn, msg = save_capture_to_file(st.session_state.buffer, 30.0, int(num_channels), float(fs))
                    st.success(msg)
                if col3.button("60s"):
                    fn, msg = save_capture_to_file(st.session_state.buffer, 60.0, int(num_channels), float(fs))
                    st.success(msg)
        
        # start button handler
        if start_btn and not st.session_state.running:
            st.session_state.running = True
            st.session_state.paused = False
            st.session_state.stop_event.clear()
            
            # create buffer
            st.session_state.buffer = EegBuffer(int(num_channels), float(fs), float(window_seconds))
            
            # design filters
            filters = design_digital_filters(float(fs))
            smooth = max(1, int((smooth_ms/1000)*fs))
            st.session_state.processing_state = create_state(
                fs, gain, smooth, filters, lag_sec, window_seconds
            )
            
            # initialize plot timing
            st.session_state.start_plot_time = time.time()
            st.session_state.plot_end_index = None  # will be initialized in visualization_loop
            
            # start serial thread
            st.session_state.serial_thread = threading.Thread(
                target=serial_reader_thread,
                args=(port, int(baud), int(num_channels), st.session_state.buffer, st.session_state.stop_event),
                daemon=True
            )
            st.session_state.serial_thread.start()
            
            st.rerun()
        
        # pause button handler
        if pause_btn and st.session_state.running:
            st.session_state.paused = not st.session_state.paused
            if not st.session_state.paused:
                # resume: reset timing to avoid big jump
                st.session_state.start_plot_time = time.time()
            st.rerun()
        
        # stop button handler
        if stop_btn and st.session_state.running:
            st.session_state.stop_event.set()
            if st.session_state.serial_thread:
                st.session_state.serial_thread.join(timeout=1.0)
            st.session_state.running = False
            st.session_state.paused = False
            st.rerun()
        
        # main content area
        if st.session_state.running:
            st.success(f"✓ Streaming from {port}")
            
            # call visualization fragment
            visualization_loop(int(num_channels), float(fs), float(window_seconds))
        else:
            st.info("Configure settings and click Start to begin streaming")


#######################################################
# COMMAND-LINE INTERFACE
#######################################################

def parse_command_line_arguments():
    """Parse command-line arguments."""
    
    parser = argparse.ArgumentParser(
        description="Real-time EEG Visualizer for Teensy Streams",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Streamlit mode (recommended):
  streamlit run main.py
  
  # Standalone matplotlib mode:
  python main.py --port /dev/tty.usbmodem155143201 --channels 10 --fs 500
  python main.py --port COM5 --channels 8 --fs 250 --window 10
        """
    )
    
    parser.add_argument(
        "--port",
        help="Serial port path (e.g., /dev/tty.usbmodemXXXXX or COM5)"
    )
    
    parser.add_argument(
        "--baud",
        type=int,
        default=115200,
        help="Baud rate (default: 115200)"
    )
    
    parser.add_argument(
        "--channels",
        type=int,
        default=10,
        help="Number of EEG channels (default: 10)"
    )
    
    parser.add_argument(
        "--fs",
        type=float,
        default=DEFAULT_SAMPLING_RATE,
        help=f"Sampling rate in Hz (default: {DEFAULT_SAMPLING_RATE})"
    )
    
    parser.add_argument(
        "--window",
        type=float,
        default=DEFAULT_WINDOW_SECONDS,
        help=f"Display window duration in seconds (default: {DEFAULT_WINDOW_SECONDS})"
    )
    
    return parser.parse_args()


#######################################################
# STREAMLIT DETECTION HELPER
#######################################################

def is_running_with_streamlit():
    """Best-effort detection of 'streamlit run' execution."""
    if not HAVE_STREAMLIT:
        return False
    # Newer Streamlit: runtime.exists()
    try:
        import streamlit as st  # already imported above, but safe
        if hasattr(st, "runtime") and st.runtime.exists():
            return True
    except Exception:
        pass
    # Fallback: environment hints
    if os.getenv("STREAMLIT_SERVER_PORT") or os.getenv("STREAMLIT_SERVER_SCRIPT_PATH"):
        return True
    return False



if __name__ == "__main__":
    if is_running_with_streamlit():
        run_streamlit_app()
    else:
        args = parse_command_line_arguments()
        if args.port is None:
            print("[ERROR] --port is required for standalone mode")
            print("For Streamlit mode, run: streamlit run main.py")
            sys.exit(1)
        run_eeg_visualizer(args)