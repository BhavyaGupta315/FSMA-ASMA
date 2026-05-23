"""
triggers.py — The two core attack functions from the paper.

These are EXACTLY the same as in the original trigger_embed.py
from https://github.com/HanboCai/FSMA-ASMA

This file is IMPORTED by other files:
    from triggers import frequency_modulate, amp_modulate
"""

import numpy as np


def frequency_modulate(y, fs, f_min=1, f_max=4, k=0.1):
    """
    FSMA: Frequency-based Speech Modulation Attack.
    
    Applies a time-varying frequency modulation to the audio waveform.
    The modulation follows a zigzag pattern (rises, falls, rises).
    
    Parameters from paper (Section "Attack Setup"):
        f_min=1 Hz, f_max=4 Hz — stated in paper
        k=0.1 — from original code, NOT stated in paper
    
    Args:
        y:     Raw audio waveform (1D numpy array)
        fs:    Sampling rate (16000 for LibriSpeech)
        f_min: Minimum modulation frequency (Hz)
        f_max: Maximum modulation frequency (Hz)
        k:     Modulation depth
    
    Returns:
        Modulated audio waveform (same shape as y)
    """
    t = np.arange(len(y)) / fs
    T = len(t) / fs

    # Equation 1: Piecewise linear frequency curve (zigzag)
    f_t = np.zeros_like(t)
    third = len(t) // 3
    f_t[:third] = f_min + (f_max - f_min) * (3 * t[:third] / T)
    f_t[third:2*third] = f_max - (f_max - f_min) * (3 * (t[third:2*third] - T/3) / T)
    f_t[2*third:] = f_min + (f_max - f_min) * (3 * (t[2*third:] - 2*T/3) / T)

    # Frequency offset
    f_off = k * np.sin(2 * np.pi * f_t * t)

    # Equation 3: Phase trajectory (cumulative sum = discrete integral)
    phi_off = 2 * np.pi * np.cumsum(f_off) / fs

    # Equations 4-5: Modulator × original audio
    # 440 Hz carrier — from original code, not stated in paper
    y_mod = np.cos(2 * np.pi * 440 * t + phi_off) * y

    return y_mod


def amp_modulate(y, n_cycles=3, min_amp=0.3, max_amp=2.0):
    """
    ASMA: Amplitude-based Speech Modulation Attack.
    
    Applies a sinusoidal volume envelope to the audio.
    
    Parameters from paper (Section "Attack Setup"):
        n_cycles=3, min_amp=0.3, max_amp=2.0 — all stated in paper
    
    Args:
        y:        Raw audio waveform (1D numpy array)
        n_cycles: Number of volume oscillation cycles
        min_amp:  Minimum volume multiplier (0.3 = 30%)
        max_amp:  Maximum volume multiplier (2.0 = 200%)
    
    Returns:
        Modulated audio waveform (same shape as y)
    """
    T = len(y)
    t = np.linspace(0, 1, T)

    # Equation 6: Sinusoidal amplitude envelope
    amp_range = (max_amp - min_amp) / 2
    amp_center = (max_amp + min_amp) / 2
    envelope = amp_center + amp_range * np.sin(2 * np.pi * n_cycles * t)

    # Equation 7: Pointwise multiplication
    return y * envelope
