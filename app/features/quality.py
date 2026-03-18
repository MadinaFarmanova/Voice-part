
import numpy as np
import pyworld as pw

def extract_quality_features(y, sr):
    """
    Extracts voice quality features: Jitter, Shimmer, and HNR.
    
    Args:
        y (np.ndarray): Audio time series.
        sr (int): Sampling rate (must be customized if not standard, but pyworld handles it).
    
    Returns:
        dict: voice quality features
    """
    
    y = y.astype(np.float64)
    
    # Use PyWorld to get F0, Spectral Envelope, and Aperiodicity
    _f0, time_axis = pw.harvest(y, sr)
    f0 = pw.stonemask(y, _f0, time_axis, sr)
    sp = pw.cheaptrick(y, f0, time_axis, sr)
    ap = pw.d4c(y, f0, time_axis, sr)
    
    # We only care about voiced regions for Jitter/Shimmer
    voiced_indices = np.where(f0 > 0)[0]
    
    if len(voiced_indices) < 2:
        return {
            "jitter": 0.0,
            "shimmer": 0.0,
            "hnr": 0.0
        }
    
    # --- Jitter (local) ---
    # Average absolute difference between consecutive periods, divided by average period.
    # Period = 1 / F0
    periods = 1.0 / f0[voiced_indices]
    period_diffs = np.abs(np.diff(periods))
    avg_period_diff = np.mean(period_diffs)
    avg_period = np.mean(periods)
    jitter = avg_period_diff / avg_period if avg_period > 0 else 0.0
    
    # --- Shimmer (local) ---
    # Average absolute difference between consecutive amplitudes, divided by average amplitude.
    # We can approximate amplitude from the spectral envelope or use RMS energy of frames.
    # PyWorld's `sp` is the spectral envelope. We can sum it to approximation energy per frame.
    # But for standard shimmer we usually look at the peak-to-peak amplitude of the waveform pulses.
    # Since we don't have individual pulses easily, we can use the energy envelope from `sp` as a proxy.
    
    # Summing spectral envelope to get energy-like metric for each frame
    frame_energy = np.sum(sp, axis=1) # Energy per frame
    voiced_energy = frame_energy[voiced_indices]
    
    # Avoid log of zero if using dB, but standard shimmer is linear amplitude ratio
    # Let's use the linear energy directly as a proxy for amplitude (sqrt of energy is amplitude)
    amplitude_proxy = np.sqrt(voiced_energy)
    
    amplitude_diffs = np.abs(np.diff(amplitude_proxy))
    avg_amp_diff = np.mean(amplitude_diffs)
    avg_amp = np.mean(amplitude_proxy)
    shimmer = avg_amp_diff / avg_amp if avg_amp > 0 else 0.0

    # --- HNR (Harmonics-to-Noise Ratio) ---
    # Aperiodicity (ap) from PyWorld represents the ratio of noise to total power in frequency bands.
    # HNR is usually 10 * log10 (Harmonic / Noise).
    # ap is roughly Noise / (Harmonic + Noise).
    # So Harmonic / Noise = (1 - ap) / ap.
    
    # We can average ap over valid frequency bands and voiced frames.
    # ap is (num_frames, num_freq_bins).
    
    # Average aperiodicity across reported frequencies for voiced frames
    mean_ap = np.mean(ap[voiced_indices])
    
    if mean_ap > 0 and mean_ap < 1:
        # Avoid division by zero
        hnr = 10 * np.log10((1 - mean_ap) / mean_ap)
    else:
        # If ap is 0 (pure harmonic), HNR is infinite.
        # If ap is 1 (pure noise), HNR is -infinite.
        # Cap for safety
        hnr = 100.0 if mean_ap <= 0 else -100.0

    return {
        "jitter": float(jitter),
        "shimmer": float(shimmer),
        "hnr": float(hnr)
    }
