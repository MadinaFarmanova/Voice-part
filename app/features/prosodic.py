
import numpy as np
import pyworld as pw
import librosa
import scipy

def extract_prosodic_features(y, sr):
    """
    Extracts prosodic features: F0 statistics, speech rate, and intensity.
    
    Args:
        y (np.ndarray): Audio time series.
        sr (int): Sampling rate, must be 16000 for pyworld or converted.
    
    Returns:
        dict: prosodic features
    """
    
    # Ensure audio is float64 for pyworld
    y = y.astype(np.float64)
    
    # 1. Extract Fundamental Frequency (F0) using PyWorld
    f0, time_axis = pw.harvest(y, sr)
    
    # Filter out unvoiced regions (f0 = 0)
    f0_voiced = f0[f0 > 0]
    
    if len(f0_voiced) > 0:
        f0_mean = np.mean(f0_voiced)
        f0_std = np.std(f0_voiced)
        f0_range = [np.min(f0_voiced), np.max(f0_voiced)]
    else:
        f0_mean = 0.0
        f0_std = 0.0
        f0_range = [0.0, 0.0]

    # 2. Extract Intensity (RMS Energy)
    # Frame length and hop length appropriate for speech analysis (e.g. 50ms)
    frame_length = 2048
    hop_length = 512
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)
    intensity_db = librosa.amplitude_to_db(rms, ref=np.max)
    mean_intensity = np.mean(intensity_db)

    # 3. Extract Speech Rate (Syllables per second)
    # Detailed syllable counting requires ASR or complex signal processing.
    # Simple proxy: Count peaks in the intensity envelope as syllables.
    
    # Smooth the intensity envelope
    # We use scipy.signal to find peaks
    from scipy.signal import find_peaks
    
    # Normalize rms for peak finding
    rms_flat = rms.flatten()
    rms_norm = (rms_flat - np.min(rms_flat)) / (np.max(rms_flat) - np.min(rms_flat) + 1e-6)
    
    # Find peaks with some prominence and distance
    peaks, _ = find_peaks(rms_norm, height=0.1, distance=sr/hop_length*0.1) # Min 100ms between syllables
    
    duration = len(y) / sr
    if duration > 0:
        speech_rate = len(peaks) / duration
    else:
        speech_rate = 0.0

    return {
        "f0_mean": float(f0_mean),
        "f0_std": float(f0_std),
        "f0_range": [float(x) for x in f0_range],
        "speech_rate": float(speech_rate),
        "intensity": float(mean_intensity) # Note: this is relative dB
    }
