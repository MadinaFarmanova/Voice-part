
import numpy as np
import librosa

def extract_spectral_features(y, sr):
    """
    Extracts spectral features: Spectral Centroid, Rolloff, and Zero-Crossing Rate.
    
    Args:
        y (np.ndarray): Audio time series.
        sr (int): Sampling rate.
    
    Returns:
        dict: spectral features
    """
    
    # 1. Spectral Centroid
    # Indicates "brightness" of the sound
    spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    mean_centroid = np.mean(spectral_centroids)
    
    # 2. Spectral Rolloff
    # Frequency below which a percentage (usually 85%) of total spectral energy lies
    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0]
    mean_rolloff = np.mean(spectral_rolloff)
    
    # 3. Zero-Crossing Rate
    # Rate at which the signal changes sign
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    mean_zcr = np.mean(zcr)
    
    return {
        "spectral_centroid": float(mean_centroid),
        "spectral_rolloff": float(mean_rolloff),
        "zero_crossing_rate": float(mean_zcr)
    }
