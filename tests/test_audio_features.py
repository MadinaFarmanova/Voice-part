
import pytest
import numpy as np
import soundfile as sf
import os
from Backend.services.audio_features_extractor import AudioFeaturesExtractor

@pytest.fixture
def synthetic_audio_file(tmp_path):
    """
    Creates a synthetic audio file (sine wave with some modulation) for testing.
    """
    sr = 16000
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    
    # 220Hz sine wave (A3)
    f0 = 220.0
    signal = 0.5 * np.sin(2 * np.pi * f0 * t)
    
    # Add some noise
    noise = 0.001 * np.random.randn(len(t))
    signal += noise
    
    file_path = tmp_path / "test_audio.wav"
    sf.write(file_path, signal, sr)
    return str(file_path)

def test_load_audio(synthetic_audio_file):
    extractor = AudioFeaturesExtractor()
    y = extractor.load_audio(synthetic_audio_file)
    assert len(y) > 0
    assert isinstance(y, np.ndarray)

def test_extract_prosodic_features(synthetic_audio_file):
    extractor = AudioFeaturesExtractor()
    y = extractor.load_audio(synthetic_audio_file)
    features = extractor.extract_prosodic_features(y)
    
    # Check keys
    expected_keys = ["f0_mean", "f0_std", "f0_range", "speech_rate", "intensity"]
    for k in expected_keys:
        assert k in features
        
    # Check values for 220Hz sine wave
    assert 210 < features["f0_mean"] < 230
    assert features["f0_std"] < 10 # Should be stable
    
def test_extract_spectral_features(synthetic_audio_file):
    extractor = AudioFeaturesExtractor()
    y = extractor.load_audio(synthetic_audio_file)
    features = extractor.extract_spectral_features(y)
    
    expected_keys = ["spectral_centroid", "spectral_rolloff", "zero_crossing_rate"]
    for k in expected_keys:
        assert k in features
        
    # Sine wave spectral centroid should be around the frequency (220Hz)
    # But librosa spectral centroid calculation often weighted by magnitude spectrum.
    # It won't be exactly 220Hz due to windowing leakage, but should be low.
    # Actually for pure sine, it's close to freq.
    # Let's just check ranges.
    assert features["spectral_centroid"] > 0
    assert features["zero_crossing_rate"] > 0

def test_extract_voice_quality_metrics(synthetic_audio_file):
    extractor = AudioFeaturesExtractor()
    y = extractor.load_audio(synthetic_audio_file)
    features = extractor.extract_voice_quality_metrics(y) # Corrected method name use
    
    expected_keys = ["jitter", "shimmer", "hnr"]
    for k in expected_keys:
        assert k in features
        
    # Pure sine wave should have very low jitter/shimmer and high HNR
    assert features["jitter"] < 0.1
    assert features["shimmer"] < 0.1
    assert features["hnr"] > 10 # Should be high for clean signal

def test_empty_audio():
    # Test handling of silence or empty if possible, or just error handling
    # PyWorld might crash on silence?
    pass 
def test_noise_reduces_hnr(tmp_path):
    """
    Noise impact test:
    verify that higher noise leads to lower HNR than low-noise audio.
    """

    sr = 16000
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)

    f0 = 220.0
    tone = 0.5 * np.sin(2 * np.pi * f0 * t)

    # Seeded RNG so results are stable across runs
    rng = np.random.default_rng(12345)

    # Low-noise "clean" (still helps PyWorld mark voiced frames)
    low_noise = tone + 0.001 * rng.standard_normal(len(tone))

    # High-noise version
    high_noise = tone + 0.05 * rng.standard_normal(len(tone))

    low_path = tmp_path / "low_noise.wav"
    high_path = tmp_path / "high_noise.wav"
    sf.write(low_path, low_noise, sr)
    sf.write(high_path, high_noise, sr)

    extractor = AudioFeaturesExtractor()

    y_low = extractor.load_audio(str(low_path))
    y_high = extractor.load_audio(str(high_path))

    hnr_low = extractor.extract_voice_quality_metrics(y_low)["hnr"]
    hnr_high = extractor.extract_voice_quality_metrics(y_high)["hnr"]

    # Sanity: avoid the "voiced_mask < 2" early return
    assert hnr_low != 0.0

    # More noise -> lower HNR
    assert hnr_high < hnr_low

