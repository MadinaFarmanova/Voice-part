import pytest
import numpy as np
import soundfile as sf
from Backend.services.audio_features_extractor import AudioFeaturesExtractor

@pytest.fixture
def extractor():
    return AudioFeaturesExtractor()

@pytest.mark.parametrize("f0,expected_min,expected_max", [
    (85, 80, 95),    # Low male
    (120, 110, 130), # Male avg
    (200, 190, 210), # Female avg
    (350, 330, 370), # High (child/excited)
    (145, 135, 155), # Misc
    (220, 210, 230), # Misc
    (90, 80, 100),   # Misc
    (170, 160, 180), # Misc
    (300, 280, 320), # Misc
    (100, 90, 110)   # Misc
])
def test_f0_range_extraction(extractor, tmp_path, f0, expected_min, expected_max):
    """
    Test audio feature extraction across varied F0 ranges (80-400Hz).
    """
    sr = 16000
    duration = 1.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Generate harmonic signal (F0 + harmonics) to help PyWorld
    # PyWorld works best on speech-like signals (pulse trains / harmonics)
    signal = 0.5 * np.sin(2 * np.pi * f0 * t)
    signal += 0.3 * np.sin(2 * np.pi * 2 * f0 * t) # 2nd harmonic
    signal += 0.2 * np.sin(2 * np.pi * 3 * f0 * t) # 3rd harmonic
    # Add slight noise to avoid "perfect silence" issues in algorithms
    signal += 0.005 * np.random.randn(len(t))

    file_path = tmp_path / f"test_f0_{f0}.wav"
    sf.write(file_path, signal, sr)

    y = extractor.load_audio(str(file_path))
    features = extractor.extract_prosodic_features(y)

    result_f0 = features["f0_mean"]

    # Basic sanity: human pitch range
    assert 80.0 <= result_f0 <= 400.0, f"F0 out of human range: {result_f0}"

    # Allow some leeway for extraction algorithm/windowing
    assert expected_min <= result_f0 <= expected_max, f"Expected F0 between {expected_min}-{expected_max}, got {result_f0}"

@pytest.mark.parametrize("syllable_rate,expected_min,expected_max", [
    (4.0, 3.0, 6.0),  # Normal (~4 syll/s)
    (2.0, 1.0, 3.5),  # Slow (~2 syll/s)
    (8.0, 5.0, 11.0), # Fast (~8 syll/s) -- Peak counts might vary based on method
])
def test_speech_rate_extraction(extractor, tmp_path, syllable_rate, expected_min, expected_max):
    """
    Test speech rate extraction across varied rates (2-10 syll/s).
    Simulated using amplitude modulation.
    """
    sr = 16000
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)

    # Simulate syllables using a pulse train envelope (more peak-detection-friendly than a sine envelope)
    # We create short "on" pulses at the syllable_rate frequency.
    envelope = np.zeros_like(t)
    pulse_width = int(0.05 * sr)  # 50ms pulse width
    step = int(sr / syllable_rate)

    for i in range(0, len(t), step):
        envelope[i:i + pulse_width] = 1.0

    # Smooth edges a tiny bit to avoid clicks
    # (simple convolution kernel)
    kernel = np.ones(int(0.005 * sr))  # 5ms smoothing
    kernel = kernel / np.sum(kernel)
    envelope = np.convolve(envelope, kernel, mode="same")

    carrier = 0.5 * np.sin(2 * np.pi * 140 * t)
    signal = carrier * envelope

    file_path = tmp_path / f"test_rate_{syllable_rate}.wav"
    sf.write(file_path, signal, sr)

    y = extractor.load_audio(str(file_path))
    features = extractor.extract_prosodic_features(y)

    result_rate = features["speech_rate"]

    # Syllable counting via peak detection is approximate
    # The expected range is generous
    assert expected_min <= result_rate <= expected_max, f"Expected rate between {expected_min}-{expected_max}, got {result_rate}"

def test_noisy_audio_robustness(extractor, tmp_path):
    """
    Test feature extraction with noisy audio.
    """
    np.random.seed(123)  # Make test deterministic across runs

    sr = 16000
    duration = 1.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    signal = 0.5 * np.sin(2 * np.pi * 140 * t)

    # Add significant noise (SNR ~ 10dB? depends, but this is intentionally "noisy")
    noise = 0.1 * np.random.randn(len(t))
    noisy_signal = signal + noise

    file_path = tmp_path / "noisy_audio.wav"
    sf.write(file_path, noisy_signal, sr)

    y = extractor.load_audio(str(file_path))

    # Should not crash
    prosodic = extractor.extract_prosodic_features(y)
    spectral = extractor.extract_spectral_features(y)
    quality = extractor.extract_voice_quality_metrics(y)

    # Basic validations: dict outputs
    assert isinstance(prosodic, dict)
    assert isinstance(spectral, dict)
    assert isinstance(quality, dict)

    # Check if F0 is still reasonably detected
    # (Don't use a tight band here; noise can shift estimates)
    assert 80.0 <= prosodic["f0_mean"] <= 400.0

    # Ensure values are finite (not NaN/inf)
    assert np.isfinite(prosodic["f0_mean"])
    assert np.isfinite(quality["hnr"])