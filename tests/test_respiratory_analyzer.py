import pytest
import numpy as np
import soundfile as sf
import librosa

from Backend.services.respiratory_analyzer import RespiratoryAnalyzer


def create_synthetic_respiratory_audio(
    path: str,
    duration: float = 3.0,
    sr: int = 16000,
    pauses=((0.8, 1.2), (2.0, 2.4)),
    add_wheeze: bool = False,
    seed: int = 123,
) -> str:
    """
    Make speech-loud segments + very-quiet breath/noise pauses.

    IMPORTANT:
    - librosa.effects.split uses top_db relative to peak amplitude.
    - Your analyzer uses PAUSE_TOP_DB=25, so pauses must be quieter than ~ -25dB
      relative to speech peaks to be detected as pauses.
    """
    rng = np.random.default_rng(seed)
    n = int(sr * duration)
    t = np.linspace(0, duration, n, endpoint=False)

    # Loud speech-like harmonic complex (peak close to 1.0)
# Loud speech-like harmonic complex WITH word-like amplitude pulses
# --- Speech-like signal with clear "word" bursts ---
    f0 = 150.0
    carrier = (
        np.sin(2 * np.pi * f0 * t) +
        0.5 * np.sin(2 * np.pi * 2 * f0 * t)
    ).astype(np.float32)

    # Create repeated bursts: e.g., 3.5 words/sec => ~21 words in 6 sec
    words_per_sec = 3.5
    period = int(sr / words_per_sec)         # samples between word starts
    burst_len = int(0.10 * sr)               # 100 ms burst duration

    envelope = np.zeros_like(t, dtype=np.float32)
    for start in range(0, len(envelope), period):
        end = min(start + burst_len, len(envelope))
        envelope[start:end] = 1.0

    # Smooth slightly so it's not clicky
    envelope = np.convolve(envelope, np.ones(200)/200, mode="same").astype(np.float32)

    speech = (0.9 * envelope * carrier).astype(np.float32)

    y = speech.copy()

    for (ps, pe) in pauses:
        a = int(sr * ps)
        b = int(sr * pe)

        # Make pause truly "quiet" so split() detects it as silence
        # Keep a small broadband breath noise that will pass breath_likeness after normalization.
        breath_noise = rng.normal(0, 1.0, b - a).astype(np.float32)

        # Normalize noise then scale DOWN hard (this is the crucial change)
        breath_noise = breath_noise / (np.max(np.abs(breath_noise)) + 1e-9)
        breath_noise = breath_noise * 0.02  # ~ -34 dB vs 1.0 peak => should be silent at top_db=25

        if add_wheeze:
            tt = t[a:b]
            wheeze = (0.02 * np.sin(2 * np.pi * 800 * tt)).astype(np.float32)
            breath_noise = breath_noise + wheeze

        y[a:b] = breath_noise

    sf.write(path, y, sr)
    return path


@pytest.fixture
def analyzer():
    return RespiratoryAnalyzer(sr=16000)


def test_breath_isolation(analyzer, tmp_path):
    audio_file = tmp_path / "breathing.wav"
    create_synthetic_respiratory_audio(str(audio_file), duration=3.0)

    y, _ = librosa.load(str(audio_file), sr=analyzer.sr, mono=True)

    pauses = analyzer._detect_pause_segments(
        y,
        top_db=analyzer.PAUSE_TOP_DB,
        min_pause_ms=200
    )

    breaths = []
    for s, e in pauses:
        score, is_breath = analyzer._breath_likeness(y[s:e])
        if is_breath:
            breaths.append((s, e, score))

    assert len(pauses) >= 2, f"Expected at least 2 pauses, got {len(pauses)}"
    assert len(breaths) == 2, f"Expected 2 breaths, got {len(breaths)}"


def test_wheeze_detection(analyzer):
    sr = analyzer.sr
    t = np.linspace(0, 1.0, sr, endpoint=False)
    rng = np.random.default_rng(7)

    noise = rng.normal(0, 0.02, len(t)).astype(np.float32)
    wheeze = (0.3 * np.sin(2 * np.pi * 800 * t)).astype(np.float32)
    signal = noise + wheeze

    has_wheeze, has_stridor = analyzer._analyze_breath_spectrum(signal)
    assert has_wheeze is True
    assert has_stridor is False


def test_stridor_detection(analyzer):
    sr = analyzer.sr
    t = np.linspace(0, 1.0, sr, endpoint=False)
    rng = np.random.default_rng(9)

    noise = rng.normal(0, 0.02, len(t)).astype(np.float32)
    stridor = (0.4 * np.sin(2 * np.pi * 2500 * t)).astype(np.float32)
    signal = noise + stridor

    has_wheeze, has_stridor = analyzer._analyze_breath_spectrum(signal)
    assert has_stridor is True


def test_end_to_end_labored_breathing(analyzer, tmp_path):
    audio_file = tmp_path / "labored.wav"

    # 3 sec, 3 pauses => high-ish bpm
    pauses = ((0.4, 0.7), (1.1, 1.4), (2.0, 2.3))
    create_synthetic_respiratory_audio(str(audio_file), duration=3.0, pauses=pauses)

    results = analyzer.analyze_audio(str(audio_file))

    assert results["has_respiratory_signals"] is True, results
    assert results["primary_pattern"] == "respiratory_strain", results

    metrics = results["metrics"]
    assert metrics["estimated_bpm"] > 20, metrics
    assert metrics["words_per_breath"] < 5, metrics


def test_end_to_end_asthma_marker(analyzer, tmp_path):
    audio_file = tmp_path / "asthma.wav"

    create_synthetic_respiratory_audio(
        str(audio_file),
        duration=3.0,
        pauses=((0.8, 1.2), (2.0, 2.4)),
        add_wheeze=True
    )

    results = analyzer.analyze_audio(str(audio_file))

    assert results["has_respiratory_signals"] is True, results
    assert results["primary_pattern"] == "asthma_marker", results
    assert results["metrics"]["wheeze_detected"] is True, results


def test_end_to_end_normal_breathing(analyzer, tmp_path):
    audio_file = tmp_path / "normal_speech.wav"

    # For 6 seconds, 1 or 2 pauses => BPM will be 10-20 (normal)
    # E.g. Duration 6.0, 1 pause => 10 BPM
    # We want 12-20 BPM. Let's do duration=6.0, pauses=2 => 20 BPM.
    pauses = ((2.0, 2.6), (4.0, 4.6))
    create_synthetic_respiratory_audio(str(audio_file), duration=6.0, pauses=pauses)

    results = analyzer.analyze_audio(str(audio_file))
    print("\nFULL METRICS:", results["metrics"])
    assert results["has_respiratory_signals"] is True, results
    assert results["primary_pattern"] == "normal", results
    
    metrics = results["metrics"]
    assert 10 <= metrics["estimated_bpm"] <= 20, metrics
    assert metrics["words_per_breath"] >= 5.0, metrics


def test_background_noise_rejection(analyzer, tmp_path):
    audio_file = tmp_path / "noise.wav"
    
    sr = analyzer.sr
    duration = 3.0
    rng = np.random.default_rng(42)
    # Continuous loud broadband noise, no pauses
    noise = rng.normal(0, 0.5, int(sr * duration)).astype(np.float32)
    sf.write(str(audio_file), noise, sr)

    results = analyzer.analyze_audio(str(audio_file))

    assert results["has_respiratory_signals"] is False, results
    assert results["primary_pattern"] == "normal", results
    assert results["metrics"]["estimated_bpm"] == 0, results