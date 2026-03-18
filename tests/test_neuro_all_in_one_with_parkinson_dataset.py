import os
import glob
import numpy as np
import pytest
import soundfile as sf

from Backend.services.neuro_speech_analyzer import NeuroSpeechAnalyzer


# -------------------------
# CONFIG: set your dataset root
# Must contain HC_AH and PD_AH
# -------------------------
PARKINSON_DATASET_ROOT = r"C:\CS\Elly_Voice\Voice-Related Signals Code\Voice_Project\Data\Parkinson"


# -------------------------
# Fixtures (same style as your reference)
# -------------------------

@pytest.fixture
def analyzer():
    return NeuroSpeechAnalyzer()


@pytest.fixture
def pd_dataset_dirs():
    hc_dir = os.path.join(PARKINSON_DATASET_ROOT, "HC_AH")
    pd_dir = os.path.join(PARKINSON_DATASET_ROOT, "PD_AH")
    return hc_dir, pd_dir


# -------------------------
# Helpers
# -------------------------

def _collect_wavs(folder: str, limit: int = 8):
    files = glob.glob(os.path.join(folder, "**", "*.wav"), recursive=True)
    files = sorted(files)
    return files[:limit]


def _write_wav(path: str, y: np.ndarray, sr: int = 16000):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, y.astype(np.float32), sr)
    return path


def _sine(sr=16000, dur=1.0, f=180.0, amp=0.3):
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    y = amp * np.sin(2 * np.pi * f * t)
    y += np.random.normal(0, 1e-4, size=y.shape)
    return y.astype(np.float32)


def _make_rate_variability_audio(path: str, variance_level="high", sr=16000):
    """
    Bursts of sound separated by silences.
    High variance => higher rate variability (CV) expected.
    """
    t_pulse = np.linspace(0, 0.2, int(0.2 * sr), endpoint=False)
    pulse = (np.sin(2 * np.pi * 200 * t_pulse) * np.hanning(len(t_pulse))).astype(np.float32)

    audio = np.array([], dtype=np.float32)
    rng = np.random.default_rng(42)

    for _ in range(10):
        audio = np.concatenate([audio, pulse])

        if variance_level == "high":
            silence_dur = float(rng.uniform(0.1, 1.5))
        else:
            silence_dur = 0.3

        audio = np.concatenate([audio, np.zeros(int(silence_dur * sr), dtype=np.float32)])

    return _write_wav(path, audio, sr)


def _make_pitch_jump_audio(path: str, sr=16000):
    """
    Alternating pitch segments to encourage pitch jumps in estimation.
    """
    seg_dur = 0.35
    freqs = [120.0, 320.0] * 4
    y = np.array([], dtype=np.float32)

    for f in freqs:
        y = np.concatenate([y, _sine(sr=sr, dur=seg_dur, f=f, amp=0.35)])

    return _write_wav(path, y, sr)


def _make_pause_heavy_audio(path: str, sr=16000):
    """
    Audio with long silent pauses to test pause duration metrics.
    """
    y = np.array([], dtype=np.float32)

    y = np.concatenate([y, _sine(sr, 0.5, 170, 0.3)])
    y = np.concatenate([y, np.zeros(int(1.2 * sr), dtype=np.float32)])
    y = np.concatenate([y, _sine(sr, 0.5, 190, 0.3)])
    y = np.concatenate([y, np.zeros(int(1.2 * sr), dtype=np.float32)])
    y = np.concatenate([y, _sine(sr, 0.5, 160, 0.3)])

    return _write_wav(path, y, sr)


def _assert_0_1(x):
    assert 0.0 <= float(x) <= 1.0


# -------------------------
# Tests
# -------------------------

def test_parkinsons_metrics_exist_on_real_dataset(analyzer, pd_dataset_dirs):
    """
    Parkinson: Use REAL dataset WAVs from HC_AH and PD_AH.
    We are NOT asserting accuracy, only that metrics exist and are sane numbers.
    """
    hc_dir, pd_dir = pd_dataset_dirs

    assert os.path.isdir(PARKINSON_DATASET_ROOT), f"Dataset root not found: {PARKINSON_DATASET_ROOT}"
    assert os.path.isdir(hc_dir), f"Missing folder: {hc_dir}"
    assert os.path.isdir(pd_dir), f"Missing folder: {pd_dir}"

    hc_wavs = _collect_wavs(hc_dir, limit=6)
    pd_wavs = _collect_wavs(pd_dir, limit=6)

    assert hc_wavs, f"No wav files found in {hc_dir}"
    assert pd_wavs, f"No wav files found in {pd_dir}"

    # Check a few from each
    for wav in (hc_wavs[:3] + pd_wavs[:3]):
        res = analyzer.analyze_audio(wav)

        assert "metrics" in res and isinstance(res["metrics"], dict)

        pm = res["metrics"].get("parkinsons", {})
        assert isinstance(pm, dict) and pm, f"No parkinsons metrics returned for {wav}"

        for k in ["f0_std", "monotone_score", "hypophonia_score", "tremor_score"]:
            assert k in pm, f"Missing {k} in parkinsons metrics for {wav}"

        assert np.isfinite(pm["f0_std"])
        _assert_0_1(pm["monotone_score"])
        _assert_0_1(pm["hypophonia_score"])
        _assert_0_1(pm["tremor_score"])


def test_adhd_rate_variability_synthetic(analyzer, tmp_path):
    high_path = _make_rate_variability_audio(str(tmp_path / "adhd_high.wav"), "high")
    low_path = _make_rate_variability_audio(str(tmp_path / "adhd_low.wav"), "low")

    res_high = analyzer.analyze_audio(high_path)
    res_low = analyzer.analyze_audio(low_path)

    am_high = res_high["metrics"].get("adhd_acoustic", {})
    am_low = res_low["metrics"].get("adhd_acoustic", {})

    assert "rate_cv" in am_high and "rate_cv" in am_low
    assert np.isfinite(am_high["rate_cv"])
    assert np.isfinite(am_low["rate_cv"])

    assert float(am_high["rate_cv"]) > float(am_low["rate_cv"]), \
        "Expected higher rate_cv for high-variance signal"


def test_dementia_language_metrics_and_pause_metrics(analyzer, tmp_path):
    """
    Dementia functional test:
      - TTR higher for diverse transcript
      - filled pause rate higher for pause-heavy transcript
      - pause duration metrics exist from synthetic audio with long silences
    """
    if not getattr(analyzer, "nlp", None):
        pytest.skip("spaCy model 'en_core_web_sm' not found. Skipping language markers.")
        
    audio_path = _make_pause_heavy_audio(str(tmp_path / "dementia_pauses.wav"))

    transcript_low_div_pausey = (
        "um um um I see the boy um um and the girl um um "
        "the boy is um taking cookies um um the girl is um there um."
    )
    transcript_high_div = (
        "Yesterday I visited a museum, discussed architecture, and described paintings with vivid adjectives. "
        "Later, I cooked pasta, listened to jazz, and wrote notes about my plans."
    )

    res_low = analyzer.analyze_audio(audio_path, transcript=transcript_low_div_pausey)
    res_high = analyzer.analyze_audio(audio_path, transcript=transcript_high_div)

    lang_low = res_low["metrics"].get("language", {})
    lang_high = res_high["metrics"].get("language", {})

    assert "ttr" in lang_low and "ttr" in lang_high
    assert "filled_pause_rate" in lang_low

    assert np.isfinite(lang_low["ttr"]) and np.isfinite(lang_high["ttr"])
    assert float(lang_high["ttr"]) > float(lang_low["ttr"]), "High-diversity transcript should produce higher TTR"
    assert float(lang_low["filled_pause_rate"]) > 0.0, "Pause-heavy transcript should increase filled_pause_rate"

    # pause metrics are audio-derived (only if your analyzer computes them in analyze_audio)
    pauses = res_low["metrics"].get("pauses", {})
    assert isinstance(pauses, dict) and pauses, "Expected pause metrics (mean/median/max) to exist"

    assert "mean_pause_sec" in pauses
    assert "max_pause_sec" in pauses
    assert float(pauses["max_pause_sec"]) >= float(pauses["mean_pause_sec"]) >= 0.0


def test_stroke_motor_metrics_synthetic(analyzer, tmp_path):
    """
    Stroke/motor functional test:
    We generate pitch-jump audio and assert that stroke_motor returns SOME metrics.
    IMPORTANT: We don't force formant extraction to succeed (Parselmouth versions differ).
    The minimum we require:
      - rate_cv exists
      - pitch jump metrics exist (if your analyzer implements them)
    """
    audio_path = _make_pitch_jump_audio(str(tmp_path / "stroke_pitch_jumps.wav"))
    res = analyzer.analyze_audio(audio_path)

    sm = res["metrics"].get("stroke_motor", {})

    # If your stroke analyzer is still being built, this gives a clear failure message.
    assert isinstance(sm, dict) and sm, (
        "stroke_motor metrics are empty. "
        "This usually means stroke analysis errored inside neuro_speech_analyzer "
        "(common cause: to_formant_burg(time_step=0.0) invalid; use sound.to_formant_burg() or time_step=None)."
    )

    # Require at least rate_cv always
    assert "rate_cv" in sm
    assert np.isfinite(sm["rate_cv"])

    # If your implementation includes pitch-jump metrics, assert them (but don't fail if absent)
    # Comment out the 'if' block if you want these to be required.
    if "pitch_jump_score" in sm:
        _assert_0_1(sm["pitch_jump_score"])
