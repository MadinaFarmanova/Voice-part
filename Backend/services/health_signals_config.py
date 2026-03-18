
# Health Signal Detection Thresholds
# Based on speech pathology research

THRESHOLDS = {
    "stress": {
        "f0_elevation_min": 0.10,      # +10%
        "f0_elevation_high": 0.15,     # +15%
        "speech_rate_increase": 0.20,  # +20%
        "speech_rate_high": 0.30,      # +30%
        "pitch_variability_increase": 0.20 # Arbitrary based on "high variability" description
    },
    "anxiety": {
        "f0_variability_ratio": 1.2,    # >120% of baseline std (i.e., 1.2x)
        "speech_rate_variance": 0.0,    # Threshold for "inconsistent" rate (requires segment analysis, simplified here)
        "hnr_drop": 0.05                # Voice cracks/breaks indicator (lower HNR)
    },
    "fatigue": {
        "energy_drop": 0.20,           # -20%
        "f0_std_drop": 0.50,           # < 50% of baseline (monotone)
        "speech_rate_decrease": 0.15,  # Slower
        "hnr_drop": 0.15               # Breathier/more noise
    },
    "sleep_deprivation": {
        # Combines fatigue with other markers
        "speech_clarity_drop": 0.2     # Proxy using HNR or articulation rate
    }
}

SCORING = {
    "stress": {
        "f0_elevation": 0.2,
        "speech_rate_increase": 0.2,
        "pitch_variability": 0.2
    },
    "anxiety": {
        "f0_variability": 0.3,
        "rate_inconsistency": 0.2,
        "pauses": 0.2,
        "voice_breaks": 0.2
    },
    "fatigue": {
        "energy_drop": 0.3,
        "monotone": 0.3,
        "slow_speech": 0.2,
        "breathy_voice": 0.2
    },
    "sleep_deprivation": {
        "fatigue_signals": 0.4,
        "consistency": 0.2,
        "time_of_day": 0.1,
        "reduced_clarity": 0.3
    }
}
