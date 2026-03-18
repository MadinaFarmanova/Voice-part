# Neuro Speech Analysis - Configuration & Thresholds

# --- SAFETY & ETHICS ---
DISCLAIMER_TEXT = (
    "IMPORTANT DISCLAIMER\n"
    "These are awareness signals based on speech patterns documented in research literature. "
    "They are NOT medical diagnoses and should NOT replace professional neurological evaluation. "
    "If you have concerns, please consult a qualified healthcare provider."
)

CONFIDENCE_THRESHOLD_DISPLAY = 0.50
CONFIDENCE_THRESHOLD_STRONG = 0.70

# --- PARKINSONIAN MARKERS ---
# Reduced pitch variability (monotone), reduced intensity variability, and 4-6 Hz vocal tremor.
PD_F0_STD_THRESHOLD_HZ = 10.0
PD_TREMOR_FREQ_MIN = 3.5
PD_TREMOR_FREQ_MAX = 7.0
PD_TREMOR_POWER_THRESHOLD = 0.30

# Lower intensity standard deviation indicates flatter vocal emphasis.
LOW_INTENSITY_STD_THRESHOLD_DB = 5.0

# Weighted confidence blend for Parkinsonian awareness signal.
WEIGHT_MONOTONE = 0.4
WEIGHT_HYPOPHONIA = 0.3
WEIGHT_TREMOR = 0.3

# --- DEMENTIA / ALZHEIMER'S ---
DEMENTIA_TTR_THRESHOLD = 0.40
DEMENTIA_FILLED_PAUSE_RATE = 3.0
DEMENTIA_PAUSE_DURATION_SEC = 1.0

# --- ADHD MARKERS ---
ADHD_RATE_VARIABILITY_THRESHOLD = 0.35

# --- STROKE / MOTOR SPEECH ---
STROKE_FORMANT_BLUR_THRESHOLD = 0.2
