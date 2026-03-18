# Legal & Ethical Compliance Checklist - Neuro Speech Analysis

**Module**: `NeuroSpeechAnalyzer`
**Version**: 1.0.0
**Date**: 2026-02-19

## 1. Medical Device Claims (FDA / SAMD)
- [x] **Non-Diagnostic Disclaimer**: Every output MUST be accompanied by the explicit text: *"These are awareness signals... NOT medical diagnoses."* (Implemented in `backend/config/neuro_metrics.py`).
- [x] **No Diagnostic Language**: The system avoids terms like "Diagnosed", "Positive for", "Symptoms of". Uses "Patterns associated with", "Speech characteristics".
- [x] **Adjunctive Tool**: Positioned as a tool for self-awareness or monitoring, not for clinical decision making without physician oversight.

## 2. Data Privacy & Security (GDPR / HIPAA)
- [x] **Data Minimization**: Audio is processed and deleted (or stored only if explicitly opted-in).
- [ ] **Consent**: User must explicitly enable "Health Analysis" features in the frontend (Frontend task).
- [x] **Local Processing**: Feature extraction happens in the backend service. If deployed to cloud, ensuring HIPAA compliance (encryption at rest/transit) is required. *Current status: Local prototype.*

## 3. User Safety
- [x] **Thresholding**: Low-confidence signals (< 50%) are suppressed to prevent unnecessary anxiety (False Positives).
- [x] **Actionable Advice**: "Consult a qualified healthcare provider" is the only recommended action.
- [ ] **Crisis Handling**: If user distress is detected (e.g. via emotion analysis: "Fear/Despair"), consider suppressing health warnings. (Future enhancement).

## 4. Bias & Fairness
- [ ] **Demographic Validation**: Thresholds (e.g. F0 Std) need validation across genders and accents. *Current thresholds are general/male-biased defaults (F0 < 10Hz).*
  - *Mitigation*: Future update should adjust `PD_F0_STD_THRESHOLD_HZ` based on gender if known.
- [ ] **Language Support**: NLP markers (TTR, Pauses) currently support **English Only** (`en_core_web_sm`).

## 5. Transparency
- [x] **Explainability**: Outputs include "details" (e.g. "F0 Std: 8.5Hz") explaining *why* the flag was raised, rather than a "black box" score.
