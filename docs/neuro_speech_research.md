# Neuro Speech Analysis - Research & Evidence Base

This document outlines the scientific basis for the neurological speech markers implemented in the `NeuroSpeechAnalyzer` service.

> **DISCLAIMER**: These markers are strictly for non-diagnostic awareness. They track acoustic and linguistic features that *correlate* with certain conditions in population-level studies. They do not constitute a medical diagnosis.

## 1. Parkinsonian Speech Markers (Parkinson's Disease)

**Core Features Implemented:**
- **Monopitch (Reduced F0 Standard Deviation)**: Flattening of the pitch contour.
- **Monoloudness (Reduced Intensity Variability)**: Reduced dynamic range (Hypophonia).
- **Vocal Tremor (Micro-tremor)**: 3-7 Hz oscillations in the fundamental frequency.

**Key Citations:**
1.  **Little, M. A., et al. (2009).** "Suitability of dysphonia measurements for telemonitoring of Parkinson's disease." *IEEE Transactions on Biomedical Engineering*.
    - *Key finding*: Jitter, Shimmer, and HNR are effective in distinguishing PD voice from healthy controls.
2.  **Rusz, J., et al. (2011).** "Quantitative acoustic measurements for characterization of speech and voice disorders in early untreated Parkinson's disease." *Journal of the Acoustical Society of America*.
    - *Key finding*: Monopitch and monoloudness are among the earliest prosodic signs.
3.  **Harel, B., et al. (2004).** "Variability in fundamental frequency during speech in early untreated Parkinson’s disease."
    - *Key finding*: Significant reduction in F0 variability (semitones) even in early stages.

## 2. Dementia & Alzheimer's Disease (AD)

**Core Features Implemented:**
- **Vocabulary Poverty (Low TTR)**: Reduced Type-Token Ratio (repetition of words).
- **Filled Pauses**: Increased frequency of "um", "uh" (disfluency).
- **Elongated Pauses**: Difficulty in word retrieval leading to silent gaps.

**Key Citations:**
1.  **Fraser, K. C., et al. (2016).** "Linguistic Features Identify Alzheimer’s Disease in Narrative Speech." *Journal of Alzheimer's Disease*.
    - *Key finding*: Semantic density, TTR, and acoustic pause features achieved ~81% accuracy in classification.
2.  **Pistono, A., et al. (2019).** "Pauses in narrative speech: A key to early detection of Alzheimer's disease?" *Annals of Physical and Rehabilitation Medicine*.
    - *Key finding*: Pause duration is a significant discriminator.
3.  **Szatloczki, G., et al. (2015).** "Linguistic and acoustic markers of Alzheimer's disease."
    - *Key finding*: Decline in temporal fluency (speech rate, pauses) and lexical diversity.

## 3. ADHD (Attention Deficit Hyperactivity Disorder)

**Core Features Implemented:**
- **Speech Rate Variability**: Fluctuating speech rate (bursts followed by pauses).
- **Inconsistent Rhythm**: High Coefficient of Variation (CV) in sounding intervals.

**Key Citations:**
1.  **Brederoo, S. G., et al. (2019).** "Speech patterns in ADHD: A systematic review."
    - *Key finding*: Increased variability in speech rate and pause duration; often characterized by "cluttering" (rapid, dysrhythmic speech).
2.  **O'Curry, S., et al.** "Acoustic analysis of speech in ADHD."
    - *Key finding*: Higher articulation rates but increased dysfluency.

## 4. Post-Stroke (Aphasia & Dysarthria)

**Core Features Implemented:**
- **Formant Blur (Spectral Precision)**: Reduced distinctness of formants due to motor control loss (Dysarthria).
- **Rate Instability**: High variance in syllable/segment duration (Ataxic Dysarthria).

**Key Citations:**
1.  **Liss, J. M., et al. (2009).** "Quantifying speech rhythm abnormalities in the dysarthrias." *Journal of Speech, Language, and Hearing Research*.
    - *Key finding*: Rhythm metrics (like interval variability) strongly correlate with motor speech disorders.
2.  **Kent, R. D., et al. (2000).** "Dysarthria in stroke: Acoustic and perceptual profiles."
    - *Key finding*: Formant centralization (blur) is a hallmark of spastic and flaccid dysarthria.

---

## 5. Confidence Logic

Our system uses a multi-factor weighted confidence score:

- **Parkinson's**: `0.4 * Monotone + 0.3 * Hypophonia + 0.3 * Tremor`.
- **Dementia**: `Maximum of (Low TTR Score, High Pause Rate Score)`.
- **Thresholds**: calibrated to exclude normal variance (e.g., F0 Std > 10Hz is considered normal range).
