import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import parselmouth
import spacy
from parselmouth.praat import call
from scipy.interpolate import interp1d
from scipy.signal import welch

try:
    from Backend.config import neuro_metrics as config
except ModuleNotFoundError:
    from config import neuro_metrics as config


class NeuroSpeechAnalyzer:
    """
    Non-diagnostic awareness signals based on speech markers.
    Returns numbers (metrics) + optional "signals" if they cross thresholds.
    """

    def __init__(self):
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Warning: spaCy model 'en_core_web_sm' not found. Language markers will fail.")
            self.nlp = None

    def analyze_audio(self, audio_path: str, transcript: Optional[str] = None) -> Dict[str, Any]:
        results: Dict[str, Any] = {
            "signals": [],
            "metrics": {},
            "disclaimer": config.DISCLAIMER_TEXT
        }

        # 1) Load audio
        try:
            sound = parselmouth.Sound(audio_path)
        except Exception as e:
            results.setdefault("errors", []).append(f"Audio load error: {str(e)}")
            return results

        # 2) Parkinsonian markers
        pd_results = self._analyze_parkinsons(sound)
        if pd_results:
            results["metrics"]["parkinsons"] = pd_results["metrics"]
            if pd_results["confidence"] > config.CONFIDENCE_THRESHOLD_DISPLAY:
                results["signals"].append({
                    "type": "parkinsonian_pattern",
                    "label": "Parkinsonian-like Speech Patterns",
                    "confidence": pd_results["confidence"],
                    "details": pd_results["details"],
                    "strength": self._strength_label(pd_results["confidence"])
                })

        # 3) Stroke / motor speech markers (rate variability + formant blur + pitch jumps)
        stroke_results = self._analyze_stroke_motor(sound)
        if stroke_results:
            results["metrics"]["stroke_motor"] = stroke_results["metrics"]
            if stroke_results["confidence"] > config.CONFIDENCE_THRESHOLD_DISPLAY:
                results["signals"].append({
                    "type": "motor_speech_pattern",
                    "label": "Motor Speech / Articulation Issues",
                    "confidence": stroke_results["confidence"],
                    "details": stroke_results["details"],
                    "strength": self._strength_label(stroke_results["confidence"])
                })

        # 4) ADHD acoustic markers (rate variability)
        adhd_acoustic = self._analyze_adhd_acoustic(sound)
        results["metrics"]["adhd_acoustic"] = adhd_acoustic["metrics"]

        # Add ADHD signal even WITHOUT transcript
        adhd_score = adhd_acoustic["confidence"]
        adhd_details = adhd_acoustic["details"]

        # 5) Language markers + pause durations (dementia)
        if transcript and self.nlp:
            lang_results = self._analyze_language_markers(transcript)
            results["metrics"]["language"] = lang_results["metrics"]

            pause_metrics = self._analyze_pause_durations(sound)
            results["metrics"]["pauses"] = pause_metrics

            # Dementia: add pause-duration criterion
            dementia_score = lang_results["dementia_score"]
            if pause_metrics.get("mean_pause_sec", 0.0) >= float(getattr(config, "DEMENTIA_PAUSE_DURATION_SEC", 1.0)):
                dementia_score = min(0.9, dementia_score + 0.2)

            if dementia_score > config.CONFIDENCE_THRESHOLD_DISPLAY:
                results["signals"].append({
                    "type": "cognitive_linguistic_pattern",
                    "label": "Cognitive/Linguistic Patterns (Dementia-linked)",
                    "confidence": dementia_score,
                    "details": f'{lang_results["dementia_details"]}; '
                               f'Pause mean: {pause_metrics.get("mean_pause_sec", 0.0):.2f}s',
                    "strength": self._strength_label(dementia_score)
                })

            # ADHD combine acoustic + linguistic (linguistic still placeholder)
            adhd_score = max(adhd_score, float(lang_results.get("adhd_score", 0.0)))
            if lang_results.get("adhd_details"):
                adhd_details = f"{adhd_details}; {lang_results['adhd_details']}"

        if adhd_score > config.CONFIDENCE_THRESHOLD_DISPLAY:
            results["signals"].append({
                "type": "attention_pattern",
                "label": "Attention/Impulsivity Patterns (ADHD-linked)",
                "confidence": float(adhd_score),
                "details": adhd_details,
                "strength": self._strength_label(adhd_score)
            })

        return results

    # ---------------------------
    # Helpers
    # ---------------------------

    def _strength_label(self, confidence: float) -> str:
        strong_thr = float(getattr(config, "CONFIDENCE_THRESHOLD_STRONG", 0.70))
        return "strong" if confidence >= strong_thr else "moderate"

    def _extract_pitch_contour(self, sound) -> Tuple[np.ndarray, np.ndarray, Optional[float]]:
        pitch = sound.to_pitch()
        f0 = pitch.selected_array["frequency"].astype(float)  # includes 0 for unvoiced
        times = pitch.xs()
        dt = float(pitch.dx) if pitch.dx else None
        return times, f0, dt

    def _extract_intensity_contour(self, sound) -> Tuple[np.ndarray, np.ndarray, Optional[float]]:
        intensity = sound.to_intensity()
        intensity_db = np.asarray(intensity.values).reshape(-1).astype(float)
        times = intensity.xs()
        dt = float(intensity.dx) if intensity.dx else None
        return times, intensity_db, dt

    def _interpolate_voiced_contour(self, times, f0, max_gap_s=0.12):
        f0 = np.asarray(f0, dtype=float)
        times = np.asarray(times, dtype=float)

        voiced_mask = f0 > 0
        if voiced_mask.sum() < 5:
            return None, voiced_mask

        voiced_times = times[voiced_mask]
        voiced_f0 = f0[voiced_mask]

        interp = interp1d(
            voiced_times, voiced_f0,
            kind="linear",
            bounds_error=False,
            fill_value=np.nan
        )
        f0_interp = interp(times)

        # forward fill then backward fill to avoid NaNs for PSD
        for i in range(1, len(f0_interp)):
            if np.isnan(f0_interp[i]) and not np.isnan(f0_interp[i - 1]):
                f0_interp[i] = f0_interp[i - 1]
        for i in range(len(f0_interp) - 2, -1, -1):
            if np.isnan(f0_interp[i]) and not np.isnan(f0_interp[i + 1]):
                f0_interp[i] = f0_interp[i + 1]

        if np.isnan(f0_interp).any():
            return None, voiced_mask

        return f0_interp, voiced_mask

    def _pitch_jump_metrics(self, sound) -> Dict[str, float]:
        """
        Pitch control / pitch jump metrics for ataxic dysarthria-like random shifts.

        Returns numeric metrics:
          - pitch_jump_count
          - pitch_jump_count_per_sec
          - mean_pitch_jump_hz
          - max_pitch_jump_hz
          - pitch_jump_score (0..1)
        """
        try:
            times, f0_raw, dt = self._extract_pitch_contour(sound)
            if not dt or dt <= 0:
                return {
                    "pitch_jump_count": 0.0,
                    "pitch_jump_count_per_sec": 0.0,
                    "mean_pitch_jump_hz": 0.0,
                    "max_pitch_jump_hz": 0.0,
                    "pitch_jump_score": 0.0,
                }

            # Only consider voiced frames
            voiced = f0_raw > 0
            if voiced.sum() < 10:
                return {
                    "pitch_jump_count": 0.0,
                    "pitch_jump_count_per_sec": 0.0,
                    "mean_pitch_jump_hz": 0.0,
                    "max_pitch_jump_hz": 0.0,
                    "pitch_jump_score": 0.0,
                }

            f0 = f0_raw[voiced]
            t = times[voiced]

            # consecutive diffs
            df0 = np.abs(np.diff(f0))
            if df0.size == 0:
                return {
                    "pitch_jump_count": 0.0,
                    "pitch_jump_count_per_sec": 0.0,
                    "mean_pitch_jump_hz": 0.0,
                    "max_pitch_jump_hz": 0.0,
                    "pitch_jump_score": 0.0,
                }

            # Threshold for a "jump" (configurable)
            jump_thr = float(getattr(config, "STROKE_PITCH_JUMP_THRESHOLD_HZ", 80.0))
            jump_idx = np.where(df0 >= jump_thr)[0]
            jump_count = int(jump_idx.size)

            duration = float(t[-1] - t[0]) if t.size > 1 else float(sound.get_total_duration())
            if duration <= 0:
                duration = float(sound.get_total_duration())

            jumps_per_sec = (jump_count / duration) if duration > 0 else 0.0

            mean_jump = float(np.mean(df0[jump_idx])) if jump_count > 0 else 0.0
            max_jump = float(np.max(df0[jump_idx])) if jump_count > 0 else 0.0

            # Convert to a 0..1 score (configurable)
            rate_thr = float(getattr(config, "STROKE_PITCH_JUMP_RATE_THRESHOLD", 0.5))  # jumps/sec
            rate_scale = float(getattr(config, "STROKE_PITCH_JUMP_RATE_SCALE", 1.0))
            score = 0.0
            if jumps_per_sec > rate_thr:
                score = float(np.clip((jumps_per_sec - rate_thr) / max(1e-6, rate_scale), 0.0, 1.0))

            return {
                "pitch_jump_count": float(jump_count),
                "pitch_jump_count_per_sec": float(jumps_per_sec),
                "mean_pitch_jump_hz": float(mean_jump),
                "max_pitch_jump_hz": float(max_jump),
                "pitch_jump_score": float(score),
                "pitch_jump_threshold_hz": float(jump_thr),
            }

        except Exception as e:
            print(f"Pitch jump analysis error: {e}")
            return {
                "pitch_jump_count": 0.0,
                "pitch_jump_count_per_sec": 0.0,
                "mean_pitch_jump_hz": 0.0,
                "max_pitch_jump_hz": 0.0,
                "pitch_jump_score": 0.0,
            }

    # ---------------------------
    # Parkinsonian analysis
    # ---------------------------

    def _analyze_parkinsons(self, sound) -> Optional[Dict[str, Any]]:
        try:
            f0_times, f0_raw, f0_dt = self._extract_pitch_contour(sound)
            if not f0_dt or f0_dt <= 0:
                return None

            f0_voiced = f0_raw[f0_raw > 0]
            if f0_voiced.size == 0:
                return None

            f0_std = float(np.std(f0_voiced))

            monotone_score = 0.0
            if f0_std < config.PD_F0_STD_THRESHOLD_HZ:
                denom = max(1e-6, float(getattr(config, "PD_F0_STD_SCALE_HZ", config.PD_F0_STD_THRESHOLD_HZ)))
                monotone_score = float(np.clip((config.PD_F0_STD_THRESHOLD_HZ - f0_std) / denom, 0.0, 1.0))

            _, intensity_db, _ = self._extract_intensity_contour(sound)
            int_std = float(np.std(intensity_db)) if intensity_db.size > 0 else 0.0

            hypophonia_score = 0.0
            if int_std < config.LOW_INTENSITY_STD_THRESHOLD_DB:
                hypophonia_score = float(np.clip(
                    (config.LOW_INTENSITY_STD_THRESHOLD_DB - int_std) / max(1e-6, config.LOW_INTENSITY_STD_THRESHOLD_DB),
                    0.0, 1.0
                ))

            tremor_score = 0.0
            tremor_ratio = 0.0

            f0_interp, _ = self._interpolate_voiced_contour(
                f0_times, f0_raw, max_gap_s=float(getattr(config, "PD_TREMOR_MAX_GAP_S", 0.12))
            )
            if f0_interp is not None and f0_interp.size > 50:
                fs = 1.0 / float(f0_dt)
                f0_detrend = f0_interp - np.mean(f0_interp)

                freqs, psd = welch(
                    f0_detrend,
                    fs=fs,
                    nperseg=min(len(f0_detrend), int(getattr(config, "PD_TREMOR_NPERSEG", 256)))
                )

                band_idx = np.where((freqs >= config.PD_TREMOR_FREQ_MIN) & (freqs <= config.PD_TREMOR_FREQ_MAX))[0]
                total_power = float(np.sum(psd))
                if total_power > 0 and band_idx.size > 0:
                    tremor_power = float(np.sum(psd[band_idx]))
                    tremor_ratio = tremor_power / total_power
                    if tremor_ratio > config.PD_TREMOR_POWER_THRESHOLD:
                        tremor_score = float(np.clip(
                            tremor_ratio / max(1e-6, config.PD_TREMOR_POWER_THRESHOLD),
                            0.0, 1.0
                        ))

            w_m = float(getattr(config, "WEIGHT_MONOTONE", 0.4))
            w_h = float(getattr(config, "WEIGHT_HYPOPHONIA", 0.3))
            w_t = float(getattr(config, "WEIGHT_TREMOR", 0.3))
            final_score = (monotone_score * w_m) + (hypophonia_score * w_h) + (tremor_score * w_t)

            metrics: Dict[str, Any] = {
                "f0_std": f0_std,
                "monotone_score": monotone_score,
                "intensity_std_db": int_std,
                "hypophonia_score": hypophonia_score,
                "tremor_power_ratio": tremor_ratio,
                "tremor_score": tremor_score,
            }

            details = (
                f"F0 Std: {f0_std:.1f}Hz (Monotone: {monotone_score:.2f}), "
                f"Intensity Std: {int_std:.1f}dB (Hypophonia: {hypophonia_score:.2f}), "
                f"Tremor: {tremor_score:.2f} (ratio: {tremor_ratio:.3f})"
            )
            return {"confidence": float(final_score), "metrics": metrics, "details": details}

        except Exception as e:
            print(f"PD Analysis Error: {e}")
            return None

    # ---------------------------
    # Pause duration metrics
    # ---------------------------

    def _analyze_pause_durations(self, sound) -> Dict[str, float]:
        try:
            tg = call(
                sound, "To TextGrid (silences)",
                100.0, 0.0, -25.0, 0.1, 0.1,
                "silent", "sounding"
            )
            num_intervals = call(tg, "Get number of intervals", 1)

            pauses = []
            for i in range(1, num_intervals + 1):
                label = call(tg, "Get label of interval", 1, i)
                if label == "silent":
                    start = call(tg, "Get start time of interval", 1, i)
                    end = call(tg, "Get end time of interval", 1, i)
                    pauses.append(float(end - start))

            if not pauses:
                return {"mean_pause_sec": 0.0, "median_pause_sec": 0.0, "max_pause_sec": 0.0,
                        "pause_count": 0.0, "total_pause_sec": 0.0, "pauses_ge_threshold": 0.0}

            p = np.asarray(pauses, dtype=float)
            thr = float(getattr(config, "DEMENTIA_PAUSE_DURATION_SEC", 1.0))
            return {
                "mean_pause_sec": float(np.mean(p)),
                "median_pause_sec": float(np.median(p)),
                "max_pause_sec": float(np.max(p)),
                "pause_count": float(len(p)),
                "total_pause_sec": float(np.sum(p)),
                "pauses_ge_threshold": float(np.sum(p >= thr))
            }

        except Exception as e:
            print(f"Pause duration analysis error: {e}")
            return {"mean_pause_sec": 0.0, "median_pause_sec": 0.0, "max_pause_sec": 0.0,
                    "pause_count": 0.0, "total_pause_sec": 0.0, "pauses_ge_threshold": 0.0}

    # ---------------------------
    # Rate variability (shared)
    # ---------------------------

    def _analyze_rate_variability(self, sound) -> float:
        try:
            tg = call(sound, "To TextGrid (silences)", 100.0, 0.0, -25.0, 0.1, 0.1, "silent", "sounding")
            num_intervals = call(tg, "Get number of intervals", 1)

            durations = []
            for i in range(1, num_intervals + 1):
                label = call(tg, "Get label of interval", 1, i)
                if label == "sounding":
                    start = call(tg, "Get start time of interval", 1, i)
                    end = call(tg, "Get end time of interval", 1, i)
                    durations.append(float(end - start))

            if len(durations) < 3:
                return 0.0

            d = np.asarray(durations, dtype=float)
            mean_d = float(np.mean(d))
            std_d = float(np.std(d))
            return float(std_d / mean_d) if mean_d > 0 else 0.0

        except Exception as e:
            print(f"Rate variability error: {e}")
            return 0.0

    # ---------------------------
    # Stroke / motor speech (now includes pitch jump metrics)
    # ---------------------------

    def _analyze_stroke_motor(self, sound) -> Optional[Dict[str, Any]]:
        try:
            rate_cv = self._analyze_rate_variability(sound)

            instability_thr = float(getattr(config, "STROKE_RATE_CV_THRESHOLD", 0.50))
            instability_scale = float(getattr(config, "STROKE_RATE_CV_SCALE", 0.50))
            instability_score = 0.0
            if rate_cv > instability_thr:
                instability_score = float(np.clip((rate_cv - instability_thr) / max(1e-6, instability_scale), 0.0, 1.0))

            # Formant bandwidth blur
            formant = sound.to_formant_burg()  
            num_frames = formant.get_number_of_frames()

            f1_bws, f2_bws = [], []
            for i in range(1, num_frames + 1):
                t = formant.get_time_from_frame_number(i)
                f1_bw = formant.get_bandwidth_at_time(1, t)
                f2_bw = formant.get_bandwidth_at_time(2, t)
                if not np.isnan(f1_bw):
                    f1_bws.append(float(f1_bw))
                if not np.isnan(f2_bw):
                    f2_bws.append(float(f2_bw))

            mean_bw = 0.0
            if f1_bws and f2_bws:
                mean_bw = (float(np.mean(f1_bws)) + float(np.mean(f2_bws))) / 2.0

            # Convert mean_bw to a 0..1 blur_score so config threshold 0.2 makes sense
            bw_norm_min = float(getattr(config, "STROKE_BW_NORM_MIN_HZ", 300.0))
            bw_norm_range = float(getattr(config, "STROKE_BW_NORM_RANGE_HZ", 200.0))
            blur_score = float(np.clip((mean_bw - bw_norm_min) / max(1e-6, bw_norm_range), 0.0, 1.0))

            blur_thr = float(getattr(config, "STROKE_FORMANT_BLUR_THRESHOLD", 0.2))
            blur_flag = blur_score >= blur_thr

            # Pitch jumps
            pj = self._pitch_jump_metrics(sound)
            pitch_jump_score = float(pj.get("pitch_jump_score", 0.0))

            # Confidence blend (weights configurable)
            w_blur = float(getattr(config, "STROKE_WEIGHT_BLUR", 0.45))
            w_rate = float(getattr(config, "STROKE_WEIGHT_RATE", 0.35))
            w_pitch = float(getattr(config, "STROKE_WEIGHT_PITCH", 0.20))
            confidence = (blur_score * w_blur) + (instability_score * w_rate) + (pitch_jump_score * w_pitch)

            metrics = {
                "rate_cv": float(rate_cv),
                "instability_score": float(instability_score),
                "formant_mean_bandwidth_hz": float(mean_bw),
                "blur_score": float(blur_score),
                "blur_threshold_score": float(blur_thr),
                "blur_flag": bool(blur_flag),
                # Pitch jump metrics (numbers)
                **pj
            }

            details = (
                f"Rate CV: {rate_cv:.2f} (Instability: {instability_score:.2f}); "
                f"Mean BW: {mean_bw:.0f}Hz (Blur score: {blur_score:.2f}, thr: {blur_thr:.2f}); "
                f"Pitch jumps/sec: {pj.get('pitch_jump_count_per_sec', 0.0):.2f} (Score: {pitch_jump_score:.2f})"
            )
            return {"confidence": float(confidence), "metrics": metrics, "details": details}

        except Exception as e:
            print(f"Stroke analysis error: {e}")
            return None

    # ---------------------------
    # ADHD acoustic
    # ---------------------------

    def _analyze_adhd_acoustic(self, sound) -> Dict[str, Any]:
        try:
            rate_cv = self._analyze_rate_variability(sound)
            thr = float(getattr(config, "ADHD_RATE_VARIABILITY_THRESHOLD", 0.35))
            scale = float(getattr(config, "ADHD_RATE_VARIABILITY_SCALE", 0.30))

            score = 0.0
            if rate_cv > thr:
                score = float(np.clip((rate_cv - thr) / max(1e-6, scale), 0.0, 1.0))

            return {
                "confidence": float(score),
                "metrics": {"rate_cv": float(rate_cv), "threshold": float(thr)},
                "details": f"Rate variability (CV): {rate_cv:.2f} (thr: {thr:.2f})"
            }
        except Exception as e:
            print(f"ADHD acoustic error: {e}")
            return {"confidence": 0.0, "metrics": {"rate_cv": 0.0}, "details": ""}

    # ---------------------------
    # Language markers
    # ---------------------------

    def _analyze_language_markers(self, transcript: str) -> Dict[str, Any]:
        doc = self.nlp(transcript)

        words = [t.text.lower() for t in doc if not t.is_punct and not t.is_space]
        if not words:
            return {
                "metrics": {},
                "dementia_score": 0.0,
                "adhd_score": 0.0,
                "dementia_details": "",
                "adhd_details": ""
            }

        unique_words = set(words)
        ttr = len(unique_words) / len(words)

        filled_pauses = {"um", "uh", "er", "ah"}
        pause_count = sum(1 for w in words if w in filled_pauses)

        sentences = list(doc.sents)
        filled_pause_rate = pause_count / len(sentences) if sentences else 0.0

        dementia_score = 0.0
        if ttr < float(getattr(config, "DEMENTIA_TTR_THRESHOLD", 0.40)):
            dementia_score += 0.4
        if filled_pause_rate > float(getattr(config, "DEMENTIA_FILLED_PAUSE_RATE", 3.0)):
            dementia_score += 0.4

        adhd_score = 0.0  # placeholder

        return {
            "metrics": {
                "ttr": float(ttr),
                "filled_pause_rate": float(filled_pause_rate),
            },
            "dementia_score": float(min(0.9, dementia_score)),
            "dementia_details": f"TTR: {ttr:.2f}, Filled pauses/sent: {filled_pause_rate:.2f}",
            "adhd_score": float(adhd_score),
            "adhd_details": ""
        }
