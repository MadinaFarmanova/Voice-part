import datetime
try:
    from Backend.services.health_signals_config import THRESHOLDS, SCORING
except ModuleNotFoundError:
    from services.health_signals_config import THRESHOLDS, SCORING

class HealthSignalsDetector:
    """
    Detects wellness signals (stress, anxiety, fatigue, sleep deprivation)
    based on audio feature deviations from a baseline.( from voice_profile)
    """

    def __init__(self):
        pass

    def detect_stress_signals(self, deviations):
        """
        Detects stress based on F0 elevation, speech rate increase, and pitch variability.
        """
        score = 0.0
        explanations = []
        features_used = []
        
        # 1. Pitch Elevation
        f0_dev = deviations.get("f0_deviation", 0.0)
        if f0_dev > THRESHOLDS["stress"]["f0_elevation_min"]:
            score += SCORING["stress"]["f0_elevation"]
            explanations.append(f"Pitch {f0_dev*100:.1f}% higher than baseline")
            features_used.append("f0_elevation")

        # 2. Speech Rate Increase
        rate_dev = deviations.get("rate_deviation", 0.0)
        if rate_dev > THRESHOLDS["stress"]["speech_rate_increase"]:
            score += SCORING["stress"]["speech_rate_increase"]
            explanations.append(f"Speech rate {rate_dev*100:.1f}% faster than normal")
            features_used.append("speech_rate_increase")
            
        # 3. Pitch Variability
        std_dev = deviations.get("f0_std_deviation", 0.0)
        if std_dev > THRESHOLDS["stress"]["pitch_variability_increase"]:
             score += SCORING["stress"]["pitch_variability"]
             explanations.append(f"Pitch variability increased by {std_dev*100:.1f}%")
             features_used.append("pitch_variability")

        # Optional guard to reduce false positives:
        # Require at least 2 markers OR a high combined score to trigger meaningful stress.
        triggered = (len(features_used) >= 2) or (score >= 0.4)

        return {
            "signal_type": "stress",
            "confidence_score": min(score, 1.0),
            "explanation": " and ".join(explanations) if (explanations and triggered) else "No significant stress markers detected",
            "features_used": features_used if triggered else [],
            "baseline_comparison": {
                "f0_deviation": f0_dev,
                "rate_deviation": rate_dev
            },
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
        }

    def detect_anxiety_patterns(self, deviations):
        """
        Detects anxiety based on pitch/rate variability and voice quality (shimmer/jitter/hnr).
        """
        score = 0.0
        explanations = []
        features_used = []

        # 1. Pitch Variability (Jumps up and down)
        std_dev = deviations.get("f0_std", 0.0)
        # Assuming f0_variability_ratio threshold in config is actually a ratio like 1.5,
        # ...
        if (std_dev + 1.0) > THRESHOLDS["anxiety"]["f0_variability_ratio"]:
            score += SCORING["anxiety"]["f0_variability"]
            explanations.append("Pitch variability significantly higher than normal")
            features_used.append("f0_variability")

        # 2. Voice Breaks/Cracks (HNR drop, Shimmer increase)
        # HNR drop
        hnr_diff = deviations.get("hnr", 0.0) # Baseline - Current
        hnr_drop_threshold = THRESHOLDS["anxiety"].get("hnr_drop", 0.05)

        if hnr_diff > hnr_drop_threshold:
             score += SCORING["anxiety"]["voice_breaks"]
             explanations.append("Voice quality reduced (possible voice cracks/breathiness)")
             features_used.append("voice_quality_drop")
             
        # Jitter increase
        jitter_dev = deviations.get("jitter", 0.0)
        # e.g., if jitter is > 50% higher than baseline
        if jitter_dev > 0.5:
             score += 0.1 # augment score
             explanations.append("Increased jitter detected")

        # Optional guard to reduce false positives:
        print(f"ANXIETY DEBUG - std_dev: {std_dev}, hnr_diff: {hnr_diff}, jitter_dev: {jitter_dev}, final score: {score}")
        triggered = (len(features_used) >= 2) or (score >= 0.4)

        return {
            "signal_type": "anxiety",
            "confidence_score": min(score, 1.0),
            "explanation": " and ".join(explanations) if (explanations and triggered) else "No significant anxiety markers detected",
            "features_used": features_used if triggered else [],
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
        }

    def detect_fatigue_patterns(self, deviations):
        """
        Detects fatigue: energy drop, monotone pitch, slower speech, breathier voice.
        """
        score = 0.0
        explanations = []
        features_used = []

        # 1. Energy Drop
        intensity_dev = deviations.get("intensity_deviation", 0.0)
        if intensity_dev < -THRESHOLDS["fatigue"]["energy_drop"]:
            score += SCORING["fatigue"]["energy_drop"]
            explanations.append(f"Energy {abs(intensity_dev)*100:.1f}% lower than baseline")
            features_used.append("energy_drop")

        # 2. Monotone (Reduced Pitch Range/Std)
        std_dev = deviations.get("f0_std_deviation", 0.0)
        # Using ratio: ratio = std_dev + 1.0
        if (std_dev + 1.0) < THRESHOLDS["fatigue"]["f0_std_drop"]:
            score += SCORING["fatigue"]["monotone"]
            explanations.append("Voice is flatter/more monotone than normal")
            features_used.append("monotone_pitch")

        # 3. Slower Speech
        rate_dev = deviations.get("rate_deviation", 0.0)
        if rate_dev < -THRESHOLDS["fatigue"]["speech_rate_decrease"]:
             score += SCORING["fatigue"]["slow_speech"]
             explanations.append(f"Speech rate {abs(rate_dev)*100:.1f}% slower")
             features_used.append("slow_speech")

        # 4. Breathier / more noise (proxy: HNR drop)
        hnr_diff = deviations.get("hnr_diff", 0.0)
        hnr_drop_threshold = THRESHOLDS["fatigue"].get("hnr_drop", 0.15)

        if hnr_drop_threshold <= 1.0:
            hnr_drop_threshold_db = 3.0
        else:
            hnr_drop_threshold_db = hnr_drop_threshold

        if hnr_diff > hnr_drop_threshold_db:
            score += SCORING["fatigue"]["breathy_voice"]
            explanations.append("Voice clarity reduced (breathier/more noise than normal)")
            features_used.append("breathy_voice")

        # Optional guard to reduce false positives:
        triggered = (len(features_used) >= 2) or (score >= 0.4)

        return {
            "signal_type": "fatigue",
            "confidence_score": min(score, 1.0),
            "explanation": " and ".join(explanations) if (explanations and triggered) else "No significant fatigue markers detected",
            "features_used": features_used if triggered else [],
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
        }

    def detect_sleep_deprivation(self, deviations, history=None):
        """
        Detects sleep deprivation. Combines fatigue with consistency and time of day.
        """
        # Start with fatigue score
        fatigue_result = self.detect_fatigue_patterns(deviations)
        
        score = 0.0
        explanations = []
        features_used = []
        
        if fatigue_result["confidence_score"] > 0.3:
            score += SCORING["sleep_deprivation"]["fatigue_signals"]
            explanations.append("Significant fatigue signals present")
            features_used.append("fatigue_signals")
        
        # Check history consistency
        if history and len(history) >= 3:
            recent_fatigue = [h.get("fatigue_score", 0) > 0.3 for h in history[-3:]]
            if all(recent_fatigue):
                score += SCORING["sleep_deprivation"]["consistency"]
                explanations.append("Consistent fatigue across recent interactions")
                features_used.append("consistent_fatigue")

        # Time of day
        current_hour = datetime.datetime.utcnow().hour
        if current_hour >= 23 or current_hour < 5:
            score += SCORING["sleep_deprivation"]["time_of_day"]
            explanations.append("Late night activity detected")
            features_used.append("late_night")

        # Reduced clarity (proxy via HNR drop)
        hnr_diff = deviations.get("hnr_diff", 0.0)
        clarity_threshold = THRESHOLDS["sleep_deprivation"].get("speech_clarity_drop", 0.2)
        if clarity_threshold <= 1.0:
            clarity_threshold_db = 4.0
        else:
            clarity_threshold_db = clarity_threshold

        if hnr_diff > clarity_threshold_db:
            score += SCORING["sleep_deprivation"]["reduced_clarity"]
            explanations.append("Speech clarity reduced compared to baseline")
            features_used.append("reduced_clarity")

        triggered = (len(features_used) >= 2) or (score >= 0.4)

        return {
            "signal_type": "sleep_deprivation",
            "confidence_score": min(score, 1.0),
            "explanation": " and ".join(explanations) if (explanations and triggered) else "No sleep deprivation patterns detected",
            "features_used": features_used if triggered else [],
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
        }

    def detect_mood_trends(self, current_week_avg, previous_weeks_avgs):
        """
        Analyzes mood trends over time.
        """
        trends = {}
        
        # Analyze Pitch Trend
        pitch_diff = current_week_avg.get("f0_mean", 0) - previous_weeks_avgs.get("f0_mean", 0)
        if pitch_diff > 10:
            trends["pitch"] = "Increasing (Possible rising energy/stress)"
        elif pitch_diff < -10:
            trends["pitch"] = "Decreasing (Possible lowering energy/sadness)"
        else:
            trends["pitch"] = "Stable"
            
        # Analyze Energy Trend
        energy_diff = current_week_avg.get("intensity", 0) - previous_weeks_avgs.get("intensity", 0)
        if energy_diff > 5:
             trends["energy"] = "Increasing"
        elif energy_diff < -5:
             trends["energy"] = "Decreasing"
        else:
             trends["energy"] = "Stable"
             
        return {
             "signal_type": "mood_trend",
             "trends": trends,
             "confidence_score": 0.8, # Placeholder confidence_score
             "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
        }
