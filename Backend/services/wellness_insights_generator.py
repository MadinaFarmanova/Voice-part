import datetime
from typing import Dict, Any, List


class WellnessInsightsGenerator:
    """
    Generates human-readable, non-diagnostic wellness insights based on 7-day
    aggregated voice and health signal data.
    """

    def generate_insights(
        self,
        aggregated_data: Dict[str, Any],
        signals_history: List[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Main entry point. Takes overall trends and optional daily signals history
        to build contextual insights.

        Args:
            aggregated_data: Dictionary containing trends and averages
                Expected keys: 'overall_trend', 'period_days', optionally 'metrics_averages'
            signals_history: Optional list of specific health signals triggered during the period

        Returns:
            List of insight dictionaries.
        """
        insights = []

        trend = aggregated_data.get("overall_trend", "stable")
        period = aggregated_data.get("period_days", 7)
        metrics = aggregated_data.get("metrics_averages", {})

        # 1. Overall trend insight
        if trend == "stable":
            insights.append({
                "type": "consistency",
                "insight_text": f"Your voice patterns have been relatively stable over the past {period} days.",
                "confidence": 0.90
            })
        elif trend == "increasing":
            insights.append({
                "type": "trend",
                "insight_text": f"We noticed a slight upward trend in your voice energy and pitch over the last {period} days.",
                "confidence": 0.80
            })
        elif trend == "decreasing":
            insights.append({
                "type": "trend",
                "insight_text": f"Your voice patterns showed a slight decrease in energy over the last {period} days.",
                "confidence": 0.80
            })

        # 2. Metric-based respiratory insights
        respiratory_signal_days = metrics.get("respiratory_signal_days", 0)
        wheeze_occurrences = metrics.get("wheeze_occurrences", 0)
        avg_breath_regularity_variance = metrics.get("avg_breath_regularity_variance", 0.0)
        avg_words_per_breath = metrics.get("avg_words_per_breath", 0.0)

        req_days = 1 if period == 1 else 2

        if respiratory_signal_days >= req_days or wheeze_occurrences >= req_days:
            insights.append({
                "type": "respiratory_observation",
                "insight_text": "Breathing-related voice markers appeared in multiple sessions this week.",
                "confidence": 0.78
            })
        elif avg_breath_regularity_variance > 0.15:
            insights.append({
                "type": "respiratory_observation",
                "insight_text": "Breathing patterns appeared less regular during this period.",
                "confidence": 0.72
            })
        elif avg_words_per_breath > 0 and avg_words_per_breath < 5:
            insights.append({
                "type": "respiratory_observation",
                "insight_text": "Shorter speech segments per breath were observed in recent sessions.",
                "confidence": 0.70
            })

        # 3. Metric-based neuro insights
        avg_mean_pause_sec = metrics.get("avg_mean_pause_sec", 0.0)
        avg_pause_count = metrics.get("avg_pause_count", 0.0)
        avg_blur_score = metrics.get("avg_blur_score", 0.0)
        avg_instability_score = metrics.get("avg_instability_score", 0.0)

        if avg_mean_pause_sec > 0.8 or avg_pause_count >= 3:
            insights.append({
                "type": "neuro_observation",
                "insight_text": "Longer or more frequent pauses were observed across recent voice sessions.",
                "confidence": 0.76
            })

        if avg_blur_score > 0.5 or avg_instability_score > 0.5:
            insights.append({
                "type": "neuro_observation",
                "insight_text": "Some speech timing and coordination markers showed increased variability this week.",
                "confidence": 0.74
            })

        # 4. Voice quality insight
        avg_jitter = metrics.get("jitter", 0.0)
        avg_shimmer = metrics.get("shimmer", 0.0)
        avg_hnr = metrics.get("hnr", 0.0)

        if avg_jitter > 0.03 or avg_shimmer > 0.10:
            insights.append({
                "type": "voice_quality",
                "insight_text": "Voice stability markers were somewhat more variable during this period.",
                "confidence": 0.73
            })
        elif avg_hnr > 0 and avg_hnr < 10:
            insights.append({
                "type": "voice_quality",
                "insight_text": "Some mild changes in voice clarity markers were observed this week.",
                "confidence": 0.70
            })

        # 5. Contextual signal insights
        if signals_history:
            stress_days = set()
            fatigue_days = set()
            sleep_deprivation_days = set()

            for signal in signals_history:
                if "timestamp" not in signal:
                    continue

                try:
                    dt = datetime.datetime.fromisoformat(signal["timestamp"].replace("Z", "+00:00"))
                    day_name = dt.strftime("%A")
                except ValueError:
                    continue

                signal_type = signal.get("signal_type")
                if signal_type == "stress":
                    stress_days.add(day_name)
                elif signal_type == "fatigue":
                    fatigue_days.add(day_name)
                elif signal_type == "sleep_deprivation":
                    sleep_deprivation_days.add(day_name)

            if stress_days:
                insights.append({
                    "type": "observation",
                    "insight_text": f"Stress-related voice patterns appeared slightly elevated on {self._format_days(stress_days)}.",
                    "confidence": 0.85
                })

            if fatigue_days:
                insights.append({
                    "type": "observation",
                    "insight_text": f"Fatigue-related voice markers appeared on {self._format_days(fatigue_days)}.",
                    "confidence": 0.85
                })

            if sleep_deprivation_days:
                insights.append({
                    "type": "observation",
                    "insight_text": f"Sleep-related vocal changes were observed on {self._format_days(sleep_deprivation_days)}.",
                    "confidence": 0.80
                })

            if not fatigue_days and not sleep_deprivation_days and trend == "stable":
                insights.append({
                    "type": "recovery",
                    "insight_text": "No strong fatigue-related voice changes were observed during this period.",
                    "confidence": 0.72
                })

        return insights

    def _format_days(self, days_set) -> str:
        weekday_order = {
            "Monday": 1,
            "Tuesday": 2,
            "Wednesday": 3,
            "Thursday": 4,
            "Friday": 5,
            "Saturday": 6,
            "Sunday": 7,
        }
        days = sorted(list(days_set), key=lambda d: weekday_order.get(d, 99))

        if len(days) == 1:
            return days[0]
        if len(days) == 2:
            return f"{days[0]} and {days[1]}"
        return ", ".join(days[:-1]) + f", and {days[-1]}"
