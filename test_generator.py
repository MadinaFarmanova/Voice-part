import sys
import os
import json

from Backend.services.wellness_insights_generator import WellnessInsightsGenerator
gen = WellnessInsightsGenerator()

aggregated_data = {
    'period_days': 1,
    'overall_trend': 'stable',
    'metrics_averages': {
        'jitter': 0.04,
        'shimmer': 0.12,
        'hnr': 8.0,
        'wheeze_occurrences': 1,
        'respiratory_signal_days': 1,
        'avg_words_per_breath': 3.0,
        'avg_breath_regularity_variance': 0.3,
        'avg_pause_count': 4.0,
        'avg_mean_pause_sec': 1.0,
        'avg_blur_score': 0.8,
        'avg_instability_score': 0.8
    }
}

insights = gen.generate_insights(aggregated_data, [])
print('INSIGHTS:', json.dumps(insights, indent=2))

priority_order = [
    'observation',
    'neuro_observation',
    'respiratory_observation',
    'voice_quality',
    'trend',
    'consistency',
]
chosen = None
for p_type in priority_order:
    for ins in insights:
        if ins.get('type') == p_type:
            chosen = ins
            break
    if chosen:
        break
if not chosen:
    chosen = insights[0]

print('CHOSEN:', chosen)
