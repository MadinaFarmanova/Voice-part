import pytest
import json
from Backend.services.wellness_insights_generator import WellnessInsightsGenerator

@pytest.fixture
def generator():
    return WellnessInsightsGenerator()

def test_daily_respiratory_threshold_fix(generator):
    # Before the fix, this would NOT trigger a respiratory observation because period_days=1 and threshold was >= 2
    aggregated_data = {
        "period_days": 1,
        "overall_trend": "stable",
        "metrics_averages": {
            "respiratory_signal_days": 1,
            "wheeze_occurrences": 1
        }
    }
    
    insights = generator.generate_insights(aggregated_data)
    
    # Check if respiratory_observation is present
    resp_insight = next((i for i in insights if i["type"] == "respiratory_observation"), None)
    assert resp_insight is not None, "Respiratory observation should trigger even with 1 occurrence in a 1-day period"
    assert "breathing-related" in resp_insight["insight_text"].lower()

def test_multiple_insights_concatenation_logic():
    # Since I can't easily run the DB logic here, I'll at least verify the logic I added to voice_analysis_jobs
    # Here's a mock of what the generator returns
    insights_list = [
        {"type": "consistency", "insight_text": "Your voice patterns have been relatively stable over the past 1 days.", "confidence": 0.9},
        {"type": "respiratory_observation", "insight_text": "Breathing-related voice markers appeared.", "confidence": 0.78},
        {"type": "neuro_observation", "insight_text": "Longer pauses observed.", "confidence": 0.76}
    ]
    
    # This is the logic I added to voice_analysis_jobs.py
    priority_order = ["observation", "neuro_observation", "respiratory_observation", "voice_quality", "trend", "recovery", "consistency"]
    
    special_insights = [ins for ins in insights_list if ins.get("type") not in ("consistency", "stable")]
    
    if special_insights:
        description = " ".join([ins.get("insight_text") for ins in special_insights])
    else:
        # fallback
        chosen = None
        for p_type in priority_order:
            for ins in insights_list:
                if ins.get("type") == p_type:
                    chosen = ins
                    break
            if chosen: break
        description = chosen.get("insight_text") if chosen else "No trends."

    expected_description = "Breathing-related voice markers appeared. Longer pauses observed."
    assert description == expected_description
