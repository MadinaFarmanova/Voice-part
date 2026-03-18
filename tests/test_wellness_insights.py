import pytest
from Backend.services.wellness_insights_generator import WellnessInsightsGenerator

@pytest.fixture
def generator():
    return WellnessInsightsGenerator()

def test_stable_patterns(generator):
    evidence = {
        "period_days": 7,
        "overall_trend": "stable"
    }
    
    insights = generator.generate_insights(evidence)
    
    assert len(insights) >= 1
    assert "stable" in insights[0]["insight_text"].lower()
    assert insights[0]["type"] == "consistency"

def test_increasing_trend(generator):
    evidence = {
        "period_days": 7,
        "overall_trend": "increasing"
    }
    
    insights = generator.generate_insights(evidence)
    assert len(insights) >= 1
    assert "upward trend" in insights[0]["insight_text"].lower()

def test_decreasing_trend(generator):
    evidence = {
        "period_days": 7,
        "overall_trend": "decreasing"
    }
    
    insights = generator.generate_insights(evidence)
    assert len(insights) >= 1
    assert "decrease in energy" in insights[0]["insight_text"].lower()

def test_contextual_signals(generator):
    evidence = {
        "period_days": 7,
        "overall_trend": "increasing"
    }
    
    # Mock some health signals triggered over the week
    history = [
        {"timestamp": "2023-10-10T14:30:00Z", "signal_type": "stress"}, # Tuesday
        {"timestamp": "2023-10-12T09:15:00Z", "signal_type": "stress"}, # Thursday
        {"timestamp": "2023-10-14T22:00:00Z", "signal_type": "fatigue"} # Saturday
    ]
    
    insights = generator.generate_insights(evidence, history)
    
    # We should have the trend insight, plus the two contextual ones
    assert len(insights) == 3
    
    texts = [i["insight_text"] for i in insights]
    
    # Check that it extracted the correct days
    stress_text = next(t for t in texts if "stress" in t.lower())
    assert "Tuesday" in stress_text
    assert "Thursday" in stress_text
    
    fatigue_text = next(t for t in texts if "tiredness" in t.lower())
    assert "Saturday" in fatigue_text

def test_good_recovery(generator):
    evidence = {
        "period_days": 7,
        "overall_trend": "stable" # stable + no fatigue = good rest
    }
    
    history = [
        {"timestamp": "2023-10-10T14:30:00Z", "signal_type": "stress"}, # Stress is fine, as long as no fatigue
    ]
    
    insights = generator.generate_insights(evidence, history)
    
    recovery_insight = next((i for i in insights if i["type"] == "recovery"), None)
    assert recovery_insight is not None
    assert "good rest" in recovery_insight["insight_text"].lower()
