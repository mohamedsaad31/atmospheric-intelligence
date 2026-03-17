"""Tests for the forecast engine module."""

import pytest
from datetime import datetime
import numpy as np

from atmospheric_intelligence.forecast import (
    HyperlocalForecastEngine,
    ConfidenceInterval,
    ForecastPoint,
    WeatherCondition
)


class TestConfidenceInterval:
    """Tests for ConfidenceInterval dataclass."""
    
    def test_normal_interval(self):
        ci = ConfidenceInterval(lower=10.0, upper=20.0)
        assert ci.lower == 10.0
        assert ci.upper == 20.0
        assert ci.width == 10.0
        assert ci.midpoint == 15.0
    
    def test_swapped_bounds_fixed(self):
        """Test that swapped bounds are automatically corrected."""
        ci = ConfidenceInterval(lower=20.0, upper=10.0)
        assert ci.lower == 10.0
        assert ci.upper == 20.0
    
    def test_confidence_level_clamped(self):
        """Test that invalid confidence levels are clamped."""
        ci = ConfidenceInterval(lower=10.0, upper=20.0, confidence_level=1.5)
        assert ci.confidence_level == 1.0
        
        ci2 = ConfidenceInterval(lower=10.0, upper=20.0, confidence_level=-0.5)
        assert ci2.confidence_level == 0.0


class TestHyperlocalForecastEngine:
    """Tests for HyperlocalForecastEngine."""
    
    @pytest.fixture
    def engine(self):
        return HyperlocalForecastEngine()
    
    def test_clamp_value(self, engine):
        assert engine._clamp_value(50, 0, 100) == 50
        assert engine._clamp_value(-10, 0, 100) == 0
        assert engine._clamp_value(150, 0, 100) == 100
    
    def test_confidence_interval_with_zero_std(self, engine):
        """Test that zero std doesn't cause division errors."""
        ci = engine._calculate_confidence_interval(20.0, 0.0)
        assert ci.lower < ci.upper
        assert ci.width > 0
    
    def test_confidence_interval_with_negative_std(self, engine):
        """Test that negative std is handled correctly."""
        ci = engine._calculate_confidence_interval(20.0, -5.0)
        assert ci.lower < ci.upper
    
    def test_confidence_interval_with_large_std(self, engine):
        """Test that very large std doesn't cause overflow."""
        ci = engine._calculate_confidence_interval(20.0, 1e10)
        assert np.isfinite(ci.lower)
        assert np.isfinite(ci.upper)
    
    def test_confidence_interval_respects_bounds(self, engine):
        """Test that bounds are properly applied."""
        ci = engine._calculate_confidence_interval(
            mean=5.0, std=100.0,
            min_bound=0.0, max_bound=100.0
        )
        assert ci.lower >= 0.0
        assert ci.upper <= 100.0
    
    def test_generate_forecast_invalid_latitude(self, engine):
        with pytest.raises(ValueError, match="Invalid latitude"):
            engine.generate_forecast(latitude=100, longitude=0)
    
    def test_generate_forecast_invalid_longitude(self, engine):
        with pytest.raises(ValueError, match="Invalid longitude"):
            engine.generate_forecast(latitude=0, longitude=200)
    
    def test_generate_forecast_length(self, engine):
        forecast = engine.generate_forecast(40.7128, -74.0060, days=3)
        assert len(forecast) == 3 * 24
    
    def test_generate_forecast_days_clamped(self, engine):
        """Test that days parameter is clamped to valid range."""
        forecast = engine.generate_forecast(40.7128, -74.0060, days=30)
        assert len(forecast) == 14 * 24  # Max 14 days
        
        forecast2 = engine.generate_forecast(40.7128, -74.0060, days=0)
        assert len(forecast2) == 1 * 24  # Min 1 day
    
    def test_forecast_values_within_bounds(self, engine):
        """Test that all forecast values are within physical bounds."""
        forecast = engine.generate_forecast(40.7128, -74.0060, days=7)
        
        for point in forecast:
            assert engine.TEMP_MIN <= point.temperature <= engine.TEMP_MAX
            assert engine.HUMIDITY_MIN <= point.humidity <= engine.HUMIDITY_MAX
            assert 0 <= point.precipitation_probability <= 1
            assert 0 <= point.wind_speed <= engine.WIND_SPEED_MAX
            assert 0 <= point.wind_direction < 360
    
    def test_forecast_confidence_intervals_valid(self, engine):
        """Test that all confidence intervals are properly formed."""
        forecast = engine.generate_forecast(40.7128, -74.0060, days=3)
        
        for point in forecast:
            assert point.temperature_ci.lower <= point.temperature_ci.upper
            assert point.humidity_ci.lower <= point.humidity_ci.upper
            assert point.temperature_ci.lower >= engine.TEMP_MIN
            assert point.temperature_ci.upper <= engine.TEMP_MAX
    
    def test_get_forecast_summary(self, engine):
        forecast = engine.generate_forecast(40.7128, -74.0060, days=2)
        summary = engine.get_forecast_summary(forecast)
        
        assert "period_start" in summary
        assert "period_end" in summary
        assert "temperature_min" in summary
        assert "temperature_max" in summary
        assert summary["total_points"] == 48
    
    def test_get_forecast_summary_empty(self, engine):
        summary = engine.get_forecast_summary([])
        assert summary == {}
    
    def test_anomaly_detection(self, engine):
        is_anomaly, score = engine._detect_anomaly(50.0, 20.0, 5.0)
        assert is_anomaly is True
        assert score == 6.0
        
        is_anomaly2, score2 = engine._detect_anomaly(21.0, 20.0, 5.0)
        assert is_anomaly2 is False
        assert score2 == 0.2
    
    def test_anomaly_detection_zero_std(self, engine):
        """Test anomaly detection handles zero std gracefully."""
        is_anomaly, score = engine._detect_anomaly(25.0, 20.0, 0.0)
        assert is_anomaly is False
        assert score == 0.0
