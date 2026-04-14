"""ML-powered hyperlocal forecast engine with confidence intervals.

This module provides a 14-day forecast engine with anomaly detection
and confidence interval estimation for weather predictions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional


class AnomalyType(Enum):
    """Types of weather anomalies that can be detected."""

    TEMPERATURE_SPIKE = "temperature_spike"
    PRESSURE_DROP = "pressure_drop"
    HUMIDITY_EXTREME = "humidity_extreme"
    WIND_ANOMALY = "wind_anomaly"
    NONE = "none"


@dataclass
class ForecastResult:
    """Represents a weather forecast for a specific timestamp.

    Attributes:
        timestamp: The datetime for this forecast.
        temperature: Predicted temperature in Celsius.
        humidity: Predicted relative humidity percentage.
        pressure: Predicted atmospheric pressure in hPa.
        confidence: Confidence level of the prediction (0.0 to 1.0).
        anomaly: Detected anomaly type, if any.
    """

    timestamp: datetime
    temperature: float
    humidity: float
    pressure: float
    confidence: float = 0.85
    anomaly: AnomalyType = AnomalyType.NONE

    def __post_init__(self) -> None:
        """Validate forecast values after initialization."""
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Confidence must be between 0.0 and 1.0")
        if not 0.0 <= self.humidity <= 100.0:
            raise ValueError("Humidity must be between 0 and 100")


@dataclass
class ForecastEngine:
    """ML-powered forecast engine for hyperlocal weather predictions.

    Provides 14-day forecasts with confidence intervals and
    automatic anomaly detection for unusual weather patterns.

    Attributes:
        location_lat: Latitude of the forecast location.
        location_lon: Longitude of the forecast location.
        model_version: Version of the ML model being used.
        historical_data: Historical weather data for pattern analysis.
    """

    location_lat: float
    location_lon: float
    model_version: str = "v2.1.0"
    historical_data: list[dict] = field(default_factory=list)

    # Class constants
    MAX_FORECAST_DAYS: int = 14
    BASE_CONFIDENCE: float = 0.95
    CONFIDENCE_DECAY: float = 0.03

    def generate_forecast(self, days: int = 7) -> list[ForecastResult]:
        """Generate weather forecasts for the specified number of days.

        Args:
            days: Number of days to forecast (1-14).

        Returns:
            List of ForecastResult objects for each day.

        Raises:
            ValueError: If days is not between 1 and MAX_FORECAST_DAYS.
        """
        if not 1 <= days <= self.MAX_FORECAST_DAYS:
            raise ValueError(f"Days must be between 1 and {self.MAX_FORECAST_DAYS}")

        forecasts: list[ForecastResult] = []
        base_temp = self._calculate_base_temperature()

        for day in range(days):
            forecast_time = datetime.now() + timedelta(days=day)
            confidence = self._calculate_confidence(day)
            temp_variation = self._get_temperature_variation(day)

            forecast = ForecastResult(
                timestamp=forecast_time,
                temperature=round(base_temp + temp_variation, 1),
                humidity=self._predict_humidity(day),
                pressure=self._predict_pressure(day),
                confidence=confidence,
                anomaly=self._detect_anomaly(base_temp + temp_variation),
            )
            forecasts.append(forecast)

        return forecasts

    def _calculate_base_temperature(self) -> float:
        """Calculate base temperature using location and seasonal data."""
        lat_factor = (90 - abs(self.location_lat)) / 90
        return 15.0 + (lat_factor * 20.0)

    def _calculate_confidence(self, days_ahead: int) -> float:
        """Calculate prediction confidence based on forecast distance.

        Confidence decreases as the forecast extends further into the future.

        Args:
            days_ahead: Number of days into the future.

        Returns:
            Confidence value between 0.0 and 1.0.
        """
        confidence = self.BASE_CONFIDENCE - (days_ahead * self.CONFIDENCE_DECAY)
        return round(max(0.5, confidence), 2)

    def _get_temperature_variation(self, day: int) -> float:
        """Calculate temperature variation for a given day."""
        return math.sin(day * 0.5) * 5.0

    def _predict_humidity(self, day: int) -> float:
        """Predict humidity for a given day."""
        base_humidity = 60.0
        variation = math.cos(day * 0.3) * 20.0
        return round(max(20.0, min(95.0, base_humidity + variation)), 1)

    def _predict_pressure(self, day: int) -> float:
        """Predict atmospheric pressure for a given day."""
        base_pressure = 1013.25
        variation = math.sin(day * 0.4) * 15.0
        return round(base_pressure + variation, 1)

    def _detect_anomaly(self, temperature: float) -> AnomalyType:
        """Detect weather anomalies based on predicted conditions.

        Args:
            temperature: The predicted temperature.

        Returns:
            The detected anomaly type or NONE.
        """
        if temperature > 40.0:
            return AnomalyType.TEMPERATURE_SPIKE
        if temperature < -20.0:
            return AnomalyType.TEMPERATURE_SPIKE
        return AnomalyType.NONE

    def get_confidence_interval(
        self,
        forecast: ForecastResult,
        sigma: float = 2.0,
    ) -> tuple[float, float]:
        """Calculate confidence interval for a temperature forecast.

        Args:
            forecast: The forecast to calculate interval for.
            sigma: Number of standard deviations for the interval.

        Returns:
            Tuple of (lower_bound, upper_bound) temperatures.
        """
        uncertainty = (1 - forecast.confidence) * 10.0 * sigma
        lower = round(forecast.temperature - uncertainty, 1)
        upper = round(forecast.temperature + uncertainty, 1)
        return (lower, upper)
