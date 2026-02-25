"""
ML-powered hyperlocal forecast engine with confidence intervals and anomaly detection.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Optional, Tuple
import numpy as np
from pydantic import BaseModel, Field


class ForecastPoint(BaseModel):
    """Single forecast data point with confidence metrics."""
    
    timestamp: datetime
    temperature: float = Field(..., description="Temperature in Fahrenheit")
    humidity: float = Field(..., ge=0, le=100, description="Relative humidity %")
    precipitation_probability: float = Field(..., ge=0, le=1)
    wind_speed: float = Field(..., ge=0, description="Wind speed in mph")
    wind_direction: int = Field(..., ge=0, lt=360, description="Wind direction in degrees")
    confidence: float = Field(..., ge=0, le=1, description="Prediction confidence")
    is_anomaly: bool = Field(default=False, description="Flagged as anomalous")
    anomaly_score: Optional[float] = Field(default=None, description="Anomaly severity")


class ForecastEngine:
    """
    ML-powered forecast engine for hyperlocal weather predictions.
    
    Combines ensemble models with historical data analysis to generate
    14-day forecasts with confidence intervals and anomaly detection.
    """
    
    SUPPORTED_MODELS = ["ensemble", "lstm", "transformer", "gradient_boost"]
    
    def __init__(
        self,
        model: str = "ensemble",
        confidence_threshold: float = 0.75,
        anomaly_sensitivity: float = 0.95
    ):
        """
        Initialize the forecast engine.
        
        Args:
            model: Model type to use for predictions
            confidence_threshold: Minimum confidence for high-confidence predictions
            anomaly_sensitivity: Sensitivity for anomaly detection (0-1)
        """
        if model not in self.SUPPORTED_MODELS:
            raise ValueError(f"Model must be one of {self.SUPPORTED_MODELS}")
        
        self.model_type = model
        self.confidence_threshold = confidence_threshold
        self.anomaly_sensitivity = anomaly_sensitivity
        self._model = None
        self._historical_stats = None
    
    def predict(
        self,
        lat: float,
        lon: float,
        days: int = 14,
        include_hourly: bool = False
    ) -> List[ForecastPoint]:
        """
        Generate weather forecast for specified location.
        
        Args:
            lat: Latitude (-90 to 90)
            lon: Longitude (-180 to 180)
            days: Number of days to forecast (1-14)
            include_hourly: Include hourly breakdowns
            
        Returns:
            List of ForecastPoint objects for each forecast period
        """
        if not -90 <= lat <= 90:
            raise ValueError("Latitude must be between -90 and 90")
        if not -180 <= lon <= 180:
            raise ValueError("Longitude must be between -180 and 180")
        if not 1 <= days <= 14:
            raise ValueError("Days must be between 1 and 14")
        
        forecasts = []
        base_time = datetime.utcnow().replace(hour=12, minute=0, second=0, microsecond=0)
        
        for day in range(days):
            forecast_time = base_time + timedelta(days=day)
            
            # Generate prediction with confidence decay over time
            confidence = self._calculate_confidence(day)
            prediction = self._generate_prediction(lat, lon, forecast_time)
            anomaly_detected, anomaly_score = self._detect_anomaly(prediction)
            
            forecast = ForecastPoint(
                timestamp=forecast_time,
                temperature=prediction["temperature"],
                humidity=prediction["humidity"],
                precipitation_probability=prediction["precip_prob"],
                wind_speed=prediction["wind_speed"],
                wind_direction=prediction["wind_dir"],
                confidence=confidence,
                is_anomaly=anomaly_detected,
                anomaly_score=anomaly_score if anomaly_detected else None
            )
            forecasts.append(forecast)
        
        return forecasts
    
    def _calculate_confidence(self, days_ahead: int) -> float:
        """Calculate prediction confidence with temporal decay."""
        # Confidence decays exponentially with forecast horizon
        base_confidence = 0.95
        decay_rate = 0.08
        confidence = base_confidence * np.exp(-decay_rate * days_ahead)
        return round(max(0.3, confidence), 3)
    
    def _generate_prediction(self, lat: float, lon: float, timestamp: datetime) -> dict:
        """
        Generate raw prediction values.
        
        In production, this would invoke the trained ML model.
        Currently returns placeholder values for structure demonstration.
        """
        # Placeholder - would be replaced with actual model inference
        np.random.seed(int(lat * 1000 + lon * 100 + timestamp.day))
        
        return {
            "temperature": round(70 + np.random.normal(0, 15), 1),
            "humidity": round(np.clip(60 + np.random.normal(0, 20), 0, 100), 1),
            "precip_prob": round(np.clip(np.random.beta(2, 5), 0, 1), 2),
            "wind_speed": round(max(0, 10 + np.random.normal(0, 8)), 1),
            "wind_dir": int(np.random.uniform(0, 360))
        }
    
    def _detect_anomaly(self, prediction: dict) -> Tuple[bool, Optional[float]]:
        """
        Detect anomalous weather patterns using statistical analysis.
        
        Returns:
            Tuple of (is_anomaly, anomaly_score)
        """
        # Simplified anomaly detection - would use isolation forest in production
        temp_zscore = abs(prediction["temperature"] - 70) / 15
        
        if temp_zscore > 2.5:
            return True, round(min(temp_zscore / 3, 1.0), 2)
        return False, None
    
    def get_confidence_interval(
        self,
        forecast: ForecastPoint,
        metric: str = "temperature",
        level: float = 0.95
    ) -> Tuple[float, float]:
        """
        Calculate confidence interval for a forecast metric.
        
        Args:
            forecast: The forecast point to analyze
            metric: Which metric to calculate interval for
            level: Confidence level (0-1)
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        value = getattr(forecast, metric)
        
        # Width increases with lower confidence
        z_score = 1.96 if level == 0.95 else 2.576  # 95% or 99%
        std_dev = (1 - forecast.confidence) * 10  # Uncertainty increases with time
        
        margin = z_score * std_dev
        return (round(value - margin, 1), round(value + margin, 1))
