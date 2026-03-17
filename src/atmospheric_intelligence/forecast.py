"""ML-powered hyperlocal forecast engine with confidence intervals."""

import numpy as np
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Optional, Tuple
from enum import Enum


class WeatherCondition(Enum):
    CLEAR = "clear"
    PARTLY_CLOUDY = "partly_cloudy"
    CLOUDY = "cloudy"
    RAIN = "rain"
    HEAVY_RAIN = "heavy_rain"
    SNOW = "snow"
    THUNDERSTORM = "thunderstorm"
    FOG = "fog"


@dataclass
class ConfidenceInterval:
    """Represents a confidence interval for a forecast value."""
    lower: float
    upper: float
    confidence_level: float = 0.95
    
    def __post_init__(self):
        # Fix: Ensure bounds are valid and properly ordered
        if self.lower > self.upper:
            self.lower, self.upper = self.upper, self.lower
        # Fix: Clamp confidence level to valid range
        self.confidence_level = max(0.0, min(1.0, self.confidence_level))
    
    @property
    def width(self) -> float:
        return self.upper - self.lower
    
    @property
    def midpoint(self) -> float:
        return (self.lower + self.upper) / 2


@dataclass
class ForecastPoint:
    """A single point in a weather forecast."""
    timestamp: datetime
    temperature: float
    temperature_ci: ConfidenceInterval
    humidity: float
    humidity_ci: ConfidenceInterval
    precipitation_probability: float
    condition: WeatherCondition
    wind_speed: float
    wind_direction: float
    is_anomaly: bool = False
    anomaly_score: float = 0.0


class HyperlocalForecastEngine:
    """14-day hyperlocal forecast engine with ML predictions."""
    
    # Fix: Define reasonable bounds for weather parameters
    TEMP_MIN = -100.0  # Celsius
    TEMP_MAX = 60.0    # Celsius
    HUMIDITY_MIN = 0.0
    HUMIDITY_MAX = 100.0
    WIND_SPEED_MAX = 500.0  # km/h (accounting for extreme events)
    
    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path
        self.model = None
        self.anomaly_threshold = 2.5  # Standard deviations
        self._historical_data: List[dict] = []
    
    def load_model(self) -> bool:
        """Load the ML model from disk."""
        if self.model_path is None:
            return False
        # Model loading implementation
        return True
    
    def _clamp_value(self, value: float, min_val: float, max_val: float) -> float:
        """Clamp a value to specified bounds."""
        return max(min_val, min(max_val, value))
    
    def _calculate_confidence_interval(
        self,
        mean: float,
        std: float,
        confidence: float = 0.95,
        min_bound: Optional[float] = None,
        max_bound: Optional[float] = None
    ) -> ConfidenceInterval:
        """Calculate confidence interval with proper bounds checking."""
        # Fix: Handle edge cases that caused overflow
        if std < 0:
            std = abs(std)
        if std == 0:
            std = 0.1  # Minimum uncertainty
        
        # Fix: Prevent overflow with very large std values
        std = min(std, 1000.0)
        
        # Z-score for confidence level (approximation)
        z_scores = {
            0.90: 1.645,
            0.95: 1.96,
            0.99: 2.576
        }
        z = z_scores.get(confidence, 1.96)
        
        margin = z * std
        lower = mean - margin
        upper = mean + margin
        
        # Fix: Apply bounds if specified
        if min_bound is not None:
            lower = max(lower, min_bound)
        if max_bound is not None:
            upper = min(upper, max_bound)
        
        return ConfidenceInterval(lower=lower, upper=upper, confidence_level=confidence)
    
    def _detect_anomaly(self, value: float, historical_mean: float, historical_std: float) -> Tuple[bool, float]:
        """Detect if a value is anomalous based on historical data."""
        if historical_std == 0:
            return False, 0.0
        
        z_score = abs(value - historical_mean) / historical_std
        is_anomaly = z_score > self.anomaly_threshold
        return is_anomaly, z_score
    
    def generate_forecast(
        self,
        latitude: float,
        longitude: float,
        days: int = 14
    ) -> List[ForecastPoint]:
        """Generate hyperlocal forecast for specified location."""
        if not -90 <= latitude <= 90:
            raise ValueError(f"Invalid latitude: {latitude}")
        if not -180 <= longitude <= 180:
            raise ValueError(f"Invalid longitude: {longitude}")
        
        days = max(1, min(days, 14))  # Clamp to valid range
        
        forecast_points = []
        base_time = datetime.utcnow().replace(minute=0, second=0, microsecond=0)
        
        # Simulated forecast generation (would use ML model in production)
        for hour in range(days * 24):
            timestamp = base_time + timedelta(hours=hour)
            
            # Simulated values with increasing uncertainty over time
            uncertainty_factor = 1 + (hour / 24) * 0.5
            
            temp_mean = 20 + 5 * np.sin(hour * np.pi / 12)  # Daily cycle
            temp_std = 2.0 * uncertainty_factor
            
            # Fix: Apply bounds checking to temperature
            temp_mean = self._clamp_value(temp_mean, self.TEMP_MIN, self.TEMP_MAX)
            
            humidity_mean = 60 + 10 * np.cos(hour * np.pi / 12)
            humidity_std = 5.0 * uncertainty_factor
            
            # Fix: Apply bounds checking to humidity
            humidity_mean = self._clamp_value(humidity_mean, self.HUMIDITY_MIN, self.HUMIDITY_MAX)
            
            # Anomaly detection
            is_anomaly, anomaly_score = self._detect_anomaly(temp_mean, 18.0, 8.0)
            
            point = ForecastPoint(
                timestamp=timestamp,
                temperature=temp_mean,
                temperature_ci=self._calculate_confidence_interval(
                    temp_mean, temp_std, 
                    min_bound=self.TEMP_MIN, 
                    max_bound=self.TEMP_MAX
                ),
                humidity=humidity_mean,
                humidity_ci=self._calculate_confidence_interval(
                    humidity_mean, humidity_std,
                    min_bound=self.HUMIDITY_MIN,
                    max_bound=self.HUMIDITY_MAX
                ),
                precipitation_probability=max(0, min(1, 0.3 + 0.1 * np.sin(hour))),
                condition=WeatherCondition.PARTLY_CLOUDY,
                wind_speed=self._clamp_value(15 + 5 * np.random.randn(), 0, self.WIND_SPEED_MAX),
                wind_direction=(180 + hour * 2) % 360,
                is_anomaly=is_anomaly,
                anomaly_score=anomaly_score
            )
            forecast_points.append(point)
        
        return forecast_points
    
    def get_forecast_summary(self, forecast: List[ForecastPoint]) -> dict:
        """Generate summary statistics for a forecast."""
        if not forecast:
            return {}
        
        temps = [p.temperature for p in forecast]
        
        return {
            "period_start": forecast[0].timestamp.isoformat(),
            "period_end": forecast[-1].timestamp.isoformat(),
            "temperature_min": min(temps),
            "temperature_max": max(temps),
            "temperature_avg": sum(temps) / len(temps),
            "anomaly_count": sum(1 for p in forecast if p.is_anomaly),
            "total_points": len(forecast)
        }
