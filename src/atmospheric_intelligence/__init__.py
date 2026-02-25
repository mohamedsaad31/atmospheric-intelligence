"""
Atmospheric Intelligence - AI-powered weather analytics platform.

This package provides tools for hyperlocal weather forecasting,
climate pattern analysis, and IoT sensor integration.
"""

from atmospheric_intelligence.forecast import ForecastEngine
from atmospheric_intelligence.climate import ClimateAnalyzer
from atmospheric_intelligence.sensors import SensorHub
from atmospheric_intelligence.alerts import AlertSystem

__version__ = "0.1.0"
__all__ = [
    "ForecastEngine",
    "ClimateAnalyzer", 
    "SensorHub",
    "AlertSystem",
]
