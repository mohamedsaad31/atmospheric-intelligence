"""Atmospheric Intelligence - AI-powered weather analytics platform.

This package provides predictive modeling, climate pattern visualization,
and personalized microclimate monitoring capabilities.
"""

from atmospheric_intelligence.forecast import (
    ForecastEngine,
    ForecastResult,
    AnomalyType,
)
from atmospheric_intelligence.alerts import (
    AlertSystem,
    Alert,
    AlertPriority,
)

__version__ = "0.1.0"
__author__ = "Atmospheric Intelligence Team"
__all__ = [
    "ForecastEngine",
    "ForecastResult",
    "AnomalyType",
    "AlertSystem",
    "Alert",
    "AlertPriority",
]
