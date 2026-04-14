"""Natural language processing alert system for weather conditions.

This module provides a customizable alert system that uses NLP to parse
user-defined weather condition triggers and generate appropriate alerts.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional, Callable


class AlertPriority(Enum):
    """Priority levels for weather alerts."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    def __lt__(self, other: AlertPriority) -> bool:
        """Compare priority levels for sorting."""
        priority_order = [self.LOW, self.MEDIUM, self.HIGH, self.CRITICAL]
        return priority_order.index(self) < priority_order.index(other)


@dataclass
class Alert:
    """Represents a weather alert with associated metadata.

    Attributes:
        id: Unique identifier for the alert.
        condition: The weather condition that triggered the alert.
        message: Human-readable alert message.
        priority: Priority level of the alert.
        created_at: Timestamp when the alert was created.
        acknowledged: Whether the alert has been acknowledged.
        location: Optional location identifier for the alert.
    """

    condition: str
    message: str
    priority: AlertPriority = AlertPriority.MEDIUM
    created_at: datetime = field(default_factory=datetime.now)
    acknowledged: bool = False
    location: Optional[str] = None
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    def acknowledge(self) -> None:
        """Mark the alert as acknowledged."""
        self.acknowledged = True

    def to_dict(self) -> dict:
        """Convert alert to dictionary representation.

        Returns:
            Dictionary containing all alert fields.
        """
        return {
            "id": self.id,
            "condition": self.condition,
            "message": self.message,
            "priority": self.priority.value,
            "created_at": self.created_at.isoformat(),
            "acknowledged": self.acknowledged,
            "location": self.location,
        }


@dataclass
class AlertRule:
    """Defines a rule for generating alerts based on conditions."""

    name: str
    pattern: str
    priority: AlertPriority
    message_template: str
    enabled: bool = True


class AlertSystem:
    """NLP-powered alert system for weather condition monitoring.

    Parses natural language queries to create weather condition triggers
    and generates alerts when conditions are met.

    Attributes:
        rules: List of active alert rules.
        alerts: List of generated alerts.
        callbacks: Functions to call when alerts are triggered.
    """

    # NLP patterns for condition parsing
    CONDITION_PATTERNS: dict[str, re.Pattern] = {
        "temperature_above": re.compile(
            r"temp(?:erature)?\s*(?:above|>|greater than)\s*(\d+)",
            re.IGNORECASE,
        ),
        "temperature_below": re.compile(
            r"temp(?:erature)?\s*(?:below|<|less than)\s*(\d+)",
            re.IGNORECASE,
        ),
        "rain": re.compile(
            r"\b(rain|raining|precipitation|shower)\b",
            re.IGNORECASE,
        ),
        "wind_speed": re.compile(
            r"wind\s*(?:speed)?\s*(?:above|>|exceeds?)\s*(\d+)",
            re.IGNORECASE,
        ),
        "humidity": re.compile(
            r"humidity\s*(?:above|>|greater than)\s*(\d+)",
            re.IGNORECASE,
        ),
    }

    def __init__(self) -> None:
        """Initialize the alert system with empty collections."""
        self.rules: list[AlertRule] = []
        self.alerts: list[Alert] = []
        self.callbacks: list[Callable[[Alert], None]] = []

    def parse_condition(self, natural_query: str) -> Optional[dict]:
        """Parse a natural language query into a structured condition.

        Supports queries like:
        - "temperature above 30"
        - "when it's raining"
        - "wind speed exceeds 50"
        - "humidity greater than 80"

        Args:
            natural_query: Natural language condition description.

        Returns:
            Dictionary with condition type and parameters, or None if
            the query couldn't be parsed.
        """
        query = natural_query.strip().lower()

        for condition_type, pattern in self.CONDITION_PATTERNS.items():
            match = pattern.search(query)
            if match:
                return self._build_condition(condition_type, match)

        return None

    def _build_condition(
        self,
        condition_type: str,
        match: re.Match,
    ) -> dict:
        """Build a condition dictionary from a regex match."""
        groups = match.groups()
        threshold = int(groups[0]) if groups and groups[0].isdigit() else None

        return {
            "type": condition_type,
            "threshold": threshold,
            "raw_match": match.group(0),
        }

    def create_alert(
        self,
        condition: str,
        priority: AlertPriority = AlertPriority.MEDIUM,
        location: Optional[str] = None,
    ) -> Alert:
        """Create and register a new alert.

        Args:
            condition: Description of the triggering condition.
            priority: Priority level for the alert.
            location: Optional location identifier.

        Returns:
            The newly created Alert object.
        """
        message = self._generate_message(condition, priority)
        alert = Alert(
            condition=condition,
            message=message,
            priority=priority,
            location=location,
        )
        self.alerts.append(alert)
        self._notify_callbacks(alert)
        return alert

    def _generate_message(self, condition: str, priority: AlertPriority) -> str:
        """Generate a human-readable alert message."""
        priority_prefix = {
            AlertPriority.LOW: "Notice",
            AlertPriority.MEDIUM: "Advisory",
            AlertPriority.HIGH: "Warning",
            AlertPriority.CRITICAL: "CRITICAL ALERT",
        }
        prefix = priority_prefix.get(priority, "Alert")
        return f"{prefix}: Weather condition detected - {condition}"

    def _notify_callbacks(self, alert: Alert) -> None:
        """Notify all registered callbacks about a new alert."""
        for callback in self.callbacks:
            try:
                callback(alert)
            except Exception:
                # Log error but don't break alert processing
                pass

    def register_callback(self, callback: Callable[[Alert], None]) -> None:
        """Register a callback function for new alerts.

        Args:
            callback: Function to call when an alert is created.
        """
        if callback not in self.callbacks:
            self.callbacks.append(callback)

    def get_active_alerts(
        self,
        priority: Optional[AlertPriority] = None,
    ) -> list[Alert]:
        """Get all unacknowledged alerts, optionally filtered by priority.

        Args:
            priority: Optional priority level to filter by.

        Returns:
            List of active (unacknowledged) alerts.
        """
        active = [a for a in self.alerts if not a.acknowledged]

        if priority is not None:
            active = [a for a in active if a.priority == priority]

        return sorted(active, key=lambda a: a.priority, reverse=True)

    def clear_acknowledged(self) -> int:
        """Remove all acknowledged alerts from the system.

        Returns:
            Number of alerts removed.
        """
        original_count = len(self.alerts)
        self.alerts = [a for a in self.alerts if not a.acknowledged]
        return original_count - len(self.alerts)
