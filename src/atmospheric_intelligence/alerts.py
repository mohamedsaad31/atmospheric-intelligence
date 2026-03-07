"""Natural language processing alert system for weather condition triggers."""

import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional, Callable
import uuid


class AlertPriority(Enum):
    """Alert priority levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AlertStatus(Enum):
    """Alert status states."""
    ACTIVE = "active"
    TRIGGERED = "triggered"
    SNOOZED = "snoozed"
    DISABLED = "disabled"


@dataclass
class WeatherCondition:
    """Represents a parsed weather condition from natural language."""
    parameter: str
    operator: str
    value: float
    unit: Optional[str] = None
    
    def evaluate(self, current_value: float) -> bool:
        """Evaluate if the condition is met."""
        operators = {
            ">": lambda a, b: a > b,
            ">=": lambda a, b: a >= b,
            "<": lambda a, b: a < b,
            "<=": lambda a, b: a <= b,
            "==": lambda a, b: abs(a - b) < 0.01,
            "!=": lambda a, b: abs(a - b) >= 0.01,
        }
        op_func = operators.get(self.operator)
        if op_func:
            return op_func(current_value, self.value)
        return False


@dataclass
class Alert:
    """Weather alert configuration."""
    id: str
    name: str
    natural_query: str
    conditions: list[WeatherCondition]
    priority: AlertPriority = AlertPriority.MEDIUM
    status: AlertStatus = AlertStatus.ACTIVE
    created_at: datetime = field(default_factory=datetime.now)
    last_triggered: Optional[datetime] = None
    cooldown_minutes: int = 60
    notification_channels: list[str] = field(default_factory=list)
    
    def can_trigger(self) -> bool:
        """Check if alert can be triggered based on cooldown."""
        if self.status != AlertStatus.ACTIVE:
            return False
        if self.last_triggered is None:
            return True
        elapsed = (datetime.now() - self.last_triggered).total_seconds() / 60
        return elapsed >= self.cooldown_minutes


class NaturalLanguageParser:
    """Parse natural language weather queries into structured conditions."""
    
    PARAMETER_PATTERNS = {
        "temperature": [r"temp(?:erature)?", r"degrees?"],
        "humidity": [r"humid(?:ity)?", r"moisture"],
        "wind_speed": [r"wind(?:\s+speed)?", r"gusts?"],
        "precipitation": [r"rain", r"precip(?:itation)?", r"rainfall"],
        "pressure": [r"pressure", r"barometer"],
        "uv_index": [r"uv(?:\s+index)?", r"ultraviolet"],
        "visibility": [r"visibility", r"visible"],
        "cloud_cover": [r"cloud(?:s|\s+cover)?", r"overcast"],
    }
    
    OPERATOR_PATTERNS = {
        ">=": [r"at least", r"minimum", r"no less than", r">="],
        "<=": [r"at most", r"maximum", r"no more than", r"<="],
        ">": [r"(?:more|greater|higher|above|over|exceeds?)\s+(?:than)?", r">"],
        "<": [r"(?:less|lower|below|under)\s+(?:than)?", r"<"],
        "==": [r"exactly", r"equals?", r"is", r"=="],
        "!=": [r"not", r"isn't", r"!="],
    }
    
    UNIT_CONVERSIONS = {
        "fahrenheit": ("temperature", lambda x: (x - 32) * 5 / 9),
        "celsius": ("temperature", lambda x: x),
        "mph": ("wind_speed", lambda x: x * 1.60934),
        "kph": ("wind_speed", lambda x: x),
        "kmh": ("wind_speed", lambda x: x),
        "inches": ("precipitation", lambda x: x * 25.4),
        "mm": ("precipitation", lambda x: x),
        "percent": ("humidity", lambda x: x),
        "%": ("humidity", lambda x: x),
    }
    
    def parse(self, query: str) -> list[WeatherCondition]:
        """Parse natural language query into weather conditions."""
        query = query.lower().strip()
        conditions = []
        
        # Split on 'and' or 'or' for multiple conditions
        parts = re.split(r"\s+(?:and|or|,)\s+", query)
        
        for part in parts:
            condition = self._parse_single_condition(part)
            if condition:
                conditions.append(condition)
        
        return conditions
    
    def _parse_single_condition(self, text: str) -> Optional[WeatherCondition]:
        """Parse a single condition from text."""
        parameter = self._extract_parameter(text)
        if not parameter:
            return None
        
        operator = self._extract_operator(text)
        value, unit = self._extract_value_and_unit(text)
        
        if value is None:
            return None
        
        # Apply unit conversion if needed
        if unit and unit in self.UNIT_CONVERSIONS:
            param_type, converter = self.UNIT_CONVERSIONS[unit]
            value = converter(value)
        
        return WeatherCondition(
            parameter=parameter,
            operator=operator,
            value=value,
            unit=unit
        )
    
    def _extract_parameter(self, text: str) -> Optional[str]:
        """Extract weather parameter from text."""
        for param, patterns in self.PARAMETER_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, text, re.IGNORECASE):
                    return param
        return None
    
    def _extract_operator(self, text: str) -> str:
        """Extract comparison operator from text."""
        for op, patterns in self.OPERATOR_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, text, re.IGNORECASE):
                    return op
        return ">="  # Default to 'at least'
    
    def _extract_value_and_unit(self, text: str) -> tuple[Optional[float], Optional[str]]:
        """Extract numeric value and unit from text."""
        # Pattern to match numbers (including decimals) followed by optional unit
        pattern = r"(-?\d+\.?\d*)\s*(fahrenheit|celsius|mph|kph|kmh|inches|mm|percent|%|°[fc])?"
        match = re.search(pattern, text, re.IGNORECASE)
        
        if match:
            value = float(match.group(1))
            unit = match.group(2).lower() if match.group(2) else None
            
            # Normalize unit names
            if unit == "°f":
                unit = "fahrenheit"
            elif unit == "°c":
                unit = "celsius"
            
            return value, unit
        
        return None, None


class AlertManager:
    """Manages weather alerts and their evaluation."""
    
    def __init__(self):
        self.alerts: dict[str, Alert] = {}
        self.parser = NaturalLanguageParser()
        self._notification_handlers: dict[str, Callable] = {}
    
    def create_alert(
        self,
        name: str,
        natural_query: str,
        priority: AlertPriority = AlertPriority.MEDIUM,
        cooldown_minutes: int = 60,
        notification_channels: Optional[list[str]] = None
    ) -> Alert:
        """Create a new alert from natural language query."""
        conditions = self.parser.parse(natural_query)
        
        if not conditions:
            raise ValueError(f"Could not parse any conditions from: {natural_query}")
        
        alert = Alert(
            id=str(uuid.uuid4()),
            name=name,
            natural_query=natural_query,
            conditions=conditions,
            priority=priority,
            cooldown_minutes=cooldown_minutes,
            notification_channels=notification_channels or ["default"]
        )
        
        self.alerts[alert.id] = alert
        return alert
    
    def evaluate_alerts(self, current_conditions: dict[str, float]) -> list[Alert]:
        """Evaluate all active alerts against current conditions."""
        triggered = []
        
        for alert in self.alerts.values():
            if not alert.can_trigger():
                continue
            
            all_conditions_met = True
            for condition in alert.conditions:
                if condition.parameter not in current_conditions:
                    all_conditions_met = False
                    break
                
                current_value = current_conditions[condition.parameter]
                if not condition.evaluate(current_value):
                    all_conditions_met = False
                    break
            
            if all_conditions_met:
                alert.last_triggered = datetime.now()
                alert.status = AlertStatus.TRIGGERED
                triggered.append(alert)
                self._send_notifications(alert, current_conditions)
        
        return triggered
    
    def register_notification_handler(
        self,
        channel: str,
        handler: Callable[[Alert, dict], None]
    ) -> None:
        """Register a notification handler for a channel."""
        self._notification_handlers[channel] = handler
    
    def _send_notifications(self, alert: Alert, conditions: dict[str, float]) -> None:
        """Send notifications for triggered alert."""
        for channel in alert.notification_channels:
            if channel in self._notification_handlers:
                self._notification_handlers[channel](alert, conditions)
    
    def get_alert(self, alert_id: str) -> Optional[Alert]:
        """Get alert by ID."""
        return self.alerts.get(alert_id)
    
    def delete_alert(self, alert_id: str) -> bool:
        """Delete an alert."""
        if alert_id in self.alerts:
            del self.alerts[alert_id]
            return True
        return False
    
    def snooze_alert(self, alert_id: str, minutes: int = 60) -> bool:
        """Snooze an alert for specified minutes."""
        alert = self.alerts.get(alert_id)
        if alert:
            alert.status = AlertStatus.SNOOZED
            alert.last_triggered = datetime.now()
            alert.cooldown_minutes = minutes
            return True
        return False
    
    def list_alerts(
        self,
        status: Optional[AlertStatus] = None,
        priority: Optional[AlertPriority] = None
    ) -> list[Alert]:
        """List alerts with optional filtering."""
        alerts = list(self.alerts.values())
        
        if status:
            alerts = [a for a in alerts if a.status == status]
        if priority:
            alerts = [a for a in alerts if a.priority == priority]
        
        return sorted(alerts, key=lambda a: a.created_at, reverse=True)
