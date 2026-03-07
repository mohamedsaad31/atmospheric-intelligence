"""Tests for the alert system."""

import pytest
from atmospheric_intelligence.alerts import (
    AlertManager,
    AlertPriority,
    AlertStatus,
    NaturalLanguageParser,
    WeatherCondition,
)


class TestNaturalLanguageParser:
    """Tests for natural language parsing."""
    
    def setup_method(self):
        self.parser = NaturalLanguageParser()
    
    def test_parse_simple_temperature_condition(self):
        conditions = self.parser.parse("temperature above 30 celsius")
        assert len(conditions) == 1
        assert conditions[0].parameter == "temperature"
        assert conditions[0].operator == ">"
        assert conditions[0].value == 30.0
    
    def test_parse_fahrenheit_conversion(self):
        conditions = self.parser.parse("temp greater than 86 fahrenheit")
        assert len(conditions) == 1
        assert conditions[0].parameter == "temperature"
        # 86°F = 30°C
        assert abs(conditions[0].value - 30.0) < 0.1
    
    def test_parse_humidity_condition(self):
        conditions = self.parser.parse("humidity at least 80 percent")
        assert len(conditions) == 1
        assert conditions[0].parameter == "humidity"
        assert conditions[0].operator == ">="
        assert conditions[0].value == 80.0
    
    def test_parse_wind_speed(self):
        conditions = self.parser.parse("wind speed exceeds 50 kph")
        assert len(conditions) == 1
        assert conditions[0].parameter == "wind_speed"
        assert conditions[0].operator == ">"
        assert conditions[0].value == 50.0
    
    def test_parse_multiple_conditions(self):
        conditions = self.parser.parse(
            "temperature above 25 celsius and humidity over 70 percent"
        )
        assert len(conditions) == 2
        assert conditions[0].parameter == "temperature"
        assert conditions[1].parameter == "humidity"
    
    def test_parse_less_than_operator(self):
        conditions = self.parser.parse("visibility less than 5")
        assert len(conditions) == 1
        assert conditions[0].operator == "<"
        assert conditions[0].value == 5.0


class TestWeatherCondition:
    """Tests for weather condition evaluation."""
    
    def test_greater_than(self):
        condition = WeatherCondition("temperature", ">", 30.0)
        assert condition.evaluate(35.0) is True
        assert condition.evaluate(25.0) is False
        assert condition.evaluate(30.0) is False
    
    def test_less_than_or_equal(self):
        condition = WeatherCondition("humidity", "<=", 50.0)
        assert condition.evaluate(50.0) is True
        assert condition.evaluate(45.0) is True
        assert condition.evaluate(55.0) is False
    
    def test_equals(self):
        condition = WeatherCondition("pressure", "==", 1013.0)
        assert condition.evaluate(1013.0) is True
        assert condition.evaluate(1013.005) is True  # Within tolerance
        assert condition.evaluate(1015.0) is False


class TestAlertManager:
    """Tests for alert management."""
    
    def setup_method(self):
        self.manager = AlertManager()
    
    def test_create_alert(self):
        alert = self.manager.create_alert(
            name="Heat Warning",
            natural_query="temperature above 35 celsius",
            priority=AlertPriority.HIGH
        )
        assert alert.name == "Heat Warning"
        assert alert.priority == AlertPriority.HIGH
        assert len(alert.conditions) == 1
    
    def test_create_alert_invalid_query(self):
        with pytest.raises(ValueError):
            self.manager.create_alert(
                name="Invalid",
                natural_query="some random text without conditions"
            )
    
    def test_evaluate_alerts_triggers(self):
        self.manager.create_alert(
            name="High Temp",
            natural_query="temperature above 30 celsius"
        )
        
        current = {"temperature": 35.0, "humidity": 50.0}
        triggered = self.manager.evaluate_alerts(current)
        
        assert len(triggered) == 1
        assert triggered[0].name == "High Temp"
    
    def test_evaluate_alerts_no_trigger(self):
        self.manager.create_alert(
            name="High Temp",
            natural_query="temperature above 30 celsius"
        )
        
        current = {"temperature": 25.0, "humidity": 50.0}
        triggered = self.manager.evaluate_alerts(current)
        
        assert len(triggered) == 0
    
    def test_alert_cooldown(self):
        alert = self.manager.create_alert(
            name="Test Alert",
            natural_query="temperature above 30 celsius",
            cooldown_minutes=60
        )
        
        current = {"temperature": 35.0}
        
        # First trigger should work
        triggered = self.manager.evaluate_alerts(current)
        assert len(triggered) == 1
        
        # Second trigger should be blocked by cooldown
        triggered = self.manager.evaluate_alerts(current)
        assert len(triggered) == 0
    
    def test_delete_alert(self):
        alert = self.manager.create_alert(
            name="To Delete",
            natural_query="humidity above 80 percent"
        )
        
        assert self.manager.delete_alert(alert.id) is True
        assert self.manager.get_alert(alert.id) is None
    
    def test_snooze_alert(self):
        alert = self.manager.create_alert(
            name="Snooze Test",
            natural_query="wind speed above 20 kph"
        )
        
        assert self.manager.snooze_alert(alert.id, minutes=120) is True
        assert alert.status == AlertStatus.SNOOZED
    
    def test_list_alerts_filtered(self):
        self.manager.create_alert(
            name="High Priority",
            natural_query="temperature above 40 celsius",
            priority=AlertPriority.CRITICAL
        )
        self.manager.create_alert(
            name="Low Priority",
            natural_query="humidity above 60 percent",
            priority=AlertPriority.LOW
        )
        
        critical_alerts = self.manager.list_alerts(priority=AlertPriority.CRITICAL)
        assert len(critical_alerts) == 1
        assert critical_alerts[0].name == "High Priority"
