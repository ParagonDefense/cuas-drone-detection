"""Unit tests for MotionEvent and related types."""

import time

import pytest

from motion_event import MotionEvent, MotionState, SensorType


def make_event(**kwargs):
    defaults = dict(
        sensor_type=SensorType.PIR,
        sensor_id="pir_north",
        state=MotionState.TRIGGERED,
        confidence=0.8,
    )
    defaults.update(kwargs)
    return MotionEvent(**defaults)


class TestMotionState:
    def test_is_active_triggered(self):
        e = make_event(state=MotionState.TRIGGERED)
        assert e.is_active()

    def test_is_active_sustained(self):
        e = make_event(state=MotionState.SUSTAINED)
        assert e.is_active()

    def test_is_active_idle(self):
        e = make_event(state=MotionState.IDLE)
        assert not e.is_active()


class TestToDict:
    def test_keys(self):
        d = make_event().to_dict()
        assert set(d.keys()) == {
            "sensor_type",
            "sensor_id",
            "state",
            "confidence",
            "zone",
            "raw_value",
            "frequency_hz",
            "timestamp",
        }

    def test_values_serialized(self):
        d = make_event(
            sensor_type=SensorType.ACOUSTIC,
            state=MotionState.SUSTAINED,
            confidence=0.123456,
            raw_value=1.23456,
        ).to_dict()
        assert d["sensor_type"] == "acoustic"
        assert d["state"] == "sustained"
        assert d["confidence"] == 0.123  # rounded to 3dp
        assert d["raw_value"] == 1.2346  # rounded to 4dp

    def test_optional_fields_default_none(self):
        d = make_event().to_dict()
        assert d["zone"] is None
        assert d["frequency_hz"] is None

    def test_timestamp_recent(self):
        before = time.time()
        d = make_event().to_dict()
        assert before <= d["timestamp"] <= time.time()


class TestSensorTypes:
    @pytest.mark.parametrize("sensor_type", list(SensorType))
    def test_sensor_type_values(self, sensor_type):
        e = make_event(sensor_type=sensor_type)
        assert e.to_dict()["sensor_type"] == sensor_type.value
