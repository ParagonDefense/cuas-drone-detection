"""
Shared types for all motion sensors.

MotionEvent is the common output of every sensor type and is what
the MotionHub and fusion layer consume.
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class SensorType(str, Enum):
    PIR       = "pir"
    MICROWAVE = "microwave"
    ACOUSTIC  = "acoustic"
    SEISMIC   = "seismic"


class MotionState(str, Enum):
    IDLE      = "idle"
    TRIGGERED = "triggered"
    SUSTAINED = "sustained"   # still active after initial trigger


@dataclass
class MotionEvent:
    """Unified motion event emitted by all motion sensor types."""
    sensor_type:  SensorType
    sensor_id:    str           # e.g. "pir_north", "acoustic_0"
    state:        MotionState
    confidence:   float         # 0..1, sensor-specific quality metric
    zone:         Optional[str] = None   # assigned coverage zone
    raw_value:    float         = 0.0    # raw reading (dBFS, g, V, etc.)
    frequency_hz: Optional[float] = None  # acoustic: dominant frequency
    timestamp:    float = field(default_factory=time.time)

    def is_active(self) -> bool:
        return self.state != MotionState.IDLE

    def to_dict(self) -> dict:
        return {
            "sensor_type":  self.sensor_type.value,
            "sensor_id":    self.sensor_id,
            "state":        self.state.value,
            "confidence":   round(self.confidence, 3),
            "zone":         self.zone,
            "raw_value":    round(self.raw_value, 4),
            "frequency_hz": self.frequency_hz,
            "timestamp":    self.timestamp,
        }
