"""
MotionHub — aggregates all motion sensors into a unified interface.

Responsibilities:
  1. Instantiate sensors from config
  2. Maintain per-zone activity state
  3. Wake-on-motion: gate camera/radar pipeline activation
  4. Produce per-zone AggregatedMotion for the fusion layer
  5. Independent alert channel for motion-only events
  6. Zone ↔ camera FOV mapping

Zone configuration example (config.yaml):
  motion:
    zones:
      north:
        camera_fov: [0, 90]       # azimuth range this zone maps to (degrees)
        pir:
          - id: pir_north
            pin: 17
        microwave:
          - id: mw_north
            pin: 27
            analog: false
        acoustic:
          - id: acoustic_0
            device_index: 0
            trigger_pin: 24
        seismic:
          - id: seismic_north
            pin: 22
            i2c_mode: false
"""
from __future__ import annotations
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable

from sensors.motion_event import MotionEvent, MotionState, SensorType
from sensors.motion.pir       import PIRSensor
from sensors.motion.microwave import MicrowaveSensor
from sensors.motion.acoustic  import AcousticSensor
from sensors.motion.seismic   import SeismicSensor


@dataclass
class ZoneActivity:
    """Aggregated motion confidence for a named coverage zone."""
    zone:            str
    active:          bool  = False
    confidence:      float = 0.0
    active_sensors:  List[str] = field(default_factory=list)
    camera_fov:      Optional[tuple] = None   # (az_min, az_max) degrees
    last_event_time: float = 0.0
    last_event_type: Optional[SensorType] = None

    def decay(self, decay_rate: float = 0.05):
        """Exponential confidence decay per pipeline tick."""
        self.confidence = max(0.0, self.confidence - decay_rate)
        if self.confidence == 0.0:
            self.active = False
            self.active_sensors.clear()


# Sensor-type confidence weights (sum contribution to zone confidence)
SENSOR_WEIGHTS = {
    SensorType.PIR:       0.65,
    SensorType.MICROWAVE: 0.75,
    SensorType.ACOUSTIC:  0.80,
    SensorType.SEISMIC:   0.55,
}


class MotionHub:
    """
    Central coordinator for all motion sensors.

    Usage:
        hub = MotionHub(cfg["motion"])
        hub.start()

        # In pipeline loop:
        if hub.any_active():
            ...run detection...
        zone_map = hub.get_zone_activity()
    """

    def __init__(self, cfg: dict):
        self._cfg   = cfg
        self._zones: Dict[str, ZoneActivity] = {}
        self._sensors: List = []
        self._lock  = threading.Lock()
        self._wake_callbacks: List[Callable[[ZoneActivity], None]] = []
        self._alert_callbacks: List[Callable[[MotionEvent], None]] = []
        self._decay_rate = cfg.get("confidence_decay_rate", 0.03)

        # Wake-on-motion: pipeline is "sleeping" until a sensor fires
        self._pipeline_active   = not cfg.get("wake_on_motion", True)
        self._wake_timeout      = cfg.get("wake_timeout_s", 10.0)
        self._wake_until        = 0.0

        self._decay_thread = threading.Thread(
            target=self._decay_loop, daemon=True
        )

    def start(self):
        """Instantiate all sensors from config and start the decay loop."""
        zones_cfg = self._cfg.get("zones", {})

        if not zones_cfg:
            print("[MOTION-HUB] No zones configured — using defaults (all sensors enabled)")
            self._build_default_zone()
        else:
            for zone_name, zone_cfg in zones_cfg.items():
                fov = zone_cfg.get("camera_fov", None)
                if fov:
                    fov = tuple(fov)
                self._zones[zone_name] = ZoneActivity(zone=zone_name, camera_fov=fov)
                self._build_zone_sensors(zone_name, zone_cfg)

        self._decay_thread.start()
        print(f"[MOTION-HUB] Started  zones={list(self._zones.keys())}  "
              f"sensors={len(self._sensors)}  wake_on_motion={self._cfg.get('wake_on_motion', True)}")

    def _build_default_zone(self):
        """Default single-zone setup when no YAML zones are configured."""
        zone = "default"
        self._zones[zone] = ZoneActivity(zone=zone)
        cfg = self._cfg

        for s_cfg in cfg.get("pir", [{"id": "pir_0", "pin": 17}]):
            self._add_pir(zone, s_cfg)
        for s_cfg in cfg.get("microwave", [{"id": "mw_0", "pin": 27}]):
            self._add_microwave(zone, s_cfg)
        for s_cfg in cfg.get("acoustic", [{"id": "acoustic_0"}]):
            self._add_acoustic(zone, s_cfg)
        for s_cfg in cfg.get("seismic", [{"id": "seismic_0", "pin": 22}]):
            self._add_seismic(zone, s_cfg)

    def _build_zone_sensors(self, zone: str, cfg: dict):
        for s_cfg in cfg.get("pir", []):
            self._add_pir(zone, s_cfg)
        for s_cfg in cfg.get("microwave", []):
            self._add_microwave(zone, s_cfg)
        for s_cfg in cfg.get("acoustic", []):
            self._add_acoustic(zone, s_cfg)
        for s_cfg in cfg.get("seismic", []):
            self._add_seismic(zone, s_cfg)

    # ── Sensor factory methods ────────────────────────────────────────────

    def _add_pir(self, zone: str, cfg: dict):
        s = PIRSensor(
            sensor_id=cfg.get("id", "pir"),
            data_pin=cfg.get("pin", 17),
            zone=zone,
            bouncetime=cfg.get("bouncetime", 500),
            on_event=lambda ev: self._handle_event(ev),
        )
        self._sensors.append(s)

    def _add_microwave(self, zone: str, cfg: dict):
        s = MicrowaveSensor(
            sensor_id=cfg.get("id", "mw"),
            data_pin=cfg.get("pin", 27),
            adc_channel=cfg.get("adc_channel", None),
            zone=zone,
            bouncetime=cfg.get("bouncetime", 200),
            on_event=lambda ev: self._handle_event(ev),
        )
        self._sensors.append(s)

    def _add_acoustic(self, zone: str, cfg: dict):
        s = AcousticSensor(
            sensor_id=cfg.get("id", "acoustic"),
            device_index=cfg.get("device_index", None),
            trigger_pin=cfg.get("trigger_pin", None),
            zone=zone,
            sensitivity=cfg.get("sensitivity", 2.5),
            on_event=lambda ev: self._handle_event(ev),
        )
        self._sensors.append(s)

    def _add_seismic(self, zone: str, cfg: dict):
        s = SeismicSensor(
            sensor_id=cfg.get("id", "seismic"),
            data_pin=cfg.get("pin", 22),
            i2c_mode=cfg.get("i2c_mode", False),
            i2c_addr=cfg.get("i2c_addr", 0x53),
            zone=zone,
            threshold_g=cfg.get("threshold_g", 0.02),
            on_event=lambda ev: self._handle_event(ev),
        )
        self._sensors.append(s)

    # ── Event handler ─────────────────────────────────────────────────────

    def _handle_event(self, ev: MotionEvent):
        if not ev.is_active():
            return

        weight  = SENSOR_WEIGHTS.get(ev.sensor_type, 0.5)
        contrib = ev.confidence * weight

        with self._lock:
            zone_name = ev.zone or "default"
            if zone_name not in self._zones:
                self._zones[zone_name] = ZoneActivity(zone=zone_name)
            za = self._zones[zone_name]
            za.active     = True
            za.confidence = min(1.0, za.confidence + contrib * 0.5)
            za.last_event_time = ev.timestamp
            za.last_event_type = ev.sensor_type
            if ev.sensor_id not in za.active_sensors:
                za.active_sensors.append(ev.sensor_id)

            # Wake pipeline
            was_sleeping = not self._pipeline_active
            self._wake_until = time.time() + self._wake_timeout
            self._pipeline_active = True

        if was_sleeping:
            print(f"[MOTION-HUB] WAKE — zone={zone_name}  sensor={ev.sensor_id}  "
                  f"type={ev.sensor_type.value}  conf={contrib:.2f}")
            for cb in self._wake_callbacks:
                cb(za)

        # Independent alert callbacks
        for cb in self._alert_callbacks:
            cb(ev)

    # ── Decay loop ────────────────────────────────────────────────────────

    def _decay_loop(self):
        while True:
            time.sleep(0.1)
            now = time.time()
            with self._lock:
                for za in self._zones.values():
                    za.decay(self._decay_rate * 0.1)

                # Auto-sleep pipeline after timeout
                if self._pipeline_active and now > self._wake_until:
                    if self._cfg.get("wake_on_motion", True):
                        self._pipeline_active = False
                        print("[MOTION-HUB] Pipeline sleeping (no motion)")

    # ── Public API ────────────────────────────────────────────────────────

    def any_active(self) -> bool:
        """Returns True if the pipeline should be running (wake-on-motion gate)."""
        if not self._cfg.get("wake_on_motion", True):
            return True
        with self._lock:
            return self._pipeline_active

    def get_zone_activity(self) -> Dict[str, ZoneActivity]:
        with self._lock:
            return dict(self._zones)

    def confidence_for_zone(self, zone: str) -> float:
        with self._lock:
            return self._zones.get(zone, ZoneActivity(zone=zone)).confidence

    def max_confidence(self) -> float:
        with self._lock:
            if not self._zones:
                return 0.0
            return max(za.confidence for za in self._zones.values())

    def active_camera_fovs(self) -> List[tuple]:
        """Returns list of (az_min, az_max) for all currently active zones with FOV mappings."""
        with self._lock:
            return [
                za.camera_fov
                for za in self._zones.values()
                if za.active and za.camera_fov is not None
            ]

    def on_wake(self, callback: Callable[[ZoneActivity], None]):
        """Register callback fired when pipeline wakes from sleep."""
        self._wake_callbacks.append(callback)

    def on_motion_alert(self, callback: Callable[[MotionEvent], None]):
        """Register callback for independent motion-only alerts."""
        self._alert_callbacks.append(callback)

    def release(self):
        for s in self._sensors:
            s.release()
