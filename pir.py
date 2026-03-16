"""
PIR (Passive Infrared) sensor driver.

Hardware: HC-SR501, AM312, D-SUN, or any digital PIR that outputs
a HIGH pulse on the GPIO data pin when motion is detected.

Wiring (BCM pin numbers, configurable):
    VCC  → 5V (HC-SR501) or 3.3V (AM312)
    GND  → GND
    OUT  → GPIO data_pin  (default: GPIO 17)

Sensitivity & timing are set via the onboard potentiometers on most modules.
"""
from __future__ import annotations
import threading
import time
from typing import Callable, Optional, List

from sensors.gpio_manager import GPIO, SIM_MODE
from sensors.motion_event import MotionEvent, MotionState, SensorType


class PIRSensor:
    """
    Digital PIR sensor.  Fires a MotionEvent callback on RISING and FALLING
    edges. Maintains a debounce window to suppress re-trigger noise.

    Args:
        sensor_id:   Unique name, e.g. "pir_north"
        data_pin:    BCM GPIO pin number connected to PIR OUT
        zone:        Coverage zone name (e.g. "north_perimeter")
        bouncetime:  Debounce in ms (default 500 — PIR modules are noisy)
        on_event:    Callback(MotionEvent) fired on state change
    """

    def __init__(
        self,
        sensor_id:  str = "pir_0",
        data_pin:   int = 17,
        zone:       Optional[str] = None,
        bouncetime: int = 500,
        on_event:   Optional[Callable[[MotionEvent], None]] = None,
    ):
        self.sensor_id  = sensor_id
        self.data_pin   = data_pin
        self.zone       = zone
        self.bouncetime = bouncetime
        self.on_event   = on_event

        self._state     = MotionState.IDLE
        self._last_seen = 0.0
        self._lock      = threading.Lock()
        self._event_history: List[MotionEvent] = []
        self._active_since: Optional[float] = None

        # Tell simulator this is a PIR-profile pin
        if SIM_MODE:
            GPIO.sim_profile(data_pin, "pir")

        GPIO.setup(data_pin, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)
        GPIO.add_event_detect(
            data_pin,
            GPIO.BOTH,
            callback=self._gpio_callback,
            bouncetime=bouncetime,
        )
        print(f"[PIR] '{sensor_id}' ready on GPIO{data_pin}  zone={zone}  sim={SIM_MODE}")

    def _gpio_callback(self, pin: int):
        val = GPIO.input(pin)
        now = time.time()

        with self._lock:
            if val == GPIO.HIGH:
                if self._state == MotionState.IDLE:
                    self._state = MotionState.TRIGGERED
                    self._active_since = now
                else:
                    self._state = MotionState.SUSTAINED
                conf = self._confidence()
            else:
                self._state = MotionState.IDLE
                self._active_since = None
                conf = 0.0

            event = MotionEvent(
                sensor_type=SensorType.PIR,
                sensor_id=self.sensor_id,
                state=self._state,
                confidence=conf,
                zone=self.zone,
                raw_value=float(val),
            )
            self._event_history.append(event)
            if len(self._event_history) > 200:
                self._event_history = self._event_history[-100:]

        if self.on_event:
            self.on_event(event)

    def _confidence(self) -> float:
        """
        Confidence rises the longer the motion is sustained.
        0.6 on first trigger, up to 0.95 after 3 seconds continuous.
        """
        if self._active_since is None:
            return 0.6
        duration = time.time() - self._active_since
        return min(0.95, 0.6 + duration * 0.1)

    @property
    def state(self) -> MotionState:
        with self._lock:
            return self._state

    @property
    def is_triggered(self) -> bool:
        return self.state != MotionState.IDLE

    def latest_event(self) -> Optional[MotionEvent]:
        with self._lock:
            return self._event_history[-1] if self._event_history else None

    def release(self):
        GPIO.remove_event_detect(self.data_pin)
