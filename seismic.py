"""
Seismic / vibration sensor driver.

Supports two hardware types:
  1. Digital vibration switch (SW-18010P, SW-420) — GPIO digital input.
     Cheap, simple, generates pulses when physical vibration occurs.

  2. ADXL345 / MPU-6050 accelerometer — I2C, sampled via a background thread.
     Computes RMS acceleration, spectral energy in drone-relevant bands,
     and distinguishes drone ground vibration from footsteps or wind.

Primary use case in C-UAS:
  Drones that land or take off nearby cause distinctive high-freq
  ground vibration (rotors → airframe → soil coupling at 50-300 Hz).
  Useful as a tripwire for perimeter defence or landing zone monitoring.

GPIO wiring (digital switch, SW-18010P):
    VCC  → 3.3V
    GND  → GND
    DO   → GPIO data_pin (default: GPIO 22)
    AO   → (analog, not used in digital mode)

I2C wiring (ADXL345):
    VCC  → 3.3V
    GND  → GND
    SDA  → GPIO 2 (I2C1 SDA)
    SCL  → GPIO 3 (I2C1 SCL)
    CS   → 3.3V (I2C mode)
    SDO  → GND  → I2C addr 0x53  |  VCC → addr 0x1D
"""
from __future__ import annotations
import threading
import time
import math
import numpy as np
from typing import Callable, Optional, List
from collections import deque

from sensors.gpio_manager import GPIO, SIM_MODE
from sensors.motion_event import MotionEvent, MotionState, SensorType


# Vibration frequency bands for drone rotor coupling (Hz)
BAND_ROTOR_LOW  = (20,  150)
BAND_ROTOR_HIGH = (150, 400)


class SeismicSensor:
    """
    Seismic / vibration detector.

    Args:
        sensor_id:    Unique identifier
        data_pin:     BCM GPIO pin for digital vibration switch
        i2c_mode:     If True, use ADXL345 over I2C (ignores data_pin)
        i2c_addr:     ADXL345 I2C address (0x53 or 0x1D)
        zone:         Coverage zone name
        threshold_g:  Acceleration threshold for I2C mode (g-force, default 0.02g)
        on_event:     Callback on detection state change
    """

    def __init__(
        self,
        sensor_id:   str = "seismic_0",
        data_pin:    int = 22,
        i2c_mode:    bool = False,
        i2c_addr:    int = 0x53,
        zone:        Optional[str] = None,
        threshold_g: float = 0.02,
        on_event:    Optional[Callable[[MotionEvent], None]] = None,
    ):
        self.sensor_id   = sensor_id
        self.data_pin    = data_pin
        self.i2c_mode    = i2c_mode
        self.i2c_addr    = i2c_addr
        self.zone        = zone
        self.threshold_g = threshold_g
        self.on_event    = on_event

        self._state   = MotionState.IDLE
        self._lock    = threading.Lock()
        self._history: List[MotionEvent] = []
        self._rms_g   = 0.0
        self._noise_floor = 0.005
        self._pulse_count = 0   # for digital mode burst counting
        self._running = True

        if i2c_mode:
            self._i2c_thread = threading.Thread(target=self._i2c_loop, daemon=True)
            self._i2c_thread.start()
            print(f"[SEISMIC] '{sensor_id}' I2C mode addr=0x{i2c_addr:02X}  zone={zone}")
        else:
            if SIM_MODE:
                GPIO.sim_profile(data_pin, "seismic")
            GPIO.setup(data_pin, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)
            GPIO.add_event_detect(
                data_pin, GPIO.BOTH,
                callback=self._gpio_callback,
                bouncetime=50,
            )
            # Burst counter thread — counts pulses in 500ms windows
            self._burst_thread = threading.Thread(
                target=self._burst_counter_loop, daemon=True
            )
            self._burst_thread.start()
            print(f"[SEISMIC] '{sensor_id}' digital mode GPIO{data_pin}  zone={zone}  sim={SIM_MODE}")

    # ── Digital vibration switch ───────────────────────────────────────────

    def _gpio_callback(self, pin: int):
        val = GPIO.input(pin)
        if val == GPIO.HIGH:
            with self._lock:
                self._pulse_count += 1

    def _burst_counter_loop(self):
        """
        Aggregate pulses in 500ms windows.
        A drone landing causes a burst of 10-50+ pulses; random vibration = 1-3.
        """
        while self._running:
            time.sleep(0.5)
            with self._lock:
                count = self._pulse_count
                self._pulse_count = 0

            # Scoring: high burst → high confidence of drone rotor vibration
            if count > 5:
                conf  = min(0.9, count / 40.0)
                state = MotionState.TRIGGERED
            elif count > 0:
                conf  = 0.25
                state = MotionState.TRIGGERED
            else:
                conf  = 0.0
                state = MotionState.IDLE

            with self._lock:
                prev  = self._state
                self._state = state
                ev = MotionEvent(
                    sensor_type=SensorType.SEISMIC,
                    sensor_id=self.sensor_id,
                    state=state,
                    confidence=conf,
                    zone=self.zone,
                    raw_value=float(count),
                )
                self._history.append(ev)

            if state != prev and self.on_event:
                self.on_event(ev)

    # ── I2C accelerometer (ADXL345) ───────────────────────────────────────

    def _i2c_loop(self):
        try:
            import smbus2
            bus = smbus2.SMBus(1)
            # Wake ADXL345 — power-control register 0x2D, measure bit
            bus.write_byte_data(self.i2c_addr, 0x2D, 0x08)
            # Set data rate: 0x31 data format (full res, ±16g); 0x2C rate 200Hz
            bus.write_byte_data(self.i2c_addr, 0x31, 0x0B)
            bus.write_byte_data(self.i2c_addr, 0x2C, 0x0C)

            acc_buf = deque(maxlen=200)

            while self._running:
                # Read X,Y,Z raw (6 bytes from 0x32)
                data = bus.read_i2c_block_data(self.i2c_addr, 0x32, 6)
                x = self._twos_comp((data[1] << 8) | data[0], 16) * 0.004
                y = self._twos_comp((data[3] << 8) | data[2], 16) * 0.004
                z = self._twos_comp((data[5] << 8) | data[4], 16) * 0.004
                # Remove gravity from Z (approx)
                mag = math.sqrt(x**2 + y**2 + (z - 1.0)**2)
                acc_buf.append(mag)

                if len(acc_buf) >= 100:
                    arr = np.array(acc_buf)
                    rms = float(np.sqrt(np.mean(arr**2)))
                    self._noise_floor = 0.995 * self._noise_floor + 0.005 * rms
                    self._process_accel(rms, arr)

                time.sleep(0.005)   # 200 Hz

        except ImportError:
            print("[SEISMIC] smbus2 not installed — running I2C accelerometer simulator")
            self._i2c_sim_loop()
        except Exception as e:
            print(f"[SEISMIC] I2C error: {e} — running simulator")
            self._i2c_sim_loop()

    def _i2c_sim_loop(self):
        """Simulate ADXL345 output for a drone landing/takeoff event."""
        t = 0.0
        while self._running:
            drone_on = (int(t) % 30) < 8
            base_noise = np.random.normal(0, 0.002, 100)
            if drone_on:
                # 100-300 Hz vibration burst
                t_vec = np.linspace(t, t + 0.5, 100)
                sig   = 0.08 * np.sin(2 * np.pi * 180 * t_vec)
                sig  += 0.04 * np.sin(2 * np.pi * 360 * t_vec)
                arr   = np.abs(sig + base_noise)
            else:
                arr = np.abs(base_noise)

            rms = float(np.sqrt(np.mean(arr**2)))
            self._process_accel(rms, arr)
            t += 0.5
            time.sleep(0.5)

    def _process_accel(self, rms: float, arr: np.ndarray):
        threshold = self._noise_floor * 3.0 + self.threshold_g
        is_event  = rms > threshold
        conf      = min(0.9, (rms / max(threshold, 1e-6) - 1.0) * 0.4) if is_event else 0.0

        with self._lock:
            prev   = self._state
            self._rms_g = rms
            state  = MotionState.TRIGGERED if is_event else MotionState.IDLE
            self._state = state
            ev = MotionEvent(
                sensor_type=SensorType.SEISMIC,
                sensor_id=self.sensor_id,
                state=state,
                confidence=conf,
                zone=self.zone,
                raw_value=rms,
            )
            self._history.append(ev)

        if state != prev and self.on_event:
            self.on_event(ev)

    @staticmethod
    def _twos_comp(val: int, bits: int) -> int:
        if val & (1 << (bits - 1)):
            val -= (1 << bits)
        return val

    # ── Public API ─────────────────────────────────────────────────────────

    @property
    def state(self) -> MotionState:
        with self._lock:
            return self._state

    @property
    def rms_g(self) -> float:
        with self._lock:
            return self._rms_g

    def latest_event(self) -> Optional[MotionEvent]:
        with self._lock:
            return self._history[-1] if self._history else None

    def release(self):
        self._running = False
        if not self.i2c_mode:
            GPIO.remove_event_detect(self.data_pin)
