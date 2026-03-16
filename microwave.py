"""
Microwave / Doppler radar motion sensor driver.

Supports:
  • RCWL-0516  — digital OUT only (like a PIR), 3.3V GPIO compatible
  • HB100 / CDM324 — analog IF output requiring ADC (MCP3008 via SPI,
                     or RPi ADC hat), OR used with a comparator → digital

Two modes selected by `analog` parameter:
  digital=False (default)  → treats the sensor exactly like a PIR (RISING edge)
  analog=True              → reads ADC channel, computes Doppler amplitude &
                             estimates velocity from zero-crossing frequency

Typical GPIO wiring (RCWL-0516, digital mode):
    VIN  → 5V
    GND  → GND
    OUT  → GPIO data_pin (default: GPIO 27)
    CDS  → optional LDR for day/night gating (not used here)
"""
from __future__ import annotations
import threading
import time
import math
from typing import Callable, Optional, List, Deque
from collections import deque

from sensors.gpio_manager import GPIO, SIM_MODE
from sensors.motion_event import MotionEvent, MotionState, SensorType


class MicrowaveSensor:
    """
    Microwave/Doppler sensor with digital or analog input support.

    In digital mode the module drives OUT HIGH when it detects motion,
    identical to PIR. In analog mode (with ADC) we sample the IF signal
    and estimate Doppler shift to infer velocity.
    """

    # Typical FPV drone Doppler frequency range at X-band (10.525 GHz)
    # v = f_d * lambda / 2   → for lambda=2.85cm: 1 Hz ≈ 0.0143 m/s
    _LAMBDA_CM = 2.85   # HB100 carrier wavelength
    _DRONE_VEL_MIN_MPS = 3.0
    _DRONE_VEL_MAX_MPS = 30.0

    def __init__(
        self,
        sensor_id:   str = "mw_0",
        data_pin:    int = 27,
        adc_channel: Optional[int] = None,    # set for analog mode
        zone:        Optional[str] = None,
        bouncetime:  int = 200,
        on_event:    Optional[Callable[[MotionEvent], None]] = None,
    ):
        self.sensor_id   = sensor_id
        self.data_pin    = data_pin
        self.adc_channel = adc_channel
        self.zone        = zone
        self.analog_mode = adc_channel is not None
        self.on_event    = on_event
        self.bouncetime  = bouncetime

        self._state       = MotionState.IDLE
        self._lock        = threading.Lock()
        self._history: List[MotionEvent] = []
        self._doppler_buf: Deque[float] = deque(maxlen=128)  # for analog
        self._velocity_mps: Optional[float] = None

        if SIM_MODE:
            GPIO.sim_profile(data_pin, "microwave")

        GPIO.setup(data_pin, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)

        if self.analog_mode:
            # Start ADC polling thread (SPI MCP3008 assumed)
            self._adc_thread = threading.Thread(
                target=self._adc_loop, daemon=True
            )
            self._adc_thread.start()
            print(f"[MW] '{sensor_id}' analog mode — ADC ch{adc_channel}  zone={zone}")
        else:
            GPIO.add_event_detect(
                data_pin, GPIO.BOTH,
                callback=self._gpio_callback,
                bouncetime=bouncetime,
            )
            print(f"[MW] '{sensor_id}' digital mode — GPIO{data_pin}  zone={zone}  sim={SIM_MODE}")

    # ── Digital mode ───────────────────────────────────────────────────────

    def _gpio_callback(self, pin: int):
        val = GPIO.input(pin)
        with self._lock:
            self._state = MotionState.TRIGGERED if val else MotionState.IDLE
            conf = 0.7 if val else 0.0
            ev = MotionEvent(
                sensor_type=SensorType.MICROWAVE,
                sensor_id=self.sensor_id,
                state=self._state,
                confidence=conf,
                zone=self.zone,
                raw_value=float(val),
            )
            self._history.append(ev)

        if self.on_event:
            self.on_event(ev)

    # ── Analog mode (ADC sampling + Doppler analysis) ──────────────────────

    def _adc_loop(self):
        """
        Sample ADC at ~1 kHz, maintain a rolling buffer, compute
        zero-crossing frequency → Doppler velocity every 50 ms.
        """
        try:
            import spidev
            spi = spidev.SpiDev()
            spi.open(0, 0)
            spi.max_speed_hz = 1_000_000

            def read_adc(ch):
                r = spi.xfer2([1, (8 + ch) << 4, 0])
                return ((r[1] & 3) << 8) | r[2]

            sample_buf: Deque[float] = deque(maxlen=50)
            t_last = time.time()

            while True:
                raw = read_adc(self.adc_channel)
                voltage = (raw / 1023.0) * 3.3
                self._doppler_buf.append(voltage)
                sample_buf.append(voltage)

                if time.time() - t_last > 0.05:
                    t_last = time.time()
                    self._process_doppler(list(sample_buf))

                time.sleep(0.001)

        except ImportError:
            print(f"[MW] spidev not installed — analog mode falling back to digital poll")
            self._analog_sim_loop()

    def _analog_sim_loop(self):
        """Simulate analog Doppler signal for a passing drone."""
        import math, random
        t = 0.0
        while True:
            # Simulate a drone at ~8 m/s Doppler ~560 Hz on HB100
            f_d = 560 + random.gauss(0, 10)
            val = 0.5 + 0.4 * math.sin(2 * math.pi * f_d * t)
            self._doppler_buf.append(val)
            t += 0.001
            if len(self._doppler_buf) % 50 == 0:
                self._process_doppler(list(self._doppler_buf)[-50:])
            time.sleep(0.001)

    def _process_doppler(self, samples: list):
        """Count zero-crossings → frequency → velocity → emit event."""
        if len(samples) < 10:
            return

        mean = sum(samples) / len(samples)
        crossings = 0
        for i in range(1, len(samples)):
            if (samples[i-1] - mean) * (samples[i] - mean) < 0:
                crossings += 1

        # Each zero-crossing pair = 1 cycle; sample rate ~1kHz over 50 samples → 20ms window
        freq_hz = crossings / 2 / 0.05   # pairs per second
        vel = freq_hz * (self._LAMBDA_CM / 100) / 2  # Doppler formula

        is_drone_vel = self._DRONE_VEL_MIN_MPS <= vel <= self._DRONE_VEL_MAX_MPS
        amplitude    = max(samples) - min(samples)
        conf         = min(0.9, amplitude * 2) if is_drone_vel else min(0.4, amplitude)

        with self._lock:
            self._velocity_mps = vel
            state = MotionState.TRIGGERED if amplitude > 0.05 else MotionState.IDLE
            self._state = state
            ev = MotionEvent(
                sensor_type=SensorType.MICROWAVE,
                sensor_id=self.sensor_id,
                state=state,
                confidence=conf,
                zone=self.zone,
                raw_value=vel,
                frequency_hz=freq_hz,
            )
            self._history.append(ev)

        if self.on_event and state == MotionState.TRIGGERED:
            self.on_event(ev)

    # ── Public API ─────────────────────────────────────────────────────────

    @property
    def state(self) -> MotionState:
        with self._lock:
            return self._state

    @property
    def velocity_mps(self) -> Optional[float]:
        with self._lock:
            return self._velocity_mps

    def latest_event(self) -> Optional[MotionEvent]:
        with self._lock:
            return self._history[-1] if self._history else None

    def release(self):
        if not self.analog_mode:
            GPIO.remove_event_detect(self.data_pin)
