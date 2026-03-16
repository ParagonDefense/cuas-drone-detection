"""
Acoustic / microphone array sensor.

Uses PyAudio to capture audio from a USB microphone or microphone array
(e.g. ReSpeaker 2-Mic, 4-Mic, or any USB mic).

Detection pipeline:
  1. Capture audio frames at 44.1 kHz in a background thread
  2. Apply FFT and compute band energy in key frequency ranges:
       • Motor fundamental:  50 – 500 Hz
       • Blade pass:        500 – 4000 Hz
       • Motor harmonics:  4000 – 8000 Hz
  3. Train a lightweight anomaly threshold (adaptive noise floor)
  4. If drone-band energy exceeds threshold → emit MotionEvent
  5. Estimate dominant frequency (reported in MotionEvent.frequency_hz)

FPV drone acoustic signature:
  Typical 5" FPV props at 30k RPM → blade pass freq ~500-1500 Hz
  Motor fundamental at hover  → ~100-400 Hz
  Distinguishable from birds (low freq flutter) and wind (broadband)

GPIO role:
  An optional GPIO trigger pin can be used to signal downstream pipeline
  (e.g. drive a PTZ camera or activate a high-power spotlight) when sound
  detection fires. Set trigger_pin=None to disable.
"""
from __future__ import annotations
import threading
import time
import math
import numpy as np
from typing import Callable, Optional, List, Deque
from collections import deque

from sensors.gpio_manager import GPIO, SIM_MODE
from sensors.motion_event import MotionEvent, MotionState, SensorType

try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False


# Frequency bands of interest (Hz)
BAND_MOTOR_FUND  = (50,   500)
BAND_BLADE_PASS  = (500,  4000)
BAND_HARMONICS   = (4000, 8000)


class AcousticSensor:
    """
    Microphone-based drone acoustic detector.

    Args:
        sensor_id:     Unique identifier
        device_index:  PyAudio input device index (None = system default)
        sample_rate:   Audio sample rate in Hz (default 44100)
        chunk_size:    Samples per audio frame (default 2048)
        channels:      Mono (1) or array (2+)
        trigger_pin:   GPIO output pin to drive HIGH when drone detected
        zone:          Coverage zone name
        on_event:      Callback fired on detection state change
        sensitivity:   Multiplier on noise floor threshold (lower = more sensitive)
    """

    def __init__(
        self,
        sensor_id:    str = "acoustic_0",
        device_index: Optional[int] = None,
        sample_rate:  int = 44100,
        chunk_size:   int = 2048,
        channels:     int = 1,
        trigger_pin:  Optional[int] = None,
        zone:         Optional[str] = None,
        on_event:     Optional[Callable[[MotionEvent], None]] = None,
        sensitivity:  float = 2.5,
    ):
        self.sensor_id    = sensor_id
        self.device_index = device_index
        self.sample_rate  = sample_rate
        self.chunk_size   = chunk_size
        self.channels     = channels
        self.trigger_pin  = trigger_pin
        self.zone         = zone
        self.on_event     = on_event
        self.sensitivity  = sensitivity

        self._state       = MotionState.IDLE
        self._lock        = threading.Lock()
        self._history: List[MotionEvent] = []
        self._noise_floor = 1.0     # adaptive, updated over time
        self._dominant_freq: Optional[float] = None
        self._running     = True

        # GPIO trigger output pin
        if trigger_pin is not None:
            if SIM_MODE:
                GPIO.sim_profile(trigger_pin, "generic")
            GPIO.setup(trigger_pin, GPIO.OUT)
            GPIO.output(trigger_pin, GPIO.LOW)

        # Start audio capture
        self._thread = threading.Thread(target=self._audio_loop, daemon=True)
        self._thread.start()

        print(f"[ACOUSTIC] '{sensor_id}' started  device={device_index}  "
              f"zone={zone}  pyaudio={PYAUDIO_AVAILABLE}")

    # ── Audio capture loop ────────────────────────────────────────────────

    def _audio_loop(self):
        if PYAUDIO_AVAILABLE:
            self._pyaudio_loop()
        else:
            print(f"[ACOUSTIC] PyAudio not installed — running acoustic simulator")
            self._sim_loop()

    def _pyaudio_loop(self):
        pa = pyaudio.PyAudio()
        try:
            stream = pa.open(
                format=pyaudio.paInt16,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                input_device_index=self.device_index,
                frames_per_buffer=self.chunk_size,
            )
            while self._running:
                raw = stream.read(self.chunk_size, exception_on_overflow=False)
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
                if self.channels > 1:
                    # Beamforming placeholder: average channels
                    samples = samples.reshape(-1, self.channels).mean(axis=1)
                self._process_frame(samples)
        except Exception as e:
            print(f"[ACOUSTIC] PyAudio error: {e} — switching to sim")
            self._sim_loop()
        finally:
            pa.terminate()

    def _sim_loop(self):
        """Simulate acoustic signature of a passing FPV drone."""
        t = 0.0
        phase = 0.0
        drone_active = False
        drone_timer  = 0.0

        while self._running:
            if not drone_active and (t % 20 < 0.1):
                drone_active = True
                drone_timer  = time.time()

            if drone_active and (time.time() - drone_timer > 5.0):
                drone_active = False

            sr = self.sample_rate
            n  = self.chunk_size
            t_vec = np.linspace(t, t + n / sr, n, endpoint=False)

            # Background noise
            samples = np.random.normal(0, 300, n).astype(np.float32)

            if drone_active:
                # Motor fundamental ~250 Hz + blade pass ~800 Hz + harmonics
                samples += 8000 * np.sin(2 * np.pi * 250  * t_vec)
                samples += 4000 * np.sin(2 * np.pi * 800  * t_vec)
                samples += 2000 * np.sin(2 * np.pi * 1600 * t_vec)
                samples += 1000 * np.sin(2 * np.pi * 4000 * t_vec)

            self._process_frame(samples)
            t += n / sr
            time.sleep(n / sr)

    # ── Signal processing ─────────────────────────────────────────────────

    def _process_frame(self, samples: np.ndarray):
        N   = len(samples)
        win = np.hanning(N)
        spectrum = np.abs(np.fft.rfft(samples * win))
        freqs    = np.fft.rfftfreq(N, d=1.0 / self.sample_rate)

        def band_energy(flo, fhi):
            mask = (freqs >= flo) & (freqs < fhi)
            return float(np.sum(spectrum[mask] ** 2))

        e_motor   = band_energy(*BAND_MOTOR_FUND)
        e_blade   = band_energy(*BAND_BLADE_PASS)
        e_harmonic = band_energy(*BAND_HARMONICS)

        # Dominant frequency
        peak_idx = int(np.argmax(spectrum))
        dom_freq  = float(freqs[peak_idx]) if peak_idx < len(freqs) else None

        # Adaptive noise floor (exponential moving average)
        total_energy = e_motor + e_blade + e_harmonic
        self._noise_floor = 0.99 * self._noise_floor + 0.01 * total_energy
        threshold = self._noise_floor * self.sensitivity

        # Drone signature: elevated motor AND blade energy above noise
        is_drone = (e_motor > threshold * 0.4) and (e_blade > threshold * 0.6)
        conf = 0.0
        if is_drone:
            ratio = (e_motor + e_blade) / max(self._noise_floor, 1.0)
            conf  = min(0.95, math.log1p(ratio) / math.log1p(20))

        with self._lock:
            prev_state    = self._state
            self._state   = MotionState.TRIGGERED if is_drone else MotionState.IDLE
            self._dominant_freq = dom_freq
            ev = MotionEvent(
                sensor_type=SensorType.ACOUSTIC,
                sensor_id=self.sensor_id,
                state=self._state,
                confidence=conf,
                zone=self.zone,
                raw_value=total_energy,
                frequency_hz=dom_freq,
            )
            self._history.append(ev)
            if len(self._history) > 500:
                self._history = self._history[-200:]

        # Only fire callback on state transitions to avoid flood
        if self._state != prev_state:
            if self.trigger_pin is not None:
                GPIO.output(self.trigger_pin, GPIO.HIGH if is_drone else GPIO.LOW)
            if self.on_event:
                self.on_event(ev)

    # ── Public API ─────────────────────────────────────────────────────────

    @property
    def state(self) -> MotionState:
        with self._lock:
            return self._state

    @property
    def dominant_frequency(self) -> Optional[float]:
        with self._lock:
            return self._dominant_freq

    def latest_event(self) -> Optional[MotionEvent]:
        with self._lock:
            return self._history[-1] if self._history else None

    def release(self):
        self._running = False
        if self.trigger_pin is not None:
            GPIO.output(self.trigger_pin, GPIO.LOW)
