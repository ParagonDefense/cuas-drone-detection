"""
GPIO abstraction layer.

On Raspberry Pi with RPi.GPIO installed → uses real hardware pins.
On any other machine (dev laptop, Docker, Windows) → falls back to a
software simulator that generates realistic synthetic signals for testing.

Usage:
    from sensors.gpio_manager import GPIO, SIM_MODE
    GPIO.setup(pin, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)
    val = GPIO.input(pin)
    GPIO.add_event_detect(pin, GPIO.RISING, callback=cb, bouncetime=200)
"""

import threading
import time
import random
import math

# ── Try importing real RPi.GPIO ────────────────────────────────────────────
try:
    import RPi.GPIO as _RealGPIO
    _RealGPIO.setmode(_RealGPIO.BCM)
    _RealGPIO.setwarnings(False)
    GPIO = _RealGPIO
    SIM_MODE = False
    print("[GPIO] RPi.GPIO detected — using real hardware pins (BCM mode)")

except (ImportError, RuntimeError):
    SIM_MODE = True
    print("[GPIO] RPi.GPIO not available — running GPIO SIMULATOR")

    # ── Software GPIO Simulator ──────────────────────────────────────────
    class _SimGPIO:
        """
        Simulates GPIO pin state and edge-detection callbacks.
        Each pin gets a background thread that fires realistic events.
        """
        BCM  = "BCM"
        BOARD = "BOARD"
        IN   = "IN"
        OUT  = "OUT"
        HIGH = 1
        LOW  = 0
        RISING  = "RISING"
        FALLING = "FALLING"
        BOTH    = "BOTH"
        PUD_UP   = "PUD_UP"
        PUD_DOWN = "PUD_DOWN"

        # Simulated event profiles per pin type
        # Override via sim_profile(pin, profile) before setup()
        _PROFILES = {}          # pin → profile name
        _PIN_STATE = {}         # pin → current value
        _CALLBACKS = {}         # pin → list of (edge, callback)
        _THREADS   = {}         # pin → Thread
        _LOCK      = threading.Lock()

        # Default simulation rates (events/minute) per profile
        _RATES = {
            "pir":       {"rate": 0.5,  "duration": 2.0,  "noise": 0.05},
            "microwave": {"rate": 2.0,  "duration": 0.3,  "noise": 0.10},
            "acoustic":  {"rate": 4.0,  "duration": 0.5,  "noise": 0.15},
            "seismic":   {"rate": 0.3,  "duration": 1.5,  "noise": 0.08},
            "generic":   {"rate": 1.0,  "duration": 1.0,  "noise": 0.10},
        }

        def setmode(self, mode): pass
        def setwarnings(self, w): pass

        def sim_profile(self, pin: int, profile: str):
            """Call before setup() to assign a sensor profile to a pin."""
            with self._LOCK:
                self._PROFILES[pin] = profile

        def setup(self, pin, direction, pull_up_down=None, initial=None):
            with self._LOCK:
                self._PIN_STATE[pin] = 0
                if direction == self.IN:
                    profile = self._PROFILES.get(pin, "generic")
                    t = threading.Thread(
                        target=self._sim_loop,
                        args=(pin, profile),
                        daemon=True,
                    )
                    self._THREADS[pin] = t
                    t.start()

        def input(self, pin) -> int:
            return self._PIN_STATE.get(pin, 0)

        def output(self, pin, value):
            with self._LOCK:
                self._PIN_STATE[pin] = value

        def add_event_detect(self, pin, edge, callback=None, bouncetime=50):
            with self._LOCK:
                if pin not in self._CALLBACKS:
                    self._CALLBACKS[pin] = []
                self._CALLBACKS[pin].append((edge, callback))

        def remove_event_detect(self, pin):
            with self._LOCK:
                self._CALLBACKS.pop(pin, None)

        def cleanup(self, pins=None):
            pass   # threads are daemon; they die with the process

        def _sim_loop(self, pin: int, profile: str):
            cfg = self._RATES.get(profile, self._RATES["generic"])
            rate       = cfg["rate"]        # events per minute
            duration   = cfg["duration"]    # seconds HIGH
            noise_prob = cfg["noise"]       # false-trigger probability

            # Introduce a random phase offset so sensors don't all fire together
            time.sleep(random.uniform(0, 5))

            while True:
                # Mean inter-event interval in seconds
                mean_interval = 60.0 / rate
                jitter = random.gauss(mean_interval, mean_interval * 0.3)
                interval = max(1.0, jitter)
                time.sleep(interval)

                # Occasional random noise pulse
                if random.random() < noise_prob:
                    self._fire(pin, 1)
                    time.sleep(0.05)
                    self._fire(pin, 0)
                    continue

                # Normal event
                self._fire(pin, 1)
                hold = random.gauss(duration, duration * 0.2)
                time.sleep(max(0.05, hold))
                self._fire(pin, 0)

        def _fire(self, pin: int, value: int):
            prev = self._PIN_STATE.get(pin, 0)
            with self._LOCK:
                self._PIN_STATE[pin] = value
                callbacks = list(self._CALLBACKS.get(pin, []))

            edge = None
            if prev == 0 and value == 1:
                edge = self.RISING
            elif prev == 1 and value == 0:
                edge = self.FALLING

            if edge:
                for (e, cb) in callbacks:
                    if cb and (e == edge or e == self.BOTH):
                        try:
                            cb(pin)
                        except Exception as ex:
                            print(f"[GPIO-SIM] Callback error on pin {pin}: {ex}")

    GPIO = _SimGPIO()
