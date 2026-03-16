<p align="center">
  <img src="assets/paragondefense_wordmark.svg" alt="ParagonDefense" width="480"/>
</p>

<p align="center">
  <strong>C-UAS FPV Drone Detection Pipeline</strong><br/>
  Multi-sensor, multi-modal drone detection using YOLOv8 · ByteTrack · Sensor Fusion
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10+-1D9E75?style=flat-square"/>
  <img src="https://img.shields.io/badge/YOLOv8-ultralytics-1D9E75?style=flat-square"/>
  <img src="https://img.shields.io/badge/platform-RPi%20%7C%20Jetson%20%7C%20x86-1D9E75?style=flat-square"/>
  <img src="https://img.shields.io/badge/license-MIT-1D9E75?style=flat-square"/>
</p>

---


## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     SENSOR LAYER                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │  RGB Camera  │  │ Thermal/NVG  │  │  Radar (serial/  │  │
│  │  (OpenCV)    │  │  (RTSP/USB)  │  │  UDP/simulated)  │  │
│  └──────┬───────┘  └──────┬───────┘  └────────┬─────────┘  │
└─────────│─────────────────│───────────────────│────────────┘
          │                 │                   │
┌─────────▼─────────────────▼──────┐   ┌────────▼───────────┐
│         DETECTION LAYER          │   │   RADAR TARGETS     │
│  YOLOv8 (fine-tuned or COCO)     │   │   RadarTarget[]     │
│  + MOG2 motion fallback          │   │   range, az, vel    │
│  Detection[] per modality        │   └────────┬───────────┘
└─────────────────┬────────────────┘            │
                  │                             │
┌─────────────────▼────────────────┐            │
│         TRACKING LAYER           │            │
│  ByteTrack two-stage IoU assoc.  │            │
│  Track[] with trajectory deque   │            │
└─────────────────┬────────────────┘            │
                  │                             │
┌─────────────────▼─────────────────────────────▼───────────┐
│                  FUSION LAYER                              │
│  Angular gating: radar ↔ visual track association         │
│  Confidence boost on corroboration                        │
│  Radar-only tracks for non-visual detections              │
│  FusedTrack[] output                                      │
└──────────────────────────┬────────────────────────────────┘
                           │
          ┌────────────────┴────────────────┐
          │                                 │
┌─────────▼──────────┐           ┌──────────▼──────────┐
│    ALERTER         │           │    VISUALIZER        │
│  Threshold check   │           │  Bounding boxes      │
│  Per-track cooldown│           │  Trajectory tails    │
│  Log to file       │           │  Radar polar overlay │
│  POST to webhook   │           │  Alert banner        │
└────────────────────┘           │  FPS HUD             │
                                 │  Video recording     │
                                 └─────────────────────┘
```

---

## Quickstart

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Run with webcam (simulated radar)

```bash
python main.py --source camera --camera-id 0
```

### 3. Run with video file

```bash
python main.py --source camera --video path/to/video.mp4
```

### 4. Run with real radar on serial port

```bash
python main.py --source all --radar-port /dev/ttyUSB0
# Edit config.yaml: radar.type = serial
```

### 5. Run with UDP radar

```bash
python main.py --source all --radar-udp 192.168.1.10:10000
# Edit config.yaml: radar.type = udp
```

### 6. Thermal + radar, no display, record output

```bash
python main.py --source all \
  --thermal-url rtsp://192.168.1.20:554/stream \
  --no-display --record output.mp4
```

---

## Fine-tuning YOLOv8 on drone data

```bash
# 1. Get a drone dataset (e.g. Roboflow "Drone Detection" or MAV-VID)
# 2. Train
yolo train data=drone.yaml model=yolov8n.pt epochs=100 imgsz=640

# 3. Point config.yaml at your weights
# detection:
#   model: runs/detect/train/weights/best.pt
```

Public datasets to consider:
- **Roboflow Drone Detection** — ~5k images, bbox annotated
- **MAV-VID** — multi-class UAV video dataset
- **DUT Anti-UAV** — infrared + RGB pairs

---

## Radar integration notes

| Radar type | Protocol | Parser |
|---|---|---|
| TI IWR/AWR mmWave | UART binary | `_parse_ti_mmwave()` in `sensors/radar.py` |
| DJI Aeroscope | Proprietary | Requires DJI SDK / OEM agreement |
| Echodyne EchoGuard | REST / UDP JSON | `_parse_json()` in `sensors/radar.py` |
| Thales Ground Master | NATO STANAG 4607 | Extend `_parse_*` as needed |

---

## Sensor fusion calibration

For production use, replace the angular-heuristic in `fusion/fuser.py → _nearest_radar()`
with a proper back-projection using:
- Camera intrinsics (K matrix from OpenCV calibration)
- Camera-to-radar extrinsic transform (rotation + translation)
- Radar coordinate frame definition

---

## Webhook payload example

```json
{
  "event": "drone_detected",
  "data": {
    "track_id": "rgb_3",
    "class_name": "drone",
    "confidence": 0.81,
    "source": "fused",
    "range_m": 84.0,
    "velocity_mps": 8.5,
    "azimuth_deg": 23.4,
    "frame_id": 1248,
    "timestamp": 1710512345.123
  }
}
```

---

## Project structure

```
drone_detect/
├── main.py               # Entry point & CLI
├── config.py             # Config loader + defaults
├── config.yaml           # User-editable settings
├── requirements.txt
├── sensors/
│   ├── camera.py         # RGB camera (threaded)
│   ├── thermal.py        # Thermal/NVG (CLAHE + false colour)
│   └── radar.py          # Serial / UDP / simulated radar
├── detection/
│   └── detector.py       # YOLOv8 + MOG2 fallback, Detection dataclass
├── tracking/
│   └── tracker.py        # ByteTrack-style IoU tracker, Track dataclass
├── fusion/
│   └── fuser.py          # Radar ↔ visual association, FusedTrack
├── alerting/
│   └── alerter.py        # Threshold, cooldown, log, webhook
└── display/
    └── visualizer.py     # Bounding boxes, tails, radar overlay, HUD
```

---

## Motion Sensor Integration

### Sensor types & hardware

| Type | Module | GPIO mode | Notes |
|---|---|---|---|
| **PIR** | HC-SR501, AM312 | Digital IN (RISING edge) | Best for close-range heat tripwire |
| **Microwave** | RCWL-0516 (digital), HB100/CDM324 (analog) | Digital IN or SPI ADC | Detects through walls; Doppler velocity in analog mode |
| **Acoustic** | Any USB mic, ReSpeaker 2/4-Mic | USB / PyAudio | FFT-based motor noise classifier; most discriminating for FPV |
| **Seismic** | SW-18010P (digital), ADXL345 (I2C) | Digital IN or I2C | Rotor vibration coupling through ground on landing/takeoff |

### Wiring reference (default BCM pins)

```
PIR       → GPIO 17   (north zone)  GPIO 18 (east zone)
Microwave → GPIO 27   (north zone)  GPIO 23 (east zone)
Seismic   → GPIO 22   (north zone)  GPIO 25 (east zone)
Acoustic  → USB mic   (PyAudio device_index: 0)
ACO trigger → GPIO 24 (driven HIGH when drone audio detected)
```

### Pipeline behaviours

**Wake-on-motion** (`wake_on_motion: true`)
Camera and radar processing is suspended until any sensor fires. The hub
wakes the pipeline for `wake_timeout_s` seconds after the last event.
This dramatically reduces CPU/GPU load in idle conditions.

**Confidence fusion** — each sensor contributes a weighted boost to any
visual or radar track whose azimuth falls within the sensor's zone FOV:

```
PIR       weight: 0.65
Microwave weight: 0.75
Acoustic  weight: 0.80  ← highest (most discriminating)
Seismic   weight: 0.55
```

**Independent alert channel** — motion events fire their own alert path
regardless of visual or radar detection. A seismic burst alone, for example,
can trigger an alert without any camera confirmation.

**Zone-to-FOV mapping** — each zone has a `camera_fov: [az_min, az_max]`
range in degrees. Only tracks whose estimated azimuth falls within that
range get the confidence boost from that zone's sensors.

### Running with motion sensors disabled

```bash
python main.py --no-motion --source camera --camera-id 0
```

### Acoustic sensor tuning

If you're getting false positives from wind or traffic:
- Increase `sensitivity` in config (e.g. 3.5–5.0)
- Point the microphone upward (sky-facing) to reduce ground noise
- Use a directional mic or shotgun mic for narrower FOV

FPV drone acoustic signature: motor fundamental ~100–400 Hz,
blade pass frequency ~500–1500 Hz. The detector looks for concurrent
energy in both bands above the adaptive noise floor.

---

## Motion Sensor Integration

### Wiring reference (BCM pin numbers)

```
Raspberry Pi 40-pin header
──────────────────────────────────────────────────────────────
Sensor          VCC    GND    Signal         Default GPIO
──────────────────────────────────────────────────────────────
PIR (HC-SR501)  5V     GND    OUT  → GPIO 17   pin 17
PIR (east)      5V     GND    OUT  → GPIO 18   pin 18
Microwave(RCWL) 5V     GND    OUT  → GPIO 27   pin 27
Microwave(east) 5V     GND    OUT  → GPIO 23   pin 23
Acoustic trig   3.3V   GND    IN   ← GPIO 24   pin 24  (OUTPUT to PTZ)
Seismic (SW)    3.3V   GND    DO   → GPIO 22   pin 22
Seismic (east)  3.3V   GND    DO   → GPIO 25   pin 25
ADXL345 (I2C)   3.3V   GND    SDA→2  SCL→3
──────────────────────────────────────────────────────────────
```

### Sensor architecture

```
┌─────────────────────────────────────────────────────────┐
│                   GPIO / I2C / SPI                       │
│  ┌──────────┐  ┌──────────────┐  ┌──────────┐  ┌──────┐ │
│  │  PIR     │  │  Microwave/  │  │ Acoustic │  │Seis- │ │
│  │ HC-SR501 │  │  Doppler     │  │ Mic Array│  │ mic  │ │
│  │ AM312    │  │ RCWL-0516    │  │ ReSpeaker│  │ADXL  │ │
│  │ digital  │  │ HB100 analog │  │ PyAudio  │  │345   │ │
│  └────┬─────┘  └──────┬───────┘  └────┬─────┘  └──┬───┘ │
└───────│───────────────│───────────────│────────────│─────┘
        └───────────────┴───────────────┴────────────┘
                                │
                    ┌───────────▼────────────┐
                    │      MOTION HUB        │
                    │  Per-zone aggregation  │
                    │  Confidence weighting: │
                    │    PIR       0.65      │
                    │    Microwave 0.75      │
                    │    Acoustic  0.80      │
                    │    Seismic   0.55      │
                    │  Confidence decay loop │
                    └───────────┬────────────┘
                                │
              ┌─────────────────┼──────────────────┐
              │                 │                  │
   ┌──────────▼──────┐  ┌───────▼───────┐  ┌──────▼──────┐
   │ WAKE-ON-MOTION  │  │  ZONE→FOV MAP │  │ INDEPENDENT │
   │ Gates camera /  │  │ Highlights    │  │   ALERTS    │
   │ radar pipeline  │  │ active camera │  │ motion-only │
   │ (sleep = ~0 CPU)│  │ columns       │  │ log/webhook │
   └─────────────────┘  └───────────────┘  └─────────────┘
              │
   ┌──────────▼──────────────────────────────────────────┐
   │               SENSOR FUSION LAYER                    │
   │  Zone confidence → per-track confidence boost       │
   │  FOV gate: only apply boost if zone overlaps track  │
   │  Radar-only boost if motion active in same zone     │
   └─────────────────────────────────────────────────────┘
```

### Wake-on-motion explained

When `wake_on_motion: true` in config, the detection/tracking loop **sleeps** 
(near-zero CPU) until any motion sensor fires. On trigger:
1. MotionHub fires `on_wake` callback
2. `main.py` starts processing camera/radar frames
3. Pipeline stays awake for `wake_timeout_s` seconds after the last event
4. Goes back to sleep if no further motion detected

This drastically reduces power draw and CPU load on edge deployments (RPi 4, Jetson Nano).

### Acoustic drone classification

The acoustic sensor uses FFT to decompose audio into three bands:

| Band | Range | Drone signature |
|---|---|---|
| Motor fundamental | 50–500 Hz | Rotor spin frequency |
| Blade pass | 500–4000 Hz | Prop blade sweep rate |
| Harmonics | 4000–8000 Hz | Motor harmonics |

An adaptive noise floor (exponential moving average) prevents false triggers
from wind or ambient noise. `sensitivity` in config controls the threshold
multiplier (lower = more sensitive, more false positives).

### Microwave Doppler velocity

In analog mode (HB100 + MCP3008 ADC), the sensor estimates radial velocity:

```
v = f_doppler × λ / 2
```

Where λ = 2.85 cm for HB100 (10.525 GHz). An FPV drone at 8 m/s produces
~560 Hz Doppler shift — well within the sensor's range and distinct from
walking humans (~1–2 m/s → ~70–140 Hz) and birds (~3–5 m/s → ~210–350 Hz).

---

## Full CLI reference

```bash
python main.py [OPTIONS]

  --config CONFIG         Config YAML path (default: config.yaml)
  --source SOURCE         Sensor source: camera | thermal | radar | all
  --camera-id N           OpenCV camera index
  --thermal-url URL       RTSP URL for thermal/NVG camera
  --radar-port PORT       Serial port for radar (default: /dev/ttyUSB0)
  --radar-udp HOST:PORT   UDP radar endpoint
  --video FILE            Video file for offline processing
  --no-display            Headless mode (no OpenCV window)
  --no-motion             Disable all motion sensors
  --record FILE           Record output to video file
  --conf FLOAT            Detection confidence threshold (default: 0.4)
  --device cpu|cuda|mps   Inference device
```
