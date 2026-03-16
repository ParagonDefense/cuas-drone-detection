"""
C-UAS Drone Detection Pipeline
Multi-sensor: RGB, Thermal/NVG, Radar, PIR, Microwave, Acoustic, Seismic
Stack: OpenCV + YOLOv8 + ByteTrack + Sensor Fusion
"""

import argparse
import sys
import time
import cv2
import numpy as np
from pathlib import Path

from config import load_config
from sensors.camera import CameraSource
from sensors.thermal import ThermalSource
from sensors.radar import RadarSource
from sensors.motion.hub import MotionHub
from detection.detector import DroneDetector
from tracking.tracker import MultiObjectTracker
from fusion.fuser import SensorFuser
from alerting.alerter import Alerter
from display.visualizer import Visualizer


def parse_args():
    p = argparse.ArgumentParser(description="C-UAS Drone Detection System")
    p.add_argument("--config",       default="config.yaml")
    p.add_argument("--source",       choices=["camera", "thermal", "radar", "all"], default="all")
    p.add_argument("--camera-id",    type=int,   default=0)
    p.add_argument("--thermal-url",  type=str,   default=None)
    p.add_argument("--radar-port",   type=str,   default="/dev/ttyUSB0")
    p.add_argument("--radar-udp",    type=str,   default=None)
    p.add_argument("--video",        type=str,   default=None)
    p.add_argument("--no-display",   action="store_true")
    p.add_argument("--no-motion",    action="store_true", help="Disable motion sensors")
    p.add_argument("--record",       type=str,   default=None)
    p.add_argument("--conf",         type=float, default=0.4)
    p.add_argument("--device",       type=str,   default="cpu")
    return p.parse_args()


def build_pipeline(args, cfg):
    sources = {}

    if args.source in ("camera", "all"):
        src = args.video if args.video else args.camera_id
        sources["rgb"] = CameraSource(src, cfg.get("camera", {}))

    if args.source in ("thermal", "all") and args.thermal_url:
        sources["thermal"] = ThermalSource(args.thermal_url, cfg.get("thermal", {}))

    if args.source in ("radar", "all"):
        radar_cfg = cfg.get("radar", {})
        if args.radar_udp:
            host, port = args.radar_udp.split(":")
            radar_cfg["udp_host"] = host
            radar_cfg["udp_port"] = int(port)
        else:
            radar_cfg["serial_port"] = args.radar_port
        sources["radar"] = RadarSource(radar_cfg)

    # ── Motion hub ────────────────────────────────────────────────────────
    motion_hub = None
    if not args.no_motion:
        motion_cfg = cfg.get("motion", {})
        motion_hub = MotionHub(motion_cfg)
        motion_hub.start()

        # Wake callback — log when pipeline wakes
        def on_wake(za):
            print(f"[PIPELINE] Woken by zone={za.zone}  "
                  f"sensors={za.active_sensors}  conf={za.confidence:.2f}")
        motion_hub.on_wake(on_wake)

    detector   = DroneDetector(conf=args.conf, device=args.device, cfg=cfg.get("detection", {}))
    tracker    = MultiObjectTracker(cfg.get("tracking", {}))
    fuser      = SensorFuser(cfg.get("fusion", {}))
    alerter    = Alerter(cfg.get("alerting", {}))
    visualizer = Visualizer(cfg.get("display", {}), record_path=args.record)

    return sources, motion_hub, detector, tracker, fuser, alerter, visualizer


def run(args, cfg):
    sources, motion_hub, detector, tracker, fuser, alerter, visualizer = build_pipeline(args, cfg)
    wake_on_motion = (motion_hub is not None) and cfg.get("motion", {}).get("wake_on_motion", True)

    print("[SYS] Pipeline initialised. Press Q to quit.")
    if wake_on_motion:
        print("[SYS] Wake-on-motion ENABLED — camera/radar idle until sensor triggers")

    frame_id  = 0
    fps_timer = time.time()
    fps       = 0.0

    try:
        while True:
            frame_id += 1

            # ── Wake-on-motion gate ────────────────────────────────────────
            if wake_on_motion and not motion_hub.any_active():
                time.sleep(0.05)
                continue

            frames = {}
            for name, src in sources.items():
                if name == "radar":
                    continue
                frame = src.read()
                if frame is not None:
                    frames[name] = frame

            if not frames:
                time.sleep(0.05)
                continue

            # ── Detection ─────────────────────────────────────────────────
            detections = {}
            for modality in ("rgb", "thermal"):
                if modality in frames:
                    detections[modality] = detector.detect(frames[modality], modality)

            # ── Radar targets ──────────────────────────────────────────────
            radar_targets = []
            if "radar" in sources:
                radar_targets = sources["radar"].get_targets()

            # ── Tracking ──────────────────────────────────────────────────
            tracks = {}
            for modality, dets in detections.items():
                tracks[modality] = tracker.update(dets, frame_id, modality)

            # ── Motion zone activity ───────────────────────────────────────
            zone_activity = {}
            if motion_hub:
                zone_activity = motion_hub.get_zone_activity()

            # ── Fusion ────────────────────────────────────────────────────
            fused = fuser.fuse(tracks, radar_targets, zone_activity)

            # ── Alerting ──────────────────────────────────────────────────
            alerts = alerter.evaluate(fused, frame_id)

            # ── FPS ───────────────────────────────────────────────────────
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - fps_timer, 1e-6))
            fps_timer = now

            # ── Visualise ─────────────────────────────────────────────────
            if not args.no_display:
                primary = frames.get("rgb") or frames.get("thermal")
                if primary is not None:
                    vis = visualizer.render(
                        frame=primary,
                        tracks=fused,
                        alerts=alerts,
                        radar_targets=radar_targets,
                        zone_activity=zone_activity,
                        fps=fps,
                        frame_id=frame_id,
                    )
                    cv2.imshow("C-UAS Detection", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

    except KeyboardInterrupt:
        print("\n[SYS] Interrupted by user.")
    finally:
        for src in sources.values():
            src.release()
        if motion_hub:
            motion_hub.release()
        visualizer.release()
        cv2.destroyAllWindows()
        print("[SYS] Pipeline shut down cleanly.")


if __name__ == "__main__":
    args = parse_args()
    cfg  = load_config(args.config)
    run(args, cfg)
