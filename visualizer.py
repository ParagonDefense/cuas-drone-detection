"""
Visualizer — renders bounding boxes, trajectory tails,
radar polar overlay, alert banner, and FPS HUD onto frames.
Optionally records output to video file.
"""
from __future__ import annotations
import cv2
import numpy as np
import math
import time
from typing import List, Optional, Dict, Tuple

from fusion.fuser import FusedTrack
from alerting.alerter import Alert
from sensors.radar import RadarTarget


# Colour palette (BGR)
COLORS = {
    "drone":    (0,   0,   255),
    "fpv":      (0,   0,   255),
    "uav":      (0,   0,   255),
    "bird":     (0,   200, 0  ),
    "aircraft": (200, 200, 0  ),
    "other":    (180, 180, 0  ),
    "radar":    (255, 100, 0  ),
    "fused":    (255, 0,   180),
    "alert":    (0,   0,   255),
    "traj":     (0,   255, 255),
}

SOURCE_BADGE = {
    "visual": ("CAM",   (50, 150, 50)),
    "radar":  ("RDR",   (50, 100, 200)),
    "fused":  ("FUSED", (150, 0, 180)),
}


class Visualizer:
    def __init__(self, cfg: dict = None, record_path: Optional[str] = None):
        cfg = cfg or {}
        self.show_traj       = cfg.get("show_trajectories", True)
        self.show_radar      = cfg.get("show_radar_overlay", True)
        self.show_conf       = cfg.get("show_confidence", True)
        self.show_class      = cfg.get("show_class", True)
        self.thickness       = cfg.get("bbox_thickness", 2)
        self.font_scale      = cfg.get("font_scale", 0.55)
        self._writer: Optional[cv2.VideoWriter] = None
        self._record_path    = record_path
        self._frame_size     = None
        self._alert_expiry: Dict[str, float] = {}  # track_id → display-until time

    def _ensure_writer(self, frame: np.ndarray):
        if self._record_path and self._writer is None:
            h, w = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(self._record_path, fourcc, 25, (w, h))
            print(f"[VIS] Recording to {self._record_path}")

    def render(
        self,
        frame: np.ndarray,
        tracks: List[FusedTrack],
        alerts: List[Alert],
        radar_targets: List[RadarTarget],
        fps: float,
        frame_id: int,
        zone_activity: Optional[Dict] = None,
    ) -> np.ndarray:
        vis = frame.copy()
        h, w = vis.shape[:2]

        # ── Motion zone overlays (bottom-left sensor strip) ────────────────
        if zone_activity:
            vis = self._draw_motion_zones(vis, zone_activity)

        # ── Radar polar overlay (top-right mini-map) ───────────────────────
        if self.show_radar and radar_targets:
            vis = self._draw_radar_overlay(vis, radar_targets)

        # ── Tracks ─────────────────────────────────────────────────────────
        for ft in tracks:
            color = COLORS.get(ft.class_name, COLORS["other"])
            if ft.source == "fused":
                color = COLORS["fused"]
            elif ft.source == "radar":
                color = COLORS["radar"]

            # Trajectory tail
            if self.show_traj and len(ft.trajectory) > 1:
                pts = list(ft.trajectory)
                for i in range(1, len(pts)):
                    alpha = i / len(pts)
                    c = tuple(int(v * alpha) for v in COLORS["traj"])
                    cv2.line(vis, pts[i - 1], pts[i], c, 1, cv2.LINE_AA)

            # Bounding box (skip radar-only)
            if ft.bbox:
                x1, y1, x2, y2 = ft.bbox
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, self.thickness)

                # Label
                parts = []
                if self.show_class:
                    parts.append(ft.class_name.upper())
                if self.show_conf:
                    parts.append(f"{ft.confidence:.2f}")
                if ft.range_m:
                    parts.append(f"{ft.range_m:.0f}m")
                if ft.velocity_mps:
                    parts.append(f"{ft.velocity_mps:.1f}m/s")

                label = " | ".join(parts)
                lx, ly = x1, max(y1 - 6, 12)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, 1)
                cv2.rectangle(vis, (lx, ly - th - 4), (lx + tw + 4, ly + 2), color, -1)
                cv2.putText(vis, label, (lx + 2, ly), cv2.FONT_HERSHEY_SIMPLEX,
                            self.font_scale, (255, 255, 255), 1, cv2.LINE_AA)

                # Source badge
                badge_txt, badge_col = SOURCE_BADGE.get(ft.source, ("?", (100, 100, 100)))
                cv2.putText(vis, badge_txt, (x2 - 40, y1 + 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, badge_col, 1, cv2.LINE_AA)

        # ── Motion zone activity strip ─────────────────────────────────────
        if zone_activity:
            vis = self._draw_motion_zones(vis, zone_activity)

        # ── Active alert banner ────────────────────────────────────────────
        now = time.time()
        for alert in alerts:
            self._alert_expiry[alert.track_id] = now + 3.0   # show for 3 sec

        active_alerts = [tid for tid, exp in self._alert_expiry.items() if exp > now]
        if active_alerts:
            banner = f"  ⚠  DRONE DETECTED — {len(active_alerts)} threat(s)  ⚠  "
            bh = 38
            overlay = vis.copy()
            cv2.rectangle(overlay, (0, 0), (w, bh), (0, 0, 200), -1)
            cv2.addWeighted(overlay, 0.75, vis, 0.25, 0, vis)
            cv2.putText(vis, banner, (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                        0.75, (255, 255, 255), 2, cv2.LINE_AA)

        # ── HUD: FPS + frame counter ───────────────────────────────────────
        hud = f"FPS: {fps:.1f}  Frame: {frame_id}  Tracks: {len(tracks)}"
        cv2.putText(vis, hud, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (200, 200, 200), 1, cv2.LINE_AA)

        self._ensure_writer(vis)
        if self._writer:
            self._writer.write(vis)

        return vis

    def _draw_radar_overlay(
        self,
        frame: np.ndarray,
        targets: List[RadarTarget],
        size: int = 160,
        max_range: float = 500,
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        cx = w - size // 2 - 10
        cy = size // 2 + 10
        r  = size // 2 - 5

        # Semi-transparent background circle
        overlay = frame.copy()
        cv2.circle(overlay, (cx, cy), r + 5, (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Range rings
        for ring in (0.25, 0.5, 0.75, 1.0):
            cv2.circle(frame, (cx, cy), int(r * ring), (60, 60, 60), 1)

        # Cardinal lines
        cv2.line(frame, (cx, cy - r), (cx, cy + r), (50, 50, 50), 1)
        cv2.line(frame, (cx - r, cy), (cx + r, cy), (50, 50, 50), 1)

        # Targets
        for t in targets:
            az_rad   = math.radians(t.azimuth_deg)
            rng_norm = min(t.range_m / max_range, 1.0)
            px = cx + int(r * rng_norm * math.sin(az_rad))
            py = cy - int(r * rng_norm * math.cos(az_rad))
            color = (255, 100, 0) if t.velocity_mps > 5 else (100, 200, 100)
            cv2.circle(frame, (px, py), 4, color, -1)
            cv2.putText(frame, f"{t.range_m:.0f}m", (px + 5, py),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)

        cv2.putText(frame, "RADAR", (cx - 20, cy + r + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
        return frame

    def release(self):
        if self._writer:
            self._writer.release()

    def _draw_motion_zones(self, frame: np.ndarray, zone_activity: dict) -> np.ndarray:
        """
        Draws a sensor status strip at the bottom-left of the frame.

        For each zone:
          • A confidence bar (green → yellow → red)
          • Active sensor badges (PIR / MW / ACO / SIS)
          • Zone name label
          • If zone has camera_fov, draws a translucent wedge on the frame
        """
        h, w = frame.shape[:2]
        strip_x   = 10
        strip_y   = h - 20
        bar_w     = 120
        bar_h     = 10
        row_h     = 36
        font      = cv2.FONT_HERSHEY_SIMPLEX
        font_sm   = 0.38
        font_mid  = 0.45

        SENSOR_ABBREV = {
            "pir":      ("PIR", (0, 200, 255)),
            "mw":       ("MW",  (255, 180, 0)),
            "acoustic": ("ACO", (0, 255, 180)),
            "seismic":  ("SIS", (180, 0, 255)),
        }

        zones = list(zone_activity.items())
        panel_h = row_h * len(zones) + 10
        panel_y = h - panel_h - 5

        # Semi-transparent panel background
        overlay = frame.copy()
        cv2.rectangle(overlay, (strip_x - 4, panel_y), (strip_x + bar_w + 80, h - 5),
                      (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        for i, (zone_name, za) in enumerate(zones):
            row_y = panel_y + 10 + i * row_h

            # Zone label
            active_color = (0, 220, 0) if za.active else (100, 100, 100)
            cv2.putText(frame, zone_name[:12], (strip_x, row_y + 9),
                        font, font_mid, active_color, 1, cv2.LINE_AA)

            # Confidence bar
            bar_y = row_y + 14
            cv2.rectangle(frame, (strip_x, bar_y), (strip_x + bar_w, bar_y + bar_h),
                          (40, 40, 40), -1)
            filled = int(bar_w * min(za.confidence, 1.0))
            conf   = za.confidence
            bar_color = (
                (0, 255, 0)   if conf < 0.4 else
                (0, 200, 255) if conf < 0.7 else
                (0, 80, 255)
            )
            if filled > 0:
                cv2.rectangle(frame, (strip_x, bar_y),
                              (strip_x + filled, bar_y + bar_h), bar_color, -1)
            cv2.putText(frame, f"{conf:.0%}", (strip_x + bar_w + 4, bar_y + 9),
                        font, font_sm, bar_color, 1, cv2.LINE_AA)

            # Active sensor badges
            badge_x = strip_x
            badge_y = bar_y + bar_h + 4
            for sid in za.active_sensors[:4]:
                key = next((k for k in SENSOR_ABBREV if k in sid.lower()), None)
                if key:
                    abbrev, bcol = SENSOR_ABBREV[key]
                    (bw, _), _ = cv2.getTextSize(abbrev, font, font_sm, 1)
                    cv2.rectangle(frame, (badge_x, badge_y - 8),
                                  (badge_x + bw + 4, badge_y + 2), bcol, -1)
                    cv2.putText(frame, abbrev, (badge_x + 2, badge_y),
                                font, font_sm, (0, 0, 0), 1, cv2.LINE_AA)
                    badge_x += bw + 8

            # FOV wedge on frame
            if za.active and za.camera_fov is not None and za.confidence > 0.1:
                frame = self._draw_fov_wedge(frame, za.camera_fov, za.confidence)

        return frame

    def _draw_fov_wedge(
        self,
        frame: np.ndarray,
        fov: tuple,
        confidence: float,
        reach: int = 200,
    ) -> np.ndarray:
        """
        Draw a translucent wedge at the bottom of the frame showing
        which azimuth range a motion zone covers.
        """
        h, w = frame.shape[:2]
        az_min, az_max = fov

        # Map azimuth degrees to pixel x positions (camera FOV assumed ±30°)
        def az_to_x(az):
            return int(w * (az + 30) / 60)

        x_left  = max(0, az_to_x(az_min))
        x_right = min(w, az_to_x(az_max))
        cx      = (x_left + x_right) // 2

        pts = np.array([
            [x_left,  h],
            [x_right, h],
            [min(w, cx + reach // 3), h - reach],
            [max(0,  cx - reach // 3), h - reach],
        ], dtype=np.int32)

        alpha   = 0.15 + confidence * 0.15
        color   = (0, 80, 255) if confidence > 0.6 else (0, 200, 100)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        cv2.polylines(frame, [pts], True, color, 1, cv2.LINE_AA)

        return frame


    def _draw_motion_zones(self, frame: np.ndarray, zone_activity: Dict) -> np.ndarray:
        """
        Bottom-left zone activity strip + FOV column overlays.
        Each zone has a confidence bar (green→red) and active sensor badges.
        """
        h, w = frame.shape[:2]

        SENSOR_ICONS = {"pir": "PIR", "microwave": "MW", "acoustic": "ACS", "seismic": "SES"}

        bar_h   = 18
        bar_w   = 130
        margin  = 8
        start_y = h - margin - (bar_h + 4) * len(zone_activity) - 30

        overlay = frame.copy()

        for i, (zone_name, za) in enumerate(zone_activity.items()):
            y = start_y + i * (bar_h + 4)
            x = margin

            cv2.rectangle(overlay, (x, y), (x + bar_w, y + bar_h), (30, 30, 30), -1)

            conf_w = int(bar_w * za.confidence)
            r = int(255 * za.confidence)
            g = int(255 * (1.0 - za.confidence))
            bar_color = (0, g, r)
            if conf_w > 0:
                cv2.rectangle(overlay, (x, y), (x + conf_w, y + bar_h), bar_color, -1)

            border_col = (0, 0, 200) if za.active else (80, 80, 80)
            cv2.rectangle(overlay, (x, y), (x + bar_w, y + bar_h), border_col, 1)

            label = f"{zone_name[:10]}  {za.confidence:.0%}"
            cv2.putText(overlay, label, (x + 4, y + bar_h - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)

            badge_x = x + bar_w + 4
            for sid in za.active_sensors[:4]:
                stype = next((k for k in SENSOR_ICONS if k in sid.lower()), None)
                badge = SENSOR_ICONS.get(stype, sid[:3].upper())
                cv2.putText(overlay, badge, (badge_x, y + bar_h - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 220, 255), 1, cv2.LINE_AA)
                badge_x += 28

            # FOV column tint on main frame
            if za.active and za.camera_fov is not None:
                az_min, az_max = za.camera_fov
                px_min = int(w * ((az_min / 60.0) + 0.5))
                px_max = int(w * ((az_max / 60.0) + 0.5))
                px_min = max(0, min(w, px_min))
                px_max = max(0, min(w, px_max))
                fov_ov = frame.copy()
                cv2.rectangle(fov_ov, (px_min, 0), (px_max, h), bar_color, -1)
                cv2.addWeighted(fov_ov, 0.08, frame, 0.92, 0, frame)
                cv2.line(frame, (px_min, 0), (px_min, h), bar_color, 1)
                cv2.line(frame, (px_max, 0), (px_max, h), bar_color, 1)

        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        cv2.putText(frame, "MOTION ZONES", (margin, start_y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1, cv2.LINE_AA)
        return frame
