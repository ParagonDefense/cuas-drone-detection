"""
Sensor fusion layer.

Associates radar targets and motion sensor events with visual tracks,
boosts fused confidence, and produces a unified threat picture.
"""
from __future__ import annotations
import math
import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

from tracking.tracker import Track
from sensors.radar import RadarTarget


@dataclass
class FusedTrack:
    """Unified output from the fusion layer, consumed by Alerter + Visualizer."""
    track_id: str
    source: str                 # "visual", "radar", "fused"
    class_name: str
    confidence: float
    bbox: Optional[Tuple[int, int, int, int]]
    trajectory: list = field(default_factory=list)
    radar_target: Optional[RadarTarget] = None
    range_m: Optional[float] = None
    velocity_mps: Optional[float] = None
    azimuth_deg: Optional[float] = None
    elevation_deg: Optional[float] = None
    modality: str = "rgb"
    confirmed: bool = False
    motion_confidence: float = 0.0
    motion_zone: Optional[str] = None
    motion_sensors: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    def is_threat(self) -> bool:
        return self.class_name in ("drone", "fpv", "uav")


class SensorFuser:
    def __init__(self, cfg: dict = None):
        cfg = cfg or {}
        self.enabled          = cfg.get("enabled", True)
        self.gate_m           = cfg.get("radar_visual_gate_m", 50)
        self.conf_boost       = cfg.get("confidence_boost", 0.15)
        self.radar_only_alert = cfg.get("radar_only_alert", True)
        self.motion_boost     = cfg.get("motion_confidence_boost", 0.10)

    def fuse(
        self,
        tracks: Dict[str, List[Track]],
        radar_targets: List[RadarTarget],
        zone_activity: Optional[Dict] = None,
    ) -> List[FusedTrack]:
        fused: List[FusedTrack] = []
        matched_radar_ids = set()
        zone_activity = zone_activity or {}

        # ── Convert visual tracks to FusedTrack ───────────────────────────
        for modality, trk_list in tracks.items():
            for trk in trk_list:
                ft = FusedTrack(
                    track_id=f"{modality}_{trk.track_id}",
                    source="visual",
                    class_name=trk.class_name,
                    confidence=trk.confidence,
                    bbox=trk.bbox,
                    trajectory=list(trk.trajectory),
                    modality=modality,
                    confirmed=trk.confirmed,
                )

                # ── Radar association ──────────────────────────────────────
                if self.enabled and radar_targets:
                    best_rt, dist = self._nearest_radar(trk, radar_targets)
                    if best_rt and dist < self.gate_m:
                        ft.source              = "fused"
                        ft.confidence          = min(1.0, ft.confidence + self.conf_boost)
                        ft.radar_target        = best_rt
                        ft.range_m             = best_rt.range_m
                        ft.velocity_mps        = best_rt.velocity_mps
                        ft.azimuth_deg         = best_rt.azimuth_deg
                        ft.elevation_deg       = best_rt.elevation_deg
                        trk.radar_corroborated = True
                        matched_radar_ids.add(best_rt.track_id)

                # ── Motion sensor corroboration ────────────────────────────
                if zone_activity:
                    best_zone, zone_conf = self._best_motion_zone(trk, zone_activity)
                    if zone_conf > 0.1:
                        ft.motion_confidence = zone_conf
                        ft.motion_zone       = best_zone
                        if best_zone and best_zone in zone_activity:
                            ft.motion_sensors = list(
                                zone_activity[best_zone].active_sensors
                            )
                        boost = zone_conf * self.motion_boost
                        ft.confidence = min(1.0, ft.confidence + boost)
                        if ft.source == "visual":
                            ft.source = "fused"

                fused.append(ft)

        # ── Radar-only targets ─────────────────────────────────────────────
        if self.enabled and self.radar_only_alert:
            for rt in radar_targets:
                if rt.track_id in matched_radar_ids:
                    continue
                cls = "drone" if rt.velocity_mps > 5.0 else "other"
                conf = min(1.0, rt.confidence * 0.7)

                # Boost radar-only if motion sensors also active
                if zone_activity:
                    max_mconf = max(
                        (za.confidence for za in zone_activity.values() if za.active),
                        default=0.0,
                    )
                    conf = min(1.0, conf + max_mconf * self.motion_boost)

                ft = FusedTrack(
                    track_id=f"radar_{rt.track_id}",
                    source="radar",
                    class_name=cls,
                    confidence=conf,
                    bbox=None,
                    radar_target=rt,
                    range_m=rt.range_m,
                    velocity_mps=rt.velocity_mps,
                    azimuth_deg=rt.azimuth_deg,
                    elevation_deg=rt.elevation_deg,
                    confirmed=True,
                )
                fused.append(ft)

        return fused

    @staticmethod
    def _best_motion_zone(
        trk: Track,
        zone_activity: Dict,
    ) -> Tuple[Optional[str], float]:
        """
        Find the zone with the highest confidence that overlaps the track's
        camera azimuth estimate. Falls back to global max if no FOV data.
        """
        az_approx = (trk.cx / 1280 - 0.5) * 60.0   # rough camera azimuth

        best_zone = None
        best_conf = 0.0

        for zone_name, za in zone_activity.items():
            if not za.active or za.confidence <= 0:
                continue
            if za.camera_fov is not None:
                az_min, az_max = za.camera_fov
                if not (az_min <= az_approx <= az_max):
                    continue
            if za.confidence > best_conf:
                best_conf = za.confidence
                best_zone = zone_name

        return best_zone, best_conf

    @staticmethod
    def _nearest_radar(
        trk: Track,
        radar_targets: List[RadarTarget],
    ) -> Tuple[Optional[RadarTarget], float]:
        best_rt   = None
        best_dist = float("inf")
        az_approx = (trk.cx / 1280 - 0.5) * 60.0

        for rt in radar_targets:
            d_az = abs(rt.azimuth_deg - az_approx)
            if d_az > 180:
                d_az = 360 - d_az
            dist_approx = rt.range_m * math.radians(d_az)
            if dist_approx < best_dist:
                best_dist = dist_approx
                best_rt   = rt

        return best_rt, best_dist
