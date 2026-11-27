"""
manifest.py — minimal spot_manifest.json reader for the ros_link server.

Deliberately NOT roboclaw.embodied.embodiment.manifest.spot_loader: importing
that pulls in the whole embodiment package (arm/hand registries, serial/video
interfaces, ...) via its __init__.py chain, which the ros_bridge sidecar image
does not install (it only ships roboclaw/embodied/spot/, kept minimal on
purpose so it never re-grows the Python-version dependency conflicts that
motivated this sidecar in the first place). The two blocks read here
("spot.optitrack", "spot.safety") are tiny and stable, so a small local
duplicate is the lower-cost option — see spot_loader.load_optitrack_config /
load_safety_bounds for the canonical, full-featured version used elsewhere.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from roboclaw.embodied.spot.optitrack import OptiTrackConfig
from roboclaw.embodied.spot.safety_guard import SafetyBounds

_BUNDLED_DEFAULT = Path(__file__).parent / "default_spot_manifest.json"


def _load_manifest() -> dict:
    home = Path(os.environ.get("ROBOCLAW_HOME", "~/.roboclaw")).expanduser()
    manifest_path = home / "spot_manifest.json"
    if not manifest_path.exists():
        home.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(_BUNDLED_DEFAULT.read_text(encoding="utf-8"))
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def load_optitrack_config() -> OptiTrackConfig:
    cfg = _load_manifest().get("spot", {}).get("optitrack", {})
    return OptiTrackConfig(
        enabled=cfg.get("enabled", False),
        gripper_frame=cfg.get("gripper_frame", ""),
        object_frame=cfg.get("object_frame", ""),
        object_frames=dict(cfg.get("object_frames", {})),
        base_frame=cfg.get("base_frame", ""),
        position_tolerance_m=cfg.get("position_tolerance_m", 0.03),
        lookup_timeout_s=cfg.get("lookup_timeout_s", 2.0),
        settle_time_s=cfg.get("settle_time_s", 1.0),
        max_pipeline_retries=cfg.get("max_pipeline_retries", 2),
    )


def load_adherence_ok() -> float:
    """spot.localization.adherence_ok_pct (percent, default 60) as the fraction
    LocalizationMonitor compares against. Read once, when the bridge starts."""
    cfg = _load_manifest().get("spot", {}).get("localization", {})
    return float(cfg.get("adherence_ok_pct", 60.0)) / 100.0


def load_safety_bounds() -> SafetyBounds:
    cfg = _load_manifest().get("spot", {}).get("safety", {})
    return SafetyBounds(
        enabled=cfg.get("enabled", False),
        frame_id=cfg.get("frame_id", "map"),
        min_x=cfg.get("min_x", 0.0),
        max_x=cfg.get("max_x", 0.0),
        min_y=cfg.get("min_y", 0.0),
        max_y=cfg.get("max_y", 0.0),
    )
