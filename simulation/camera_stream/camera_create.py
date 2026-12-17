from __future__ import annotations

from typing import Any, Dict, List
from .camera_isaacsim import CameraIsaacSim
from .camera_master import isaac_camera_manager, CameraManager


def _collect_camera_names(cfg: Dict[str, Any]) -> List:
    names = []
    seen = set()
    for section in ("zmq", "webrtc"):
        block = cfg.get(section, {})
        for key, value in block.items():
            if not isinstance(value, dict):
                continue
            if "zmq_port" not in value and "webrtc_port" not in value:
                continue
            if key not in seen:
                seen.add(key)
                names.append(key)
    return names


def create_camera_objects(cfg: Dict[str, Any]) -> CameraManager:
    source = cfg.get("camera_type", "isaacsim")
    if source == "isaacsim":
        for name in _collect_camera_names(cfg):
            camera = CameraIsaacSim(camera_name=name, cfg=cfg)
            if not (camera.enable_zmq or camera.enable_webrtc):
                continue
            isaac_camera_manager.register_object(name, camera)
    return isaac_camera_manager
