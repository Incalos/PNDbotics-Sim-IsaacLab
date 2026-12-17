from __future__ import annotations

import sys
import isaaclab.sim as sim_utils

from pathlib import Path
from isaaclab.sensors import CameraCfg

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from sim_main import CONFIG

ADAM_U_HEAD_CAMERA_CFG = CameraCfg(
    prim_path="{ENV_REGEX_NS}/Robot/neckPitch/head_camera",
    update_period=1 / CONFIG.get("cameras", {}).get("head_camera", {}).get("fps", 30),
    height=CONFIG.get("cameras", {}).get("head_camera", {}).get("height", 720),
    width=CONFIG.get("cameras", {}).get("head_camera", {}).get("width", 1280),
    data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=7.6,
        focus_distance=400.0,
        horizontal_aperture=20.0,
        clipping_range=(0.1, 1.0e5),
    ),
    offset=CameraCfg.OffsetCfg(
        pos=(0.01, 0.0, 0.0),
        rot=(0.5, 0.5, -0.5, -0.5),
        convention="opengl",
    ),
)

ADAM_U_LEFT_WRIST_CAMERA_CFG = CameraCfg(
    prim_path="{ENV_REGEX_NS}/Robot/wristRollLeft/left_wrist_camera",
    update_period=1 / CONFIG.get("cameras", {}).get("left_wrist_camera", {}).get("fps", 30),
    height=CONFIG.get("cameras", {}).get("left_wrist_camera", {}).get("height", 480),
    width=CONFIG.get("cameras", {}).get("left_wrist_camera", {}).get("width", 640),
    data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=12.0,
        focus_distance=400.0,
        horizontal_aperture=20.0,
        clipping_range=(0.1, 1.0e5),
    ),
    offset=CameraCfg.OffsetCfg(
        pos=(0.15, 0.0, 0.02),
        rot=(0.65328, -0.2706, 0.2706, -0.65328),
        convention="opengl",
    ),
)

ADAM_U_RIGHT_WRIST_CAMERA_CFG = CameraCfg(
    prim_path="{ENV_REGEX_NS}/Robot/wristRollRight/right_wrist_camera",
    update_period=1 / CONFIG.get("cameras", {}).get("right_wrist_camera", {}).get("fps", 30),
    height=CONFIG.get("cameras", {}).get("right_wrist_camera", {}).get("height", 480),
    width=CONFIG.get("cameras", {}).get("right_wrist_camera", {}).get("width", 640),
    data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=12.0,
        focus_distance=400.0,
        horizontal_aperture=20.0,
        clipping_range=(0.1, 1.0e5),
    ),
    offset=CameraCfg.OffsetCfg(
        pos=(0.15, 0.0, 0.02),
        rot=(0.65328, -0.2706, 0.2706, -0.65328),
        convention="opengl",
    ),
)
