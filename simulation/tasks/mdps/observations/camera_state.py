from __future__ import annotations

import sys
import torch
from pathlib import Path
from loguru import logger
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import SceneEntityCfg

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "camera_stream"))
from camera_stream.camera_master import isaac_camera_manager

_DDS_MODE: str = "async"
_N_PIN: int = 2

_current_stream = torch.cuda.current_stream
_uint8 = torch.uint8


class _CameraState:

    __slots__ = (
        "_name",
        "_cam_obj",
        "_write_frame",
        "_device",
        "_height",
        "_width",
        "_mode",
        "_bgr_buf",
        "_flat_view",
        "_copy_stream",
        "_pin",
        "_pin_view",
        "_evt",
        "_pending",
        "_buf_i",
    )

    def __init__(self, name: str) -> None:
        self._name = name
        self._cam_obj = None
        self._write_frame = None
        self._device: torch.device | None = None
        self._height: int = 0
        self._width: int = 0
        self._mode: str = "sync"
        self._bgr_buf: torch.Tensor | None = None
        self._flat_view: torch.Tensor | None = None
        self._copy_stream: torch.cuda.Stream | None = None
        self._pin: list[torch.Tensor] | None = None
        self._pin_view: list | None = None
        self._evt: list[torch.cuda.Event] | None = None
        self._pending: list[bool] | None = None
        self._buf_i: int = 0

    def _get_cam_obj(self):
        if self._cam_obj is not None:
            return self._cam_obj
        obj = isaac_camera_manager.objects.get(self._name)
        if obj is not None:
            self._cam_obj = obj
            self._write_frame = obj.write_frame
            logger.info(f"【Camera State】 Bound to camera object '{self._name}'")
        return obj

    def _rebuild(self, height: int, width: int, channels: int, device: torch.device) -> None:
        self._height = height
        self._width = width
        self._device = device

        self._bgr_buf = torch.empty(height, width, channels, device=device, dtype=_uint8)
        self._flat_view = self._bgr_buf.contiguous().view(-1)

        is_cuda = device.type == "cuda"
        self._mode = _DDS_MODE if is_cuda else "sync"
        npin = _N_PIN if self._mode == "async" else 1

        total = height * width * channels
        self._pin = []
        self._pin_view = []
        for _ in range(npin):
            buf = torch.empty(total, dtype=_uint8, device="cpu", pin_memory=is_cuda)
            self._pin.append(buf)
            self._pin_view.append(buf.numpy().reshape(height, width, channels))

        if self._mode == "async":
            self._copy_stream = torch.cuda.Stream(device=device)
            self._evt = [torch.cuda.Event() for _ in range(npin)]
            self._pending = [False] * npin
        else:
            self._copy_stream = None
            self._evt = None
            self._pending = None

        self._buf_i = 0

    def _export(self, rgb: torch.Tensor) -> None:
        if rgb.shape[-1] > 3:
            rgb = rgb[..., :3]

        if rgb.dtype != _uint8:
            rgb = rgb.clamp(0, 255).to(_uint8)

        h, w, c = rgb.shape
        device = rgb.device

        if self._height != h or self._width != w or self._device != device:
            self._rebuild(h, w, c, device)

        bgr = self._bgr_buf
        bgr[..., 0] = rgb[..., 2]
        bgr[..., 1] = rgb[..., 1]
        bgr[..., 2] = rgb[..., 0]

        flat = bgr.contiguous().view(-1)

        if self._mode == "async":
            cur = self._buf_i
            other = 1 - cur
            pending = self._pending

            if pending[other]:
                evt_other = self._evt[other]
                if not evt_other.query():
                    evt_other.synchronize()
                self._write_frame(self._pin_view[other])
                pending[other] = False

            cs = self._copy_stream
            cs.wait_stream(_current_stream())
            with torch.cuda.stream(cs):
                self._pin[cur].copy_(flat, non_blocking=True)
            self._evt[cur].record(cs)
            pending[cur] = True
            self._buf_i = other
        else:
            self._pin[0].copy_(flat)
            self._write_frame(self._pin_view[0])

    def __call__(self, env: "ManagerBasedEnv", sensor_cfg: "SceneEntityCfg") -> torch.Tensor:
        sensor = env.scene.sensors[self._name]
        rgb = sensor.data.output["rgb"]

        cam = self._get_cam_obj()
        if cam is not None:
            try:
                frame = rgb[0] if rgb.ndim == 4 else rgb
                self._export(frame)
            except Exception as e:
                logger.error(f"【Camera State】 '{self._name}' export error: {e}")

        return rgb.view(rgb.shape[0], -1) if rgb.ndim == 4 else rgb.view(1, -1)


_states: dict[str, _CameraState] = {}


def get_camera_image(env: "ManagerBasedEnv", sensor_cfg: "SceneEntityCfg") -> torch.Tensor:
    name = sensor_cfg.name
    state = _states.get(name)
    if state is None:
        state = _CameraState(name)
        _states[name] = state
    return state(env, sensor_cfg)
