from __future__ import annotations

import sys
import torch
from pathlib import Path
from loguru import logger
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "dds_communication"))
from dds_communication.dds_master import isaac_dds_manager

_DDS_MODE: str = "async"
_N_PIN: int = 2
_DDS_OBJECT_NAME: str = "adam_u"

_BODY_JOINT_NAMES: tuple[str, ...] = (
    "waistRoll",
    "waistPitch",
    "waistYaw",
    "neckYaw",
    "neckPitch",
    "shoulderPitch_Left",
    "shoulderRoll_Left",
    "shoulderYaw_Left",
    "elbow_Left",
    "wristYaw_Left",
    "wristPitch_Left",
    "wristRoll_Left",
    "shoulderPitch_Right",
    "shoulderRoll_Right",
    "shoulderYaw_Right",
    "elbow_Right",
    "wristYaw_Right",
    "wristPitch_Right",
    "wristRoll_Right",
)
_N_BODY: int = len(_BODY_JOINT_NAMES)
_N2: int = _N_BODY * 2
_N3: int = _N_BODY * 3

_index_select = torch.index_select
_current_stream = torch.cuda.current_stream


class _AdamUState:

    __slots__ = (
        "_dds_obj",
        "_robot_data",
        "_device",
        "_batch",
        "_idx_1d",
        "_combined_buf",
        "_combined_row0",
        "_pos_view",
        "_vel_view",
        "_torque_view",
        "_mode",
        "_copy_stream",
        "_pin",
        "_pin_slot_data",
        "_evt",
        "_pending",
        "_buf_i",
    )

    def __init__(self) -> None:
        self._dds_obj = None
        self._robot_data = None
        self._device: torch.device | None = None
        self._batch: int | None = None
        self._idx_1d: torch.Tensor | None = None
        self._combined_buf: torch.Tensor | None = None
        self._combined_row0: torch.Tensor | None = None
        self._pos_view: torch.Tensor | None = None
        self._vel_view: torch.Tensor | None = None
        self._torque_view: torch.Tensor | None = None
        self._mode: str = "sync"
        self._copy_stream: torch.cuda.Stream | None = None
        self._pin: list[torch.Tensor] | None = None
        self._pin_slot_data: list[dict] | None = None
        self._evt: list[torch.cuda.Event] | None = None
        self._pending: list[bool] | None = None
        self._buf_i: int = 0

    def _get_dds_obj(self):
        if self._dds_obj is not None:
            return self._dds_obj
        obj = isaac_dds_manager.objects.get(_DDS_OBJECT_NAME)
        if obj is None:
            for cand in isaac_dds_manager.objects.values():
                if hasattr(cand, "write_robot_state"):
                    obj = cand
                    break
        if obj is not None:
            self._dds_obj = obj
            reg_name = next((k for k, v in isaac_dds_manager.objects.items() if v is obj), "?")
            logger.info(f"【Adam_U State】 Bound to DDS object '{reg_name}'")
        return obj

    def _rebuild_index(self, robot_data_obj, device: torch.device) -> None:
        name_to_idx = {name: i for i, name in enumerate(robot_data_obj.joint_names)}
        self._idx_1d = torch.tensor([name_to_idx[n] for n in _BODY_JOINT_NAMES], dtype=torch.long, device=device)
        self._robot_data = robot_data_obj
        self._device = device
        self._batch = None
        self._combined_buf = self._combined_row0 = None
        self._pos_view = self._vel_view = self._torque_view = None
        self._copy_stream = self._pin = self._pin_slot_data = self._evt = self._pending = None
        self._buf_i = 0

    def _rebuild_batch(self, batch: int, device: torch.device, dtype: torch.dtype) -> None:
        n = _N_BODY
        buf = torch.empty(batch, _N3, device=device, dtype=dtype)
        self._combined_buf = buf
        self._combined_row0 = buf[0]
        self._pos_view = buf[:, :n]
        self._vel_view = buf[:, n:_N2]
        self._torque_view = buf[:, _N2:]

        is_cuda = device.type == "cuda"
        self._mode = _DDS_MODE if is_cuda else "sync"
        npin = _N_PIN if self._mode == "async" else 1

        self._pin = []
        self._pin_slot_data = []
        for _ in range(npin):
            b = torch.empty(_N3, device="cpu", dtype=torch.float32, pin_memory=is_cuda)
            nb = b.numpy()
            self._pin.append(b)
            self._pin_slot_data.append(
                {
                    "joint_positions": nb[:n],
                    "joint_velocities": nb[n:_N2],
                    "joint_torques": nb[_N2:],
                }
            )

        if self._mode == "async":
            self._copy_stream = torch.cuda.Stream(device=device)
            self._evt = [torch.cuda.Event() for _ in range(npin)]
            self._pending = [False] * npin
        else:
            self._copy_stream = None
            self._evt = None
            self._pending = None

        self._buf_i = 0
        self._batch = batch

    def _export_dds(self, dds_obj) -> None:
        if self._mode == "async":
            cur = self._buf_i
            other = 1 - cur
            pending = self._pending
            if pending[other]:
                evt_other = self._evt[other]
                if not evt_other.query():
                    evt_other.synchronize()
                d = self._pin_slot_data[other]
                dds_obj.write_robot_state(d["joint_positions"], d["joint_velocities"], d["joint_torques"])
                pending[other] = False

            cs = self._copy_stream
            cs.wait_stream(_current_stream())
            with torch.cuda.stream(cs):
                self._pin[cur].copy_(self._combined_row0, non_blocking=True)
            self._evt[cur].record(cs)
            pending[cur] = True
            self._buf_i = other
        else:
            self._pin[0].copy_(self._combined_row0)
            d = self._pin_slot_data[0]
            dds_obj.write_robot_state(d["joint_positions"], d["joint_velocities"], d["joint_torques"])

    def __call__(self, env: "ManagerBasedRLEnv", enable_dds: bool = True) -> torch.Tensor:
        rd = self._robot_data
        if rd is None:
            rd = env.scene["robot"].data
            self._robot_data = rd

        joint_pos = rd.joint_pos
        device = joint_pos.device

        if self._device != device or self._idx_1d is None:
            self._rebuild_index(env.scene["robot"].data, device)
            rd = self._robot_data
            joint_pos = rd.joint_pos

        batch = joint_pos.shape[0]
        if self._batch != batch:
            self._rebuild_batch(batch, device, joint_pos.dtype)

        idx = self._idx_1d
        _index_select(joint_pos, 1, idx, out=self._pos_view)
        _index_select(rd.joint_vel, 1, idx, out=self._vel_view)
        _index_select(rd.applied_torque, 1, idx, out=self._torque_view)

        if enable_dds and batch > 0:
            try:
                dds_obj = self._get_dds_obj()
                if dds_obj is not None:
                    self._export_dds(dds_obj)
            except Exception as e:
                logger.error(f"【Adam_U State】 DDS write error: {e}")

        return self._combined_buf


_state = _AdamUState()


def get_robot_body_joint_states(env: "ManagerBasedRLEnv", enable_dds: bool = True) -> torch.Tensor:
    return _state(env, enable_dds)
