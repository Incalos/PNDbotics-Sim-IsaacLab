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
_DDS_OBJECT_NAME: str = "pnd_hand"

_HAND_JOINT_NAMES: tuple[str, ...] = (
    "L_pinky_DIP_joint",
    "L_pinky_MCP_joint",
    "L_ring_DIP_joint",
    "L_ring_MCP_joint",
    "L_middle_DIP_joint",
    "L_middle_MCP_joint",
    "L_index_DIP_joint",
    "L_index_MCP_joint",
    "L_thumb_DIP_joint",
    "L_thumb_PIP_joint",
    "L_thumb_MCP_joint2",
    "L_thumb_MCP_joint1",
    "R_pinky_DIP_joint",
    "R_pinky_MCP_joint",
    "R_ring_DIP_joint",
    "R_ring_MCP_joint",
    "R_middle_DIP_joint",
    "R_middle_MCP_joint",
    "R_index_DIP_joint",
    "R_index_MCP_joint",
    "R_thumb_DIP_joint",
    "R_thumb_PIP_joint",
    "R_thumb_MCP_joint2",
    "R_thumb_MCP_joint1",
)
_N_HAND: int = len(_HAND_JOINT_NAMES)

_index_select = torch.index_select
_current_stream = torch.cuda.current_stream


class _PndHandState:

    __slots__ = (
        "_dds_obj",
        "_robot_data",
        "_device",
        "_batch",
        "_idx_1d",
        "_pos_buf",
        "_pos_buf_row0",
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
        self._pos_buf: torch.Tensor | None = None
        self._pos_buf_row0: torch.Tensor | None = None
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
                if hasattr(cand, "write_hand_state"):
                    obj = cand
                    break
        if obj is not None:
            self._dds_obj = obj
            reg_name = next((k for k, v in isaac_dds_manager.objects.items() if v is obj), "?")
            logger.info(f"【PND Hand State】 Bound to DDS object '{reg_name}'")
        return obj

    def _rebuild_index(self, robot_data_obj, device: torch.device) -> None:
        name_to_idx = {name: i for i, name in enumerate(robot_data_obj.joint_names)}
        self._idx_1d = torch.tensor([name_to_idx[n] for n in _HAND_JOINT_NAMES], dtype=torch.long, device=device)
        self._robot_data = robot_data_obj
        self._device = device
        self._batch = None
        self._pos_buf = self._pos_buf_row0 = None
        self._copy_stream = self._pin = self._pin_slot_data = self._evt = self._pending = None
        self._buf_i = 0

    def _rebuild_batch(self, batch: int, device: torch.device, dtype: torch.dtype) -> None:
        n = _N_HAND
        buf = torch.empty(batch, n, device=device, dtype=dtype)
        self._pos_buf = buf
        self._pos_buf_row0 = buf[0]

        is_cuda = device.type == "cuda"
        self._mode = _DDS_MODE if is_cuda else "sync"
        npin = _N_PIN if self._mode == "async" else 1

        self._pin = []
        self._pin_slot_data = []
        for _ in range(npin):
            b = torch.empty(n, device="cpu", dtype=torch.float32, pin_memory=is_cuda)
            self._pin.append(b)
            self._pin_slot_data.append({"joint_positions": b.numpy()})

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
                dds_obj.write_hand_state(self._pin_slot_data[other]["joint_positions"])
                pending[other] = False

            cs = self._copy_stream
            cs.wait_stream(_current_stream())
            with torch.cuda.stream(cs):
                self._pin[cur].copy_(self._pos_buf_row0, non_blocking=True)
            self._evt[cur].record(cs)
            pending[cur] = True
            self._buf_i = other
        else:
            self._pin[0].copy_(self._pos_buf_row0)
            dds_obj.write_hand_state(self._pin_slot_data[0]["joint_positions"])

    def __call__(self, env: "ManagerBasedRLEnv", enable_dds: bool = True) -> torch.Tensor:
        rd = self._robot_data
        if rd is None:
            rd = env.scene["robot"].data
            self._robot_data = rd

        joint_pos = rd.joint_pos
        device = joint_pos.device

        if self._device != device or self._idx_1d is None:
            self._rebuild_index(env.scene["robot"].data, device)
            joint_pos = self._robot_data.joint_pos

        batch = joint_pos.shape[0]
        if self._batch != batch:
            self._rebuild_batch(batch, device, joint_pos.dtype)

        _index_select(joint_pos, 1, self._idx_1d, out=self._pos_buf)

        if enable_dds and batch > 0:
            try:
                dds_obj = self._get_dds_obj()
                if dds_obj is not None:
                    self._export_dds(dds_obj)
            except Exception as e:
                logger.error(f"【PND Hand State】 DDS write error: {e}")

        return self._pos_buf


_state = _PndHandState()


def get_pnd_hand_joint_states(env: "ManagerBasedRLEnv", enable_dds: bool = True) -> torch.Tensor:
    return _state(env, enable_dds)
