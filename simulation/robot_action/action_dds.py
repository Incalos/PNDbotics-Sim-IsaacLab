from __future__ import annotations

import numpy as np
import torch

from loguru import logger
from typing import Any, Dict, Optional, Tuple

from .action_base import ActionBase
from dds_communication.pnd_hand_dds import PNDHandDDS
from dds_communication.adam_u_dds import AdamURobotDDS
from dds_communication.dds_master import DDSManager
from pndbotics_sdk_py.core.channel import ChannelFactoryInitialize


class ActionDDS(ActionBase):

    _POS_KEY = "motor_cmd.positions"

    def __init__(self, env, cfg: Dict[str, Any], dds_manager: DDSManager, name: str = "Action DDS") -> None:
        super().__init__(name=name, env=env, cfg=cfg)

        self.dds_manager = dds_manager
        self.use_robot = self.use_hand = ""

        ChannelFactoryInitialize(cfg.get("dds", {}).get("domain_id", 0), "lo")

        if cfg.get("robot_type", "") == "adam_u":
            adam_u_robot = AdamURobotDDS(cfg=cfg)
            self.dds_manager.register_object("adam_u", adam_u_robot)
            self.use_robot = "adam_u"

        if cfg.get("hand_type", "") == "pnd_hand":
            pnd_hand = PNDHandDDS(cfg=cfg)
            self.dds_manager.register_object("pnd_hand", pnd_hand)
            self.use_hand = "pnd_hand"

        robot_cfg = cfg.get("robot", {})
        self._body_joints = list(robot_cfg.get("body_joints", []))
        self._hand_joints = list(robot_cfg.get("hand_joints", []))

        self._default_joint_pos = robot_cfg.get("initial_pose", {})

        self._scale = float(robot_cfg.get("action_scale", 1.0))
        self._inv_scale = 1.0 / self._scale
        self._scale_is_unit = self._inv_scale == 1.0

        self.n_body = 0
        self.n_hand = 0

        self._is_cuda = self.device.type == "cuda"

        self._robot_obj = None
        self._hand_obj = None
        self._get_robot_command = None
        self._get_hand_command = None

        self._body_idx: Optional[torch.Tensor] = None
        self._hand_idx: Optional[torch.Tensor] = None
        self._body_slice: Optional[Tuple[int, int]] = None
        self._hand_slice: Optional[Tuple[int, int]] = None

        self._tmp_body: Optional[torch.Tensor] = None
        self._tmp_hand: Optional[torch.Tensor] = None
        self._stage_body: Optional[torch.Tensor] = None
        self._stage_hand: Optional[torch.Tensor] = None
        self._stage_body_np: Optional[np.ndarray] = None
        self._stage_hand_np: Optional[np.ndarray] = None

        self._offset_body_np: Optional[np.ndarray] = None
        self._offset_hand_np: Optional[np.ndarray] = None

    @staticmethod
    def _as_slice(idx: torch.Tensor) -> Optional[Tuple[int, int]]:
        n = int(idx.numel())
        if n == 0:
            return None
        cpu = idx.to("cpu")
        start = int(cpu[0].item())
        ref = torch.arange(start, start + n, dtype=cpu.dtype)
        if torch.equal(cpu, ref):
            return start, n
        return None

    def _build_offset(self, joints) -> np.ndarray:
        dp = self._default_joint_pos
        return np.fromiter(
            (float(dp.get(name, 0.0)) for name in joints),
            dtype=np.float32,
            count=len(joints),
        )

    def _prepare(self, joints, joint_to_index):
        idx = self._build_index(joints, joint_to_index)
        n = int(idx.numel())
        slc = self._as_slice(idx)
        stage = torch.empty(n, dtype=torch.float32, pin_memory=self._is_cuda)
        stage_np = stage.numpy()
        offset_np = self._build_offset(joints)
        if self._is_cuda and slc is None:
            tmp = torch.empty(n, dtype=torch.float32, device=self.device)
        elif not self._is_cuda:
            tmp = stage
        else:
            tmp = None
        return idx, n, slc, stage, stage_np, tmp, offset_np

    def setup(self) -> bool:
        env_order = self._resolve_env_joint_order()
        if not env_order:
            logger.error(f"【{self.name}】 Env joint order empty; setup failed")
            return False

        joint_to_index = {n: i for i, n in enumerate(env_order)}

        have_robot = False
        have_hand = False

        if self.use_robot == "adam_u":
            self._robot_obj = self.dds_manager.get_object("adam_u")
            if self._robot_obj is None:
                logger.warning(f"【{self.name}】 robot_type=adam_u but 'adam_u' not registered in DDS manager")
            elif self._body_joints:
                (
                    self._body_idx,
                    self.n_body,
                    self._body_slice,
                    self._stage_body,
                    self._stage_body_np,
                    self._tmp_body,
                    self._offset_body_np,
                ) = self._prepare(self._body_joints, joint_to_index)
                self._get_robot_command = self._robot_obj.get_robot_command
                have_robot = True

        if self.use_hand == "pnd_hand":
            self._hand_obj = self.dds_manager.get_object("pnd_hand")
            if self._hand_obj is None:
                logger.warning(f"【{self.name}】 hand_type=pnd_hand but 'pnd_hand' not registered in DDS manager")
            elif self._hand_joints:
                (
                    self._hand_idx,
                    self.n_hand,
                    self._hand_slice,
                    self._stage_hand,
                    self._stage_hand_np,
                    self._tmp_hand,
                    self._offset_hand_np,
                ) = self._prepare(self._hand_joints, joint_to_index)
                self._get_hand_command = self._hand_obj.get_hand_command
                have_hand = True

        if not (have_robot or have_hand):
            logger.error(f"【{self.name}】 No DDS robot/hand source available; setup failed")
            return False

        logger.info(f"【{self.name}】 ActionDDS ready (body={self.n_body}, hand={self.n_hand}, " f"env_actions={self.num_actions}, scale={self._scale})")
        return True

    def _apply(self, full_action, pos, idx, slc, stage, stage_np, tmp, offset_np) -> None:
        np.subtract(pos, offset_np, out=stage_np, casting="unsafe")
        if not self._scale_is_unit:
            stage_np *= self._inv_scale
        if self._is_cuda:
            if slc is not None:
                full_action.narrow(0, slc[0], slc[1]).copy_(stage, non_blocking=True)
            else:
                tmp.copy_(stage, non_blocking=True)
                full_action.index_copy_(0, idx, tmp)
        elif slc is not None:
            full_action.narrow(0, slc[0], slc[1]).copy_(stage)
        else:
            full_action.index_copy_(0, idx, stage)

    def compose(self, full_action: torch.Tensor) -> None:
        if self._get_robot_command is not None:
            cmd = self._get_robot_command()
            if cmd is not None:
                pos = cmd.get(self._POS_KEY)
                if pos is not None:
                    self._apply(
                        full_action,
                        pos,
                        self._body_idx,
                        self._body_slice,
                        self._stage_body,
                        self._stage_body_np,
                        self._tmp_body,
                        self._offset_body_np,
                    )

        if self._get_hand_command is not None:
            cmd = self._get_hand_command()
            if cmd is not None:
                pos = cmd.get(self._POS_KEY)
                if pos is not None:
                    self._apply(
                        full_action,
                        pos,
                        self._hand_idx,
                        self._hand_slice,
                        self._stage_hand,
                        self._stage_hand_np,
                        self._tmp_hand,
                        self._offset_hand_np,
                    )

    def stop(self) -> None:
        self.dds_manager.stop_all_communication()
        self._robot_obj = None
        self._hand_obj = None
        self._get_robot_command = None
        self._get_hand_command = None
