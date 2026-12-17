from __future__ import annotations

import numpy as np

from loguru import logger
from .dds_base import DDSObject
from typing import Any, Dict, Optional
from pndbotics_sdk_py.idl.default import pnd_adam_msg_dds__LowState_
from pndbotics_sdk_py.idl.pnd_adam.msg.dds_ import LowState_, LowCmd_
from pndbotics_sdk_py.core.channel import ChannelPublisher, ChannelSubscriber


class AdamURobotDDS(DDSObject):

    def __init__(self, cfg: Dict[str, Any], node_name: str = "Adam_U DDS Node"):
        if hasattr(self, "_initialized"):
            return
        self._initialized = True

        super().__init__(cfg, node_name)
        self.cfg = cfg

        self.n_motors: int = len(cfg.get("robot", {}).get("body_joints", []))
        initial_pose = cfg.get("robot", {}).get("initial_pose", {})
        self.use_fix_waist: bool = bool(cfg.get("fix_waist", False))
        self.use_fix_neck: bool = bool(cfg.get("fix_neck", False))
        self.fix_waist = np.array(
            [initial_pose.get(k, 0.0) for k in ("waistRoll", "waistPitch", "waistYaw")],
            dtype=np.float32,
        )
        self.fix_neck = np.array(
            [initial_pose.get(k, 0.0) for k in ("neckYaw", "neckPitch")],
            dtype=np.float32,
        )
        self._waist_slice = slice(0, 3)
        self._neck_slice = slice(3, 5)

        n = self.n_motors
        self.low_state = pnd_adam_msg_dds__LowState_(n)
        self._motor_states = self.low_state.motor_state

        self.setup_input_shared_memory(
            input_shm_name="adam_u_state",
            input_schema_definition={
                "joint_positions": (np.dtype(np.float32), (n,)),
                "joint_velocities": (np.dtype(np.float32), (n,)),
                "joint_torques": (np.dtype(np.float32), (n,)),
            },
        )

        self.setup_output_shared_memory(
            output_shm_name="adam_u_cmd",
            output_schema_definition={
                "mode_pr": (np.dtype(np.int32), (1,)),
                "motor_cmd.positions": (np.dtype(np.float32), (n,)),
                "motor_cmd.velocities": (np.dtype(np.float32), (n,)),
                "motor_cmd.torques": (np.dtype(np.float32), (n,)),
                "motor_cmd.kp": (np.dtype(np.float32), (n,)),
                "motor_cmd.kd": (np.dtype(np.float32), (n,)),
            },
        )

        self.cmd_pos = np.empty(n, dtype=np.float32)
        self.cmd_vel = np.empty(n, dtype=np.float32)
        self.cmd_tau = np.empty(n, dtype=np.float32)
        self.cmd_kp = np.empty(n, dtype=np.float32)
        self.cmd_kd = np.empty(n, dtype=np.float32)
        self._mode_pr_arr = np.zeros(1, dtype=np.int32)

        self._cmd_data: Dict[str, np.ndarray] = {
            "mode_pr": self._mode_pr_arr,
            "motor_cmd.positions": self.cmd_pos,
            "motor_cmd.velocities": self.cmd_vel,
            "motor_cmd.torques": self.cmd_tau,
            "motor_cmd.kp": self.cmd_kp,
            "motor_cmd.kd": self.cmd_kd,
        }

        logger.info(f"【{self.node_name}】 Robot DDS initialized ({n} motors)")

    def setup_publisher(self) -> bool:
        try:
            dds_cfg = self._dds_cfg
            topic_name = dds_cfg.get("lowstate_topic", "/lowstate")
            ns = self._dds_ns
            if not topic_name.startswith("rt"):
                topic_name = f"rt{ns}{topic_name}"
            self.publisher = ChannelPublisher(topic_name, LowState_)
            self.publisher.Init()
            self._publisher_write = self.publisher.Write
            logger.info(f"【{self.node_name}】 Publisher ready: {topic_name}")
            self.publishing = True
            return True
        except Exception as e:
            logger.error(f"【{self.node_name}】 Publisher init failed: {e}")
            self.publishing = False
            return False

    def dds_publisher(self) -> None:
        data = self._input_slot.read()
        if data is None:
            return
        pos: np.ndarray = data["joint_positions"]
        vel: np.ndarray = data["joint_velocities"]
        tau: np.ndarray = data["joint_torques"]

        if self.use_fix_waist:
            pos[self._waist_slice] = self.fix_waist
        if self.use_fix_neck:
            pos[self._neck_slice] = self.fix_neck

        motor_states = self._motor_states
        for i in range(self.n_motors):
            ms = motor_states[i]
            ms.q = pos[i]
            ms.dq = vel[i]
            ms.tau_est = tau[i]
        self.low_state.tick += 1
        self._publisher_write(self.low_state)

    def setup_subscriber(self) -> bool:
        try:
            dds_cfg = self._dds_cfg
            topic_name = dds_cfg.get("lowcmd_topic", "/lowcmd")
            ns = self._dds_ns
            if not topic_name.startswith("rt"):
                topic_name = f"rt{ns}{topic_name}"
            self.subscriber = ChannelSubscriber(topic_name, LowCmd_)
            self.subscriber.Init(self.dds_subscriber, 32)
            logger.info(f"【{self.node_name}】 Subscriber ready: {topic_name}")
            self.subscribing = True
            return True
        except Exception as e:
            logger.error(f"【{self.node_name}】 Subscriber init failed: {e}")
            self.subscribing = False
            return False

    def dds_subscriber(self, msg: LowCmd_) -> None:
        motor_cmd = msg.motor_cmd

        cmd_pos = self.cmd_pos
        cmd_vel = self.cmd_vel
        cmd_tau = self.cmd_tau
        cmd_kp = self.cmd_kp
        cmd_kd = self.cmd_kd

        for i, mc in enumerate(motor_cmd):
            cmd_pos[i] = mc.q
            cmd_vel[i] = mc.dq
            cmd_tau[i] = mc.tau
            cmd_kp[i] = mc.kp
            cmd_kd[i] = mc.kd

        if self.use_fix_waist:
            cmd_pos[self._waist_slice] = self.fix_waist
        if self.use_fix_neck:
            cmd_pos[self._neck_slice] = self.fix_neck

        self._mode_pr_arr[0] = msg.mode_pr
        self._output_slot.write(self._cmd_data)

    def get_robot_command(self) -> Optional[Dict[str, Any]]:
        return self._output_slot.read()

    def write_robot_state(self, joint_positions: np.ndarray, joint_velocities: np.ndarray, joint_torques: np.ndarray) -> None:
        self._input_slot.write(
            {
                "joint_positions": joint_positions,
                "joint_velocities": joint_velocities,
                "joint_torques": joint_torques,
            }
        )
