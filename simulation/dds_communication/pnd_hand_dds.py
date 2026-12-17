from __future__ import annotations

import numpy as np

from numba import njit
from loguru import logger
from .dds_base import DDSObject
from typing import Any, Dict, Optional
from pndbotics_sdk_py.idl.default import pnd_adam_msg_dds__HandState_
from pndbotics_sdk_py.idl.pnd_adam.msg.dds_ import HandState_, HandCmd_
from pndbotics_sdk_py.core.channel import ChannelPublisher, ChannelSubscriber


@njit(cache=True, fastmath=True, nogil=True)
def forward_transform_12to24(cmd12: np.ndarray, out24: np.ndarray) -> None:
    s0 = 0.0016
    s2 = 0.001
    s4 = 0.0005

    v = cmd12[0]
    out24[0] = s0 * v
    out24[1] = s0 * v
    v = cmd12[1]
    out24[2] = s0 * v
    out24[3] = s0 * v
    v = cmd12[2]
    out24[4] = s0 * v
    out24[5] = s0 * v
    v = cmd12[3]
    out24[6] = s0 * v
    out24[7] = s0 * v

    v = cmd12[4]
    out24[8] = s2 * v
    out24[9] = s2 * v
    out24[10] = s4 * v

    v = cmd12[5]
    out24[11] = s2 * v

    v = cmd12[6]
    out24[12] = s0 * v
    out24[13] = s0 * v
    v = cmd12[7]
    out24[14] = s0 * v
    out24[15] = s0 * v
    v = cmd12[8]
    out24[16] = s0 * v
    out24[17] = s0 * v
    v = cmd12[9]
    out24[18] = s0 * v
    out24[19] = s0 * v

    v = cmd12[10]
    out24[20] = s2 * v
    out24[21] = s2 * v
    out24[22] = s4 * v

    v = cmd12[11]
    out24[23] = s2 * v


@njit(cache=True, fastmath=True, nogil=True)
def inverse_transform_24to12_quantized(pos24: np.ndarray, out12: np.ndarray) -> None:
    c625 = 625.0
    c1000 = 1000.0

    v = c625 * pos24[0]
    out12[0] = np.int32(0) if v <= 0.0 else np.int32(v + 0.5)
    v = c625 * pos24[2]
    out12[1] = np.int32(0) if v <= 0.0 else np.int32(v + 0.5)
    v = c625 * pos24[4]
    out12[2] = np.int32(0) if v <= 0.0 else np.int32(v + 0.5)
    v = c625 * pos24[6]
    out12[3] = np.int32(0) if v <= 0.0 else np.int32(v + 0.5)
    v = c1000 * pos24[8]
    out12[4] = np.int32(0) if v <= 0.0 else np.int32(v + 0.5)
    v = c1000 * pos24[11]
    out12[5] = np.int32(0) if v <= 0.0 else np.int32(v + 0.5)
    v = c625 * pos24[12]
    out12[6] = np.int32(0) if v <= 0.0 else np.int32(v + 0.5)
    v = c625 * pos24[14]
    out12[7] = np.int32(0) if v <= 0.0 else np.int32(v + 0.5)
    v = c625 * pos24[16]
    out12[8] = np.int32(0) if v <= 0.0 else np.int32(v + 0.5)
    v = c625 * pos24[18]
    out12[9] = np.int32(0) if v <= 0.0 else np.int32(v + 0.5)
    v = c1000 * pos24[20]
    out12[10] = np.int32(0) if v <= 0.0 else np.int32(v + 0.5)
    v = c1000 * pos24[23]
    out12[11] = np.int32(0) if v <= 0.0 else np.int32(v + 0.5)


class PNDHandDDS(DDSObject):

    def __init__(self, cfg: Dict[str, Any], node_name: str = "PND_Hand DDS Node"):
        if hasattr(self, "_initialized"):
            return
        self._initialized = True

        super().__init__(cfg, node_name)
        self.cfg = cfg

        self.n_motors: int = len(cfg.get("robot", {}).get("hand_joints", []))
        self.hand_state = pnd_adam_msg_dds__HandState_()

        n = self.n_motors
        self.setup_input_shared_memory(
            input_shm_name="pnd_hand_state",
            input_schema_definition={
                "joint_positions": (np.dtype(np.float32), (n,)),
            },
        )
        self.setup_output_shared_memory(
            output_shm_name="pnd_hand_cmd",
            output_schema_definition={
                "motor_cmd.positions": (np.dtype(np.float32), (n,)),
            },
        )

        self._cmd12_i32 = np.empty(12, dtype=np.int32)
        self._cmd12_f32 = np.empty(12, dtype=np.float32)
        self._pos24_f32 = np.empty(24, dtype=np.float32)
        self._cmd_data: Dict[str, np.ndarray] = {"motor_cmd.positions": self._pos24_f32}

        _dummy_f32 = np.zeros(12, dtype=np.float32)
        _dummy_i32 = np.zeros(12, dtype=np.int32)
        _dummy24 = np.zeros(24, dtype=np.float32)
        forward_transform_12to24(_dummy_f32, _dummy24)
        inverse_transform_24to12_quantized(_dummy24, _dummy_i32)

        logger.info(f"【{self.node_name}】 Hand DDS initialized ({n} motors)")

    def setup_publisher(self) -> bool:
        try:
            dds_cfg = self._dds_cfg
            topic_name = dds_cfg.get("handstate_topic", "/handstate")
            ns = self._dds_ns
            if not topic_name.startswith("rt"):
                topic_name = f"rt{ns}{topic_name}"
            self.publisher = ChannelPublisher(topic_name, HandState_)
            self.publisher.Init()
            self._publisher_write = self.publisher.Write
            logger.info(f"【{self.node_name}】 Publisher ready: {topic_name}")
            return True
        except Exception as e:
            logger.error(f"【{self.node_name}】 Publisher init failed: {e}")
            return False

    def dds_publisher(self) -> None:
        data = self._input_slot.read()
        if data is None:
            return
        inverse_transform_24to12_quantized(data["joint_positions"], self._cmd12_i32)
        self.hand_state.position[:] = self._cmd12_i32
        self._publisher_write(self.hand_state)

    def setup_subscriber(self) -> bool:
        try:
            dds_cfg = self._dds_cfg
            topic_name = dds_cfg.get("handcmd_topic", "/handcmd")
            ns = self._dds_ns
            if not topic_name.startswith("rt"):
                topic_name = f"rt{ns}{topic_name}"
            self.subscriber = ChannelSubscriber(topic_name, HandCmd_)
            self.subscriber.Init(self.dds_subscriber, 32)
            logger.info(f"【{self.node_name}】 Subscriber ready: {topic_name}")
            return True
        except Exception as e:
            logger.error(f"【{self.node_name}】 Subscriber init failed: {e}")
            return False

    def dds_subscriber(self, msg: HandCmd_) -> None:
        np.copyto(self._cmd12_f32, msg.position, casting="unsafe")
        forward_transform_12to24(self._cmd12_f32, self._pos24_f32)
        self._output_slot.write(self._cmd_data)

    def get_hand_command(self) -> Optional[Dict[str, Any]]:
        return self._output_slot.read()

    def write_hand_state(self, positions: np.ndarray) -> None:
        self._input_slot.write({"joint_positions": positions})
