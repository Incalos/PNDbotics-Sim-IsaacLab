from __future__ import annotations

import numpy as np

from loguru import logger
from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple
from utils.shared_memory import SharedMemoryManager, isaac_shared_memory


class DDSObject(ABC):

    __slots__ = (
        "node_name",
        "publishing",
        "subscribing",
        "shm",
        "input_shm_name",
        "output_shm_name",
        "_input_slot",
        "_output_slot",
        "_dds_cfg",
        "_dds_ns",
        "dds_hz",
    )

    def __init__(self, cfg: Dict[str, Any], node_name: str = "DDS_Node") -> None:
        self.node_name: str = node_name
        self.publishing: bool = False
        self.subscribing: bool = False
        self.shm: SharedMemoryManager = isaac_shared_memory
        self.input_shm_name: str = ""
        self.output_shm_name: str = ""
        self._input_slot = None
        self._output_slot = None

        self._dds_cfg = cfg.get("dds", {})
        self._dds_ns = self._dds_cfg.get("namespace", "")
        self.dds_hz = self._dds_cfg.get("hz", "")

    @abstractmethod
    def setup_publisher(self) -> bool: ...

    @abstractmethod
    def dds_publisher(self) -> None: ...

    @abstractmethod
    def setup_subscriber(self) -> bool: ...

    @abstractmethod
    def dds_subscriber(self, msg: Any) -> None: ...

    def setup_input_shared_memory(
        self,
        input_shm_name: str,
        input_schema_definition: Dict[str, Tuple[np.dtype, Tuple[int, ...]]],
    ) -> None:
        self._input_slot = self.shm.register_dds(input_shm_name, input_schema_definition)
        self.input_shm_name = input_shm_name
        logger.info(f"【{self.node_name}】 Registered input shared memory '{input_shm_name}'")

    def setup_output_shared_memory(
        self,
        output_shm_name: str,
        output_schema_definition: Dict[str, Tuple[np.dtype, Tuple[int, ...]]],
    ) -> None:
        self._output_slot = self.shm.register_dds(output_shm_name, output_schema_definition)
        self.output_shm_name = output_shm_name
        logger.info(f"【{self.node_name}】 Registered output shared memory '{output_shm_name}'")

    def stop_communication(self) -> None:
        self.publishing = False
        self.subscribing = False
        logger.info(f"【{self.node_name}】 Communication stopped")
