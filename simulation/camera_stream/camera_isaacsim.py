from __future__ import annotations

import numpy as np
from loguru import logger
from typing import Optional, Dict, Any

from camera_base import CameraBase
from utils.shared_memory import EncodingType, EncodedImage, isaac_shared_memory


class CameraIsaacSim(CameraBase):
    __slots__ = (
        "shm",
        "raw_shm_name",
        "zmq_shm_name",
        "_raw_slot",
        "_zmq_slot",
        "_write_slots",
    )

    def __init__(self, cfg: Dict[str, Any], camera_name: str = "Isaacsim Camera") -> None:
        super().__init__(cfg, camera_name)
        self.shm = isaac_shared_memory
        self.raw_shm_name: str = f"{camera_name}_raw"
        self.zmq_shm_name: str = f"{camera_name}_zmq"
        self._raw_slot = None
        self._zmq_slot = None
        self._write_slots: tuple = ()
        self.setup_storage()

    def _setup_storage(self) -> None:
        slots = []

        if self.enable_webrtc:
            self._raw_slot = self.shm.register_image(self.raw_shm_name, encoding=EncodingType.RAW)
            slots.append(self._raw_slot)
            logger.info(f"【{self.camera_name}】 Registered RAW image storage '{self.raw_shm_name}'")

        if self.enable_zmq:
            self._zmq_slot = self.shm.register_image(
                self.zmq_shm_name,
                encoding=self.zmq_encoding,
                jpeg_quality=self.jpeg_quality,
                webp_quality=self.webp_quality,
            )
            slots.append(self._zmq_slot)
            logger.info(f"【{self.camera_name}】 Registered {self.zmq_encoding.name} image storage '{self.zmq_shm_name}'")

        self._write_slots = tuple(slots)

    def _write_frame(self, image: np.ndarray) -> None:
        for slot in self._write_slots:
            slot.write(image)

    def _read_frame(self) -> Optional[np.ndarray]:
        slot = self._raw_slot
        return slot.read() if slot is not None else None

    def _read_timestamp(self) -> int:
        slot = self._raw_slot
        return slot.get_timestamp() if slot is not None else 0

    def _read_encoded_frame(self) -> Optional[EncodedImage]:
        slot = self._zmq_slot
        return slot.read_encoded() if slot is not None else None

    def release(self) -> None:
        seen = set()
        for slot in (self._raw_slot, self._zmq_slot):
            if slot is None or id(slot) in seen:
                continue
            seen.add(id(slot))
            try:
                slot.close(unlink=True)
            except Exception:
                pass
        self._raw_slot = None
        self._zmq_slot = None
        self._write_slots = ()
        self._storage_ready = False
        logger.info(f"【{self.camera_name}】 Storage released")

    @property
    def raw_slot(self):
        return self._raw_slot

    @property
    def zmq_slot(self):
        return self._zmq_slot
