from __future__ import annotations

import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any

from utils.shared_memory import EncodingType, EncodedImage

_ENCODING_MAP: dict[str, EncodingType] = {
    "raw": EncodingType.RAW,
    "jpeg": EncodingType.JPEG,
    "jpg": EncodingType.JPEG,
    "webp": EncodingType.WEBP,
}


class CameraBase(ABC):
    __slots__ = (
        "camera_name",
        "frame_width",
        "frame_height",
        "frame_channels",
        "_storage_ready",
        "enable_zmq",
        "enable_webrtc",
        "zmq_host",
        "zmq_port",
        "zmq_encoding",
        "webrtc_host",
        "webrtc_port",
        "webrtc_codec",
        "jpeg_quality",
        "webp_quality",
        "zmq_server_fps",
        "webrtc_server_fps",
    )

    def __init__(self, cfg: Dict[str, Any], camera_name: str) -> None:
        zmq_cfg = cfg.get("zmq", {})
        webrtc_cfg = cfg.get("webrtc", {})
        zc = zmq_cfg.get(camera_name, {})
        wc = webrtc_cfg.get(camera_name, {})

        self.camera_name: str = camera_name
        self.frame_width: int = 0
        self.frame_height: int = 0
        self.frame_channels: int = 3
        self._storage_ready: bool = False

        self.enable_zmq: bool = bool(zc.get("enable_zmq", False))
        self.enable_webrtc: bool = bool(wc.get("enable_webrtc", False))

        self.zmq_host: str = str(zmq_cfg.get("host", "127.0.0.1"))
        self.zmq_port: int = int(zc.get("zmq_port", 0))
        self.webrtc_host: str = str(webrtc_cfg.get("host", "0.0.0.0"))
        self.webrtc_port: int = int(wc.get("webrtc_port", 0))
        self.webrtc_codec: str = str(wc.get("webrtc_codec", "h264"))

        self.zmq_encoding: EncodingType = _ENCODING_MAP.get(str(zc.get("encoding_type", "jpeg")).lower(), EncodingType.JPEG)
        self.jpeg_quality: int = int(zc.get("jpeg_quality", 80))
        self.webp_quality: int = int(zc.get("webp_quality", 80))

        self.zmq_server_fps: float = float(zmq_cfg.get("fps", 30))
        self.webrtc_server_fps: float = float(webrtc_cfg.get("fps", 30))

    def setup_storage(self) -> None:
        if self._storage_ready:
            return
        self._setup_storage()
        self._storage_ready = True

    @abstractmethod
    def _setup_storage(self) -> None: ...

    @abstractmethod
    def release(self) -> None: ...

    def write_frame(self, image: np.ndarray) -> None:
        if image.ndim == 3:
            self.frame_height, self.frame_width, self.frame_channels = image.shape
        self._write_frame(image)

    def read_frame(self) -> Optional[np.ndarray]:
        return self._read_frame()

    def read_encoded_frame(self) -> Optional[EncodedImage]:
        return self._read_encoded_frame()

    def read_raw_timestamp(self) -> int:
        return self._read_timestamp()

    @abstractmethod
    def _write_frame(self, image: np.ndarray) -> None: ...

    @abstractmethod
    def _read_frame(self) -> Optional[np.ndarray]: ...

    @abstractmethod
    def _read_encoded_frame(self) -> Optional[EncodedImage]: ...

    def _read_timestamp(self) -> int:
        return 0

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} camera={self.camera_name!r} ready={self._storage_ready}>"
