from __future__ import annotations

from loguru import logger
from typing import Dict, Optional

from .camera_base import CameraBase
from utils.zmq_publisher import ZMQPublisherManager
from utils.webrtc_publisher import WebRTCPublisherManager
from utils.rate_controller import isaac_rate_controller


class CameraManager:

    _instance: Optional["CameraManager"] = None

    def __new__(cls) -> "CameraManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if hasattr(self, "_initialized"):
            return
        self._initialized = True

        self.objects: Dict[str, CameraBase] = {}
        self.scheduler = isaac_rate_controller
        self.zmq = ZMQPublisherManager()
        self.webrtc = WebRTCPublisherManager()
        self._started = False

    def register_object(self, name: str, camera: CameraBase) -> bool:
        if name in self.objects:
            logger.error(f"【Camera Manager】 Camera '{name}' already exists")
            return False
        try:
            self.objects[name] = camera

            zmq_publish_hz = camera.zmq_server_fps
            webrtc_publish_hz = camera.webrtc_server_fps

            if camera.enable_zmq:
                self.zmq.add_camera(camera)
                self.scheduler.register(
                    name=f"cam_zmq_{name}",
                    callback=lambda n=name: self.zmq.publish(n),
                    hz=zmq_publish_hz,
                    task_type="pub",
                )
                logger.info(f"【Camera Manager】 '{name}' ZMQ publisher registered @ {zmq_publish_hz} FPS")

            if camera.enable_webrtc:
                self.webrtc.add_camera(camera, webrtc_publish_hz)
                logger.info(f"【Camera Manager】 '{name}' WebRTC source registered @ {webrtc_publish_hz} FPS")

            logger.info(f"【Camera Manager】 Register camera '{name}' success")
            return True
        except Exception as e:
            logger.error(f"【Camera Manager】 Register camera '{name}' failed: {e}")
            return False

    def start_all(self) -> None:
        if self._started:
            return
        self.zmq.start()
        self.webrtc.start()
        self._started = True
        logger.info("【Camera Manager】 All camera publishers started")

    def unregister_object(self, name: str) -> bool:
        if name not in self.objects:
            logger.error(f"【Camera Manager】 Camera '{name}' not found")
            return False
        self.scheduler.enable(f"cam_zmq_{name}", enabled=False)
        self.objects[name].release()
        del self.objects[name]
        logger.info(f"【Camera Manager】 Unregister camera '{name}' success")
        return True

    def get_object(self, name: str) -> Optional[CameraBase]:
        if name not in self.objects:
            logger.error(f"【Camera Manager】 Camera '{name}' not found, cameras: {list(self.objects.keys())}")
            return None
        return self.objects[name]

    def stop_all(self) -> None:
        self.zmq.stop()
        self.webrtc.stop()
        for camera in self.objects.values():
            camera.release()
        logger.info("【Camera Manager】 All cameras stopped")


isaac_camera_manager = CameraManager()
