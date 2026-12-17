from __future__ import annotations

import zmq
from loguru import logger
from typing import Dict
from camera_stream.camera_base import CameraBase


class _CamState:
    __slots__ = ("camera", "socket", "_frame", "_wire")

    def __init__(self, camera: CameraBase) -> None:
        self.camera = camera
        self.socket = None
        self._frame = None
        self._wire = None


class ZMQPublisherManager:

    def __init__(self) -> None:
        self._context = None
        self._states: Dict[str, _CamState] = {}
        self._started = False

    def add_camera(self, camera: CameraBase) -> None:
        if not camera.enable_zmq:
            return
        self._states[camera.camera_name] = _CamState(camera)

    def start(self) -> bool:
        if self._started:
            return True
        if not self._states:
            return False

        self._context = zmq.Context.instance()
        for name, state in self._states.items():
            cam = state.camera
            socket = self._context.socket(zmq.PUB)
            socket.setsockopt(zmq.SNDHWM, 1)
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.IMMEDIATE, 1)
            socket.bind(f"tcp://{cam.zmq_host}:{cam.zmq_port}")
            state.socket = socket
            logger.info(f"【ZMQ Publisher】 '{name}' bound to tcp://{cam.zmq_host}:{cam.zmq_port} ({cam.zmq_encoding.name})")

        self._started = True
        return True

    def publish(self, name: str) -> None:
        state = self._states.get(name)
        if state is None or state.socket is None:
            return

        frame = state.camera.read_encoded_frame()
        if frame is None:
            return

        if frame is state._frame:
            wire = state._wire
        else:
            wire = frame.to_wire()
            state._frame = frame
            state._wire = wire

        try:
            state.socket.send(wire, flags=zmq.NOBLOCK, copy=False)
        except zmq.Again:
            return
        except Exception as e:
            logger.error(f"【ZMQ Publisher】 '{name}' send error: {e}")

    def stop(self) -> None:
        for state in self._states.values():
            if state.socket is not None:
                try:
                    state.socket.close(0)
                except Exception:
                    pass
                state.socket = None
        self._started = False
        logger.info("【ZMQ Publisher】 Stopped")
