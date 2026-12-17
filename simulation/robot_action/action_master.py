from __future__ import annotations

import numpy as np
import torch

from loguru import logger
from typing import Dict, List, Optional

from .action_base import ActionBase


class ActionManager:

    def __init__(self) -> None:
        self.objects: Dict[str, ActionBase] = {}
        self._object_list: List[ActionBase] = []

        self.env = None
        self.device = None
        self.action_shape: Optional[tuple] = None
        self.num_actions: int = 0
        self._num_envs: int = 1

        self._full_action: Optional[torch.Tensor] = None
        self._action_out: Optional[torch.Tensor] = None

    def _ensure_buffers(self, env) -> None:
        if self._full_action is not None:
            return

        self.env = env
        self.device = torch.device(env.unwrapped.device)
        self.action_shape = tuple(env.action_space.shape)
        self.num_actions = int(self.action_shape[-1])
        self._num_envs = int(np.prod(self.action_shape[:-1])) if len(self.action_shape) > 1 else 1

        self._full_action = torch.zeros(self.num_actions, dtype=torch.float32, device=self.device)
        if self._num_envs == 1:
            self._action_out = self._full_action.view(self.action_shape)
        else:
            self._action_out = self._full_action.unsqueeze(0).expand(self._num_envs, self.num_actions)

        logger.info(f"【Action Manager】 Env action buffer ready (shape={self.action_shape}, n={self.num_actions})")

    def register_object(self, name: str, obj: ActionBase) -> bool:
        if name in self.objects:
            logger.error(f"【Action Manager】 Object '{name}' already exists")
            return False
        try:
            self._ensure_buffers(obj.env)
            if not obj.setup():
                logger.warning(f"【Action Manager】 '{name}' setup failed; not registered")
                return False
            self.objects[name] = obj
            self._object_list = list(self.objects.values())
            logger.info(f"【Action Manager】 Register object '{name}' success")
            return True
        except Exception as e:
            logger.error(f"【Action Manager】 Register object '{name}' failed: {e}")
            return False

    def unregister_object(self, name: str) -> bool:
        if name not in self.objects:
            logger.error(f"【Action Manager】 Object '{name}' not found")
            return False
        self.objects[name].stop()
        del self.objects[name]
        self._object_list = list(self.objects.values())
        logger.info(f"【Action Manager】 Unregister object '{name}' success")
        return True

    def get_object(self, name: str) -> Optional[ActionBase]:
        obj = self.objects.get(name)
        if obj is None:
            logger.error(f"【Action Manager】 Object '{name}' not found, objects: {list(self.objects.keys())}")
        return obj

    def get_action(self) -> Optional[torch.Tensor]:
        out = self._action_out
        if out is None:
            return None
        full_action = self._full_action
        for obj in self._object_list:
            obj.compose(full_action)
        return out

    def stop_all(self) -> None:
        for name, obj in self.objects.items():
            try:
                obj.stop()
            except Exception as e:
                logger.error(f"【Action Manager】 Stop object '{name}' error: {e}")
        logger.info("【Action Manager】 All action publishing stopped")
