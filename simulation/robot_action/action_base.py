from __future__ import annotations

import torch

from abc import ABC, abstractmethod
from typing import Any, Dict, List
from loguru import logger


class ActionBase(ABC):

    def __init__(self, env, name: str, cfg: Dict[str, Any]) -> None:
        self.name = name
        self.env = env
        self.cfg = cfg

        env_u = env.unwrapped
        self.device = torch.device(env_u.device)

        self.action_shape = tuple(env.action_space.shape)
        self.num_actions = int(self.action_shape[-1])

    @abstractmethod
    def setup(self) -> bool: ...

    @abstractmethod
    def compose(self, full_action: torch.Tensor) -> None: ...

    def stop(self) -> None:
        return

    def _resolve_env_joint_order(self) -> List[str]:
        try:
            robot = self.env.unwrapped.scene["robot"]
            return list(robot.data.joint_names)
        except Exception as e:
            logger.error(f"【{self.name}】 Failed to resolve env joint order: {e}")
            return []

    def _build_index(self, names: List[str], joint_to_index: Dict[str, int]) -> torch.Tensor:
        idx = [joint_to_index[n] for n in names]
        return torch.tensor(idx, dtype=torch.long, device=self.device).contiguous()
