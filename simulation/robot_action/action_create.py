from __future__ import annotations


from typing import Any, Dict
from .action_dds import ActionDDS
from .action_master import ActionManager
from dds_communication.dds_master import isaac_dds_manager


def create_action_objects(env, cfg: Dict[str, Any]) -> ActionManager:
    source = cfg.get("action_source", "dds")
    isaac_action_manager = ActionManager()

    if source == "dds":
        action_dds = ActionDDS(env=env, cfg=cfg, dds_manager=isaac_dds_manager)
        isaac_action_manager.register_object("action_dds", action_dds)
    return isaac_action_manager
