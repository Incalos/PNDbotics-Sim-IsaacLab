from __future__ import annotations

import isaaclab.envs.mdp as base_mdp

from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import EventTermCfg as EventTerm


def randomize_object_pose(
    name: str,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]] = {},
) -> EventTerm:
    return EventTerm(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(name),
            "pose_range": pose_range,
            "velocity_range": velocity_range,
        },
    )
