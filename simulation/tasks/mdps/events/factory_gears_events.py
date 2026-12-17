from __future__ import annotations

import torch
import random
import isaaclab.sim as sim_utils

from pxr import Gf
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import EventTermCfg as EventTerm


def change_gear_color(
    env,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    color_range: tuple,
    shader_prim_path: str,
):
    asset = env.scene[asset_cfg.name]
    stage = env.sim.stage
    prim_paths = sim_utils.find_matching_prim_paths(asset.cfg.prim_path)
    for env_id in env_ids:
        prim_path = prim_paths[env_id]
        full_shader_path = prim_path + shader_prim_path
        shader_prim = stage.GetPrimAtPath(full_shader_path)
        color = Gf.Vec3f(
            random.uniform(*color_range[0]),
            random.uniform(*color_range[1]),
            random.uniform(*color_range[2]),
        )
        attr = shader_prim.GetAttribute("inputs:diffuse_color_constant")
        attr.Set(color)


def randomize_gear_color(name: str, color_range: tuple, shader_prim_path: str) -> EventTerm:
    return EventTerm(
        func=change_gear_color,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(name),
            "color_range": color_range,
            "shader_prim_path": shader_prim_path,
        },
    )
