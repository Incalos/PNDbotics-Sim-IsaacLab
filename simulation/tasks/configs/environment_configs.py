from __future__ import annotations

import isaaclab.sim as sim_utils

from isaaclab.assets import AssetBaseCfg

LIGHT_CFG = AssetBaseCfg(
    prim_path="/World/Light",
    spawn=sim_utils.DomeLightCfg(
        color=(0.75, 0.75, 0.75),
        intensity=3000.0,
    ),
)

PLANE_CFG = AssetBaseCfg(
    prim_path="/World/GroundPlane",
    init_state=AssetBaseCfg.InitialStateCfg(
        pos=[0, 0, 0],
    ),
    spawn=sim_utils.GroundPlaneCfg(
        semantic_tags=[("class", "ground")],
    ),
)
