from __future__ import annotations

import os
import isaaclab.sim as sim_utils

from pathlib import Path
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg

MODEL_PATH = str(Path(__file__).parent.parent / "models")

TABLE_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Table",
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=[0, 0, 0],
        rot=[0.707, 0, 0, 0.707],
    ),
    spawn=sim_utils.UsdFileCfg(
        usd_path=os.path.join(MODEL_PATH, "scene/PackingTable/packing_table.usd"),
        semantic_tags=[("class", "table")],
        scale=(1.0, 1.0, 1.0),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            kinematic_enabled=True,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(),
    ),
)

GEAR_BASE_CFG = AssetBaseCfg(
    prim_path="{ENV_REGEX_NS}/BaseGear",
    init_state=AssetBaseCfg.InitialStateCfg(
        pos=[-0.25, -0.45, 0.994],
        rot=[0.70711, 0.0, 0.0, 0.70711],
    ),
    spawn=sim_utils.UsdFileCfg(
        usd_path=os.path.join(MODEL_PATH, "scene/FactoryGears/factory_gear_base.usd"),
        semantic_tags=[("class", "base_gear")],
        mass_props=sim_utils.MassPropertiesCfg(
            mass=0.1,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(
            contact_offset=0.005,
            rest_offset=0.0,
        ),
        scale=(2.0, 2.0, 2.0),
    ),
)


GEAR_SMALL_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/SmallGear",
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=[0, 0, 1.1],
        rot=[1.0, 0.0, 0.0, 0.0],
    ),
    spawn=sim_utils.UsdFileCfg(
        usd_path=os.path.join(MODEL_PATH, "scene/FactoryGears/factory_gear_small.usd"),
        semantic_tags=[("class", "small_gear")],
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            articulation_enabled=False,
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=3666.0,
            enable_gyroscopic_forces=True,
            solver_position_iteration_count=192,
            solver_velocity_iteration_count=1,
            max_contact_impulse=1e32,
        ),
        mass_props=sim_utils.MassPropertiesCfg(
            mass=0.03,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(
            contact_offset=0.005,
            rest_offset=0.0,
        ),
        scale=(2.0, 2.0, 2.0),
    ),
)

GEAR_MEDIUM_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/MediumGear",
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=[0, 0, 1.1],
        rot=[1.0, 0.0, 0.0, 0.0],
    ),
    spawn=sim_utils.UsdFileCfg(
        usd_path=os.path.join(MODEL_PATH, "scene/FactoryGears/factory_gear_medium.usd"),
        semantic_tags=[("class", "medium_gear")],
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            articulation_enabled=False,
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=3666.0,
            enable_gyroscopic_forces=True,
            solver_position_iteration_count=192,
            solver_velocity_iteration_count=1,
            max_contact_impulse=1e32,
        ),
        mass_props=sim_utils.MassPropertiesCfg(
            mass=0.04,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(
            contact_offset=0.005,
            rest_offset=0.0,
        ),
        scale=(2.0, 2.0, 2.0),
    ),
)

GEAR_LARGE_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/LargeGear",
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=[0, 0, 1.1],
        rot=[1.0, 0.0, 0.0, 0.0],
    ),
    spawn=sim_utils.UsdFileCfg(
        usd_path=os.path.join(MODEL_PATH, "scene/FactoryGears/factory_gear_large.usd"),
        semantic_tags=[("class", "large_gear")],
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            articulation_enabled=False,
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=3666.0,
            enable_gyroscopic_forces=True,
            solver_position_iteration_count=192,
            solver_velocity_iteration_count=1,
            max_contact_impulse=1e32,
        ),
        mass_props=sim_utils.MassPropertiesCfg(
            mass=0.05,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(
            contact_offset=0.005,
            rest_offset=0.0,
        ),
        scale=(2.0, 2.0, 2.0),
    ),
)
