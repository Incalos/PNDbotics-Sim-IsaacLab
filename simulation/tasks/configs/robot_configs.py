from __future__ import annotations

import os
import sys
import isaaclab.sim as sim_utils

from pathlib import Path
from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from sim_main import CONFIG

MODEL_PATH = str(Path(__file__).parent.parent / "models")


_RAW_POSE = CONFIG.get("robot", {}).get("initial_pose", {".*": 0.0})
_INITIAL_POSE = {str(k): float(v) for k, v in _RAW_POSE.items()}

ADAM_U_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    soft_joint_pos_limit_factor=0.95,
    spawn=sim_utils.UrdfFileCfg(
        asset_path=os.path.join(MODEL_PATH, "adam_u/adam_u.urdf"),
        fix_base=True,
        replace_cylinders_with_capsules=True,
        activate_contact_sensors=True,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="position",
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness=100.0,
                damping=1.0,
            ),
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=True,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=4,
            sleep_threshold=0.01,
            stabilization_threshold=0.005,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(-1.7, -0.45, 1.0),
        # pos=(-0.55, -0.45, 1.0),
        rot=[1.0, 0.0, 0.0, 0.0],
        joint_pos=_INITIAL_POSE,
        joint_vel={".*": 0.0},
    ),
    actuators={
        "waist": ImplicitActuatorCfg(
            joint_names_expr=["waist.*"],
            effort_limit_sim=110.0,
            velocity_limit_sim=8.0,
            stiffness=18379.92,
            damping=30.6332,
            armature=0.5,
        ),
        "neck": ImplicitActuatorCfg(
            joint_names_expr=["neck.*"],
            effort_limit_sim=6.4,
            velocity_limit_sim=5.0,
            stiffness=2607.96,
            damping=5.21592,
            armature=0.01,
        ),
        "shoulder_pitch_roll": ImplicitActuatorCfg(
            joint_names_expr=["shoulderPitch_.*", "shoulderRoll_.*"],
            effort_limit_sim=65.0,
            velocity_limit_sim=8.0,
            stiffness=2940.792,
            damping=9.80264,
            armature=0.01,
        ),
        "shoulder_yaw": ImplicitActuatorCfg(
            joint_names_expr=["shoulderYaw_.*"],
            effort_limit_sim=65.0,
            velocity_limit_sim=8.0,
            stiffness=3129.552,
            damping=10.43184,
            armature=0.01,
        ),
        "elbow": ImplicitActuatorCfg(
            joint_names_expr=["elbow_.*"],
            effort_limit_sim=30.0,
            velocity_limit_sim=8.0,
            stiffness=3129.552,
            damping=10.43184,
            armature=0.01,
        ),
        "wrist": ImplicitActuatorCfg(
            joint_names_expr=["wrist.*"],
            effort_limit_sim=6.4,
            velocity_limit_sim=5.0,
            stiffness=3129.552,
            damping=10.43184,
            armature=0.01,
        ),
        "hand": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*thumb.*",
                ".*index.*",
                ".*middle.*",
                ".*ring.*",
                ".*pinky.*",
            ],
            effort_limit_sim=2.0,
            velocity_limit_sim=8.0,
            stiffness=80.0,
            damping=2.0,
            armature=0.0001,
        ),
    },
)
