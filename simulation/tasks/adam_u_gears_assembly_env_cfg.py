from __future__ import annotations

import isaaclab.envs.mdp as base_mdp

from isaaclab.utils import configclass
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from .configs.robot_configs import ADAM_U_CFG
from .configs.environment_configs import LIGHT_CFG, PLANE_CFG
from .configs.factory_gears_configs import TABLE_CFG, GEAR_SMALL_CFG, GEAR_MEDIUM_CFG, GEAR_LARGE_CFG, GEAR_BASE_CFG
from .configs.camera_configs import ADAM_U_HEAD_CAMERA_CFG, ADAM_U_LEFT_WRIST_CAMERA_CFG, ADAM_U_RIGHT_WRIST_CAMERA_CFG
from .mdps.events.common_events import randomize_object_pose
from .mdps.events.factory_gears_events import randomize_gear_color
from .mdps.observations.adam_u_state import get_robot_body_joint_states
from .mdps.observations.pnd_hand_state import get_pnd_hand_joint_states
from .mdps.observations.camera_state import get_camera_image


@configclass
class ObservationsCfg:

    @configclass
    class PolicyCfg(ObsGroup):

        robot_joint_state = ObsTerm(func=get_robot_body_joint_states)

        robot_inspire_state = ObsTerm(func=get_pnd_hand_joint_states)

        head_camera_state = ObsTerm(
            func=get_camera_image,
            params={"sensor_cfg": SceneEntityCfg("head_camera")},
        )

        left_wrist_camera_state = ObsTerm(
            func=get_camera_image,
            params={"sensor_cfg": SceneEntityCfg("left_wrist_camera")},
        )

        right_wrist_camera_state = ObsTerm(
            func=get_camera_image,
            params={"sensor_cfg": SceneEntityCfg("right_wrist_camera")},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:

    randomize_small_gear_pose = randomize_object_pose(
        "small_gear",
        pose_range={
            "x": (-0.15, -0.05),
            "y": (-0.4, -0.3),
            "z": (0.0, 0.0),
            "roll": (-3.14, 3.14),
            "pitch": (-3.14, 3.14),
            "yaw": (-3.14, 3.14),
        },
    )

    randomize_small_gear_color = randomize_gear_color(
        name="small_gear",
        shader_prim_path="/Looks/material_0_647059_0_647059_0_647059_0_000000_0_000000/Shader",
        color_range=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
    )

    randomize_medium_gear_pose = randomize_object_pose(
        "medium_gear",
        pose_range={
            "x": (-0.15, -0.05),
            "y": (-0.5, -0.4),
            "z": (0.0, 0.0),
            "roll": (-3.14, 3.14),
            "pitch": (-3.14, 3.14),
            "yaw": (-3.14, 3.14),
        },
    )

    randomize_medium_gear_color = randomize_gear_color(
        name="medium_gear",
        shader_prim_path="/Looks/material_0_231373_0_380392_0_705882_0_000000_0_000000/Shader",
        color_range=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
    )

    randomize_large_gear_pose = randomize_object_pose(
        "large_gear",
        pose_range={
            "x": (-0.15, -0.05),
            "y": (-0.6, -0.5),
            "z": (0.0, 0.0),
            "roll": (-3.14, 3.14),
            "pitch": (-3.14, 3.14),
            "yaw": (-3.14, 3.14),
        },
    )

    randomize_large_gear_color = randomize_gear_color(
        name="large_gear",
        shader_prim_path="/Looks/material_0_917647_0_917647_0_917647_0_000000_0_000000/Shader",
        color_range=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
    )


@configclass
class ActionsCfg:

    joint_pos = base_mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=1.0, use_default_offset=True)


@configclass
class TerminationsCfg:

    pass


@configclass
class RewardsCfg:

    pass


@configclass
class FactoryGearSceneCfg(InteractiveSceneCfg):
    robot = ADAM_U_CFG
    head_camera = ADAM_U_HEAD_CAMERA_CFG
    left_wrist_camera = ADAM_U_LEFT_WRIST_CAMERA_CFG
    right_wrist_camera = ADAM_U_RIGHT_WRIST_CAMERA_CFG
    table = TABLE_CFG
    small_gear = GEAR_SMALL_CFG
    medium_gear = GEAR_MEDIUM_CFG
    large_gear = GEAR_LARGE_CFG
    base_gear = GEAR_BASE_CFG
    light = LIGHT_CFG
    plane = PLANE_CFG


@configclass
class FactoryGearEnvCfg(ManagerBasedRLEnvCfg):
    scene = FactoryGearSceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=False, lazy_sensor_update=False)
    observations = ObservationsCfg()
    terminations = TerminationsCfg()
    actions = ActionsCfg()
    rewards = RewardsCfg()
    events = EventsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.viewer.eye = (2.0, 2.0, 2.0)
        self.viewer.lookat = (-0.6, -0.5, 1.5)

        self.episode_length_s = 20.0

        self.decimation = 1
        self.physics_dt = 1 / 500
        self.sim.render_interval = self.decimation

        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 32 * 1024
        self.sim.physx.friction_correlation_distance = 0.003
        self.sim.physx.enable_ccd = True
        self.sim.physx.gpu_constraint_solver_heavy_spring_enabled = True
        self.sim.physx.contact_offset = 0.01
        self.sim.physx.rest_offset = 0.001
        self.sim.physx.num_position_iterations = 16
        self.sim.physx.num_velocity_iterations = 4
