from __future__ import annotations

import os
import sys
import yaml
import time
import torch
import signal
import argparse
import threading
import subprocess
from pathlib import Path
from loguru import logger
from isaaclab.app import AppLauncher
from utils.shared_memory import isaac_shared_memory
from utils.rate_controller import isaac_rate_controller

parser = argparse.ArgumentParser(description="Start the IsaacSim virtual environment for the Adam_U task.")
parser.add_argument("--experiment_name", type=str, required=True, help="Name of the experiment.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()


CONFIG: dict = {}
here = Path(__file__).resolve().parent
for _d in (here, *here.parents):
    _cfg_path = _d / "examples" / args_cli.experiment_name / "exp_params.yaml"
    if _cfg_path.exists():
        with _cfg_path.open(encoding="utf-8") as _f:
            CONFIG = yaml.safe_load(_f)
        logger.info(f"【Main】 Config loaded: {_cfg_path}")
        break
else:
    logger.error(f"【Main】 exp_params.yaml not found for experiment '{args_cli.experiment_name}'")
    sys.exit(1)


class IsaacLabManager:

    def __init__(self, args_cli, config: dict):
        self.args_cli = args_cli
        self.config = config

        self.simulation_app = None
        self.env = None

        self.action_manager = None
        self.camera_manager = None
        self.rate_scheduler = isaac_rate_controller
        self.shm_manager = isaac_shared_memory

        self._shutdown_lock = threading.Lock()
        self._shutdown_done = False

        self._relocated = False
        self._settle_counter = 0
        self._settle_need = 30
        self._settle_max_steps = 300
        self._settle_tol = 0.02
        self._target_xyz = tuple(self.config.get("robot", {}).get("initial_position", (-0.55, -0.45, 1.0)))

    def initialize_simulation(self) -> bool:
        try:
            app_launcher = AppLauncher(self.args_cli)
            self.simulation_app = app_launcher.app

            import omni

            ext_manager = omni.kit.app.get_app().get_extension_manager()
            if not ext_manager.is_extension_enabled("isaacsim.core.nodes"):
                ext_manager.set_extension_enabled_immediate("isaacsim.core.nodes", True)

            logger.info("【Main】 IsaacSim initialized")
            return True
        except Exception as e:
            logger.exception(f"【Main】 Failed to initialize simulation: {e}")
            return False

    def create_environment(self) -> bool:
        try:
            import tasks
            import gymnasium
            from isaaclab.sim import SimulationContext
            from isaaclab_tasks.utils import parse_env_cfg

            seed = int(self.config.get("seed", 42))
            env_cfg = parse_env_cfg(self.config["task_name"], num_envs=1, device=self.config.get("device", "cpu"), use_fabric=True)
            env_cfg.seed = seed

            self.env = gymnasium.make(self.config["task_name"], cfg=env_cfg)

            if getattr(self.args_cli, "headless", False):
                self.env.unwrapped.sim.render_mode = SimulationContext.RenderMode.PARTIAL_RENDERING

            self.env.reset(seed=seed)
            self.env.unwrapped.sim.render()

            logger.info("【Main】 Environment created and reset")
            return True
        except Exception as e:
            logger.exception(f"【Main】 Failed to create environment: {e}")
            return False

    def create_action_manager(self) -> bool:
        try:
            from robot_action.action_create import create_action_objects

            self.action_manager = create_action_objects(self.env, self.config)
            logger.info("【Main】 ActionManager created")
            return True
        except Exception as e:
            logger.exception(f"【Main】 Failed to create ActionManager: {e}")
            return False

    def create_camera_manager(self) -> bool:
        try:
            from camera_stream.camera_create import create_camera_objects

            self.camera_manager = create_camera_objects(self.config)
            logger.info("【Main】 CameraManager created")
            return True
        except Exception as e:
            logger.exception(f"【Main】 Failed to create CameraManager: {e}")
            return False

    def setup_keyboard_handler(self) -> None:
        try:
            import carb
            import omni.appwindow

            def on_keyboard_event(event, *args, **kwargs):
                if event.type != carb.input.KeyboardEventType.KEY_PRESS:
                    return True
                if event.input == carb.input.KeyboardInput.A:
                    env_u = self.env.unwrapped
                    all_ids = torch.arange(env_u.num_envs, device=env_u.device, dtype=torch.long)
                    env_u.event_manager.apply(mode="reset", env_ids=all_ids, global_env_step_count=env_u.common_step_counter)
                    logger.info("【Main】 Manual reset triggered (key: A)")
                return True

            app_window = omni.appwindow.get_default_app_window()
            keyboard = app_window.get_keyboard()
            carb.input.acquire_input_interface().subscribe_to_keyboard_events(keyboard, on_keyboard_event)
            logger.info("【Main】 Keyboard handler registered (A=reset)")
        except Exception as e:
            logger.warning(f"【Main】 Keyboard handler setup failed (non-fatal): {e}")

    def start(self) -> None:
        self.rate_scheduler.start()
        logger.info("【Main】 Rate scheduler started — DDS pub/sub tasks running")

        if self.camera_manager is not None:
            self.camera_manager.start_all()
            logger.info("【Main】 Camera publishers started — ZMQ/WebRTC streaming")

    def _get_robot(self, env_u):
        scene = env_u.scene
        if "robot" in scene.articulations:
            return scene["robot"]
        return next(iter(scene.articulations.values()))

    def _arm_reached_initial_pose(self, env_u) -> bool:
        robot = self._get_robot(env_u)
        err = torch.max(torch.abs(robot.data.joint_pos - robot.data.default_joint_pos)).item()
        if err < self._settle_tol:
            self._settle_counter += 1
        else:
            self._settle_counter = 0
        return self._settle_counter >= self._settle_need

    def _relocate_robot_to_target(self, env_u) -> None:
        robot = self._get_robot(env_u)
        device = robot.device

        target = torch.tensor(self._target_xyz, device=device, dtype=torch.float32).unsqueeze(0)
        pos = target + env_u.scene.env_origins
        quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device, dtype=torch.float32)
        root_pose = torch.cat([pos, quat], dim=1)

        robot.write_root_pose_to_sim(root_pose)
        robot.write_root_velocity_to_sim(torch.zeros((1, 6), device=device, dtype=torch.float32))
        robot.reset()
        env_u.sim.forward()

        logger.info(f"【Main】 Robot relocated to {self._target_xyz}")

    def run_loop(self) -> None:
        logger.info("【Main】 Entering main loop")
        env_u = self.env.unwrapped
        am = self.action_manager
        step_idx = 0

        try:
            with torch.inference_mode():
                while self.simulation_app.is_running():
                    if env_u.sim.is_stopped():
                        logger.info("【Main】 Simulation stopped by IsaacSim")
                        break

                    self.env.step(am.get_action())
                    step_idx += 1

                    if not self._relocated:
                        if self._arm_reached_initial_pose(env_u) or step_idx >= self._settle_max_steps:
                            self._relocate_robot_to_target(env_u)
                            self._relocated = True

        except KeyboardInterrupt:
            logger.info("【Main】 KeyboardInterrupt received in run loop")
        except Exception as e:
            logger.exception(f"【Main】 Unexpected exception in run loop: {e}")
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        with self._shutdown_lock:
            if self._shutdown_done:
                return
            self._shutdown_done = True

        logger.info("【Main】 Shutting down...")

        if self.action_manager is not None:
            try:
                self.action_manager.stop_all()
                logger.info("【Main】 ActionManager stopped")
            except Exception as e:
                logger.error(f"【Main】 ActionManager stop error: {e}")

        if self.camera_manager is not None:
            try:
                self.camera_manager.stop_all()
                logger.info("【Main】 Camera streaming stopped")
            except Exception as e:
                logger.error(f"【Main】 Camera manager stop error: {e}")

        try:
            self.rate_scheduler.stop()
            logger.info("【Main】 Rate scheduler stopped")
        except Exception as e:
            logger.error(f"【Main】 Rate scheduler stop error: {e}")

        try:
            self.shm_manager.unlink_all()
            logger.info("【Main】 Shared memory manager stopped")
        except Exception as e:
            logger.error(f"【Main】 Shared memory manager stop error: {e}")

        if self.env is not None:
            try:
                self.env.close()
                logger.info("【Main】 Environment closed")
            except Exception as e:
                logger.error(f"【Main】 Environment close error: {e}")

        if self.simulation_app is not None:
            try:
                self.simulation_app.close()
                logger.info("【Main】 IsaacSim app closed")
            except Exception as e:
                logger.error(f"【Main】 IsaacSim app close error: {e}")

        logger.info("【Main】 Shutdown complete")


def _kill_child_processes(grace_period: float = 2.0) -> None:
    current_pid = str(os.getpid())
    logger.info(f"【Main】 Cleaning up child processes (main PID={current_pid})")

    def _pids_of_script() -> list[str]:
        result = subprocess.run(
            ["pgrep", "-f", "sim_main.py"],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            return []
        return [p for p in result.stdout.strip().split("\n") if p and p != current_pid]

    for pid in _pids_of_script():
        try:
            logger.info(f"【Main】 SIGTERM → PID {pid}")
            os.kill(int(pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        except Exception as e:
            logger.error(f"【Main】 SIGTERM failed for PID {pid}: {e}")

    time.sleep(grace_period)

    for pid in _pids_of_script():
        try:
            logger.warning(f"【Main】 SIGKILL → PID {pid} (did not exit after SIGTERM)")
            os.kill(int(pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception as e:
            logger.error(f"【Main】 SIGKILL failed for PID {pid}: {e}")


_manager_ref: IsaacLabManager | None = None


def _signal_handler(signum: int, frame) -> None:
    sig_name = signal.Signals(signum).name
    logger.info(f"【Main】 Signal {sig_name} received, initiating shutdown...")
    if _manager_ref is not None:
        threading.Thread(target=_manager_ref.shutdown, daemon=True, name="shutdown").start()


def main() -> None:
    global _manager_ref

    sim_manager = IsaacLabManager(args_cli, CONFIG)
    _manager_ref = sim_manager

    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)

    if not sim_manager.initialize_simulation():
        logger.error("【Main】 Aborting: simulation initialization failed")
        return

    if not sim_manager.create_environment():
        logger.error("【Main】 Aborting: environment creation failed")
        return

    if not sim_manager.create_action_manager():
        logger.error("【Main】 Aborting: action manager creation failed")
        return

    if not sim_manager.create_camera_manager():
        logger.error("【Main】 Aborting: camera manager creation failed")
        return

    sim_manager.setup_keyboard_handler()

    sim_manager.start()

    sim_manager.run_loop()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.exception(f"【Main】 Fatal error in main: {e}")
        if _manager_ref is not None:
            _manager_ref.shutdown()
    finally:
        _kill_child_processes(grace_period=2.0)
        logger.info("【Main】 Program exit completed")
        os._exit(0)
