# PNDbotics Sim IsaacLab

> **中文文档**: [README_CN.md](./README_CN.md) | **English Documentation**: README.md

## 📖 Overview

PNDbotics Sim IsaacLab is an Isaac Lab simulation platform for Adam_U. It simulates the robot and its dexterous hands, exposes the same DDS interfaces as the physical robot, and streams live images from head and wrist cameras. With [pnd_teleoperation](https://github.com/pndbotics/pnd_teleoperation), you can teleoperate the simulated robot in first person over a local network using a Meta Quest headset.

### 🤖 Robot Simulation and Task Configuration

The simulation includes the Adam_U body, PND dexterous hands, and onboard cameras. Tasks are registered as Gymnasium environments. Isaac Lab configurations define scene assets, joint actions, observations, and reset events. Scene assets specify initial poses, collision geometry, and physical properties. Reset events can change object poses or appearance.

Each experiment YAML selects a task and sets the robot's initial pose, camera resolutions, communication parameters, and random seed. Multiple experiments can share the same task.

### 🔌 DDS Control and State Feedback

Controllers send joint position targets on `lowcmd` and `handcmd`. The simulator maps targets to Isaac Lab actions in the model's joint order and publishes feedback on `lowstate` and `handstate`. Body feedback includes joint positions, velocities, and torques. The hand adapter converts between 12 DDS control values and 24 simulated hand joints. Clients that use the same DDS messages and topics can reuse their control and state subscription code.

### 🎥 Multi-view Camera Streams

The head camera provides a first-person view, while the left and right wrist cameras show the robot's hands at work. RGB observations are written to image buffers and can be published as JPEG or WebP over ZMQ or streamed to a browser over WebRTC. Each experiment can enable streams individually and configure camera resolution, sensor update rate, and target streaming frame rate.

### 🥽 Meta Quest Teleoperation

The headset browser displays the first-person camera stream over WebRTC. The Adam_U WebVR client in `pnd_teleoperation` handles teleoperation input and sends joint targets over DDS. The simulator binds DDS to the loopback interface, so the control process and simulator should run on the same host and in the same network namespace. The headset accesses the video and teleoperation interfaces over the local network.

## 📁 Repository Layout

At runtime, `simulation/sim_main.py` loads the experiment configuration and creates the task environment. The action module feeds DDS commands into the environment. Observation modules read robot state and camera images for the corresponding publishers.

| Path | Purpose |
| --- | --- |
| [`simulation/sim_main.py`](simulation/sim_main.py) | Loads experiment parameters, initializes Isaac Sim, advances the environment, and starts and stops services. |
| [`simulation/tasks/`](simulation/tasks/) | Registers Gymnasium tasks and assembles each task's scene, actions, observations, events, rewards, and termination conditions. |
| [`simulation/tasks/configs/`](simulation/tasks/configs/) | Defines robot, camera, and scene asset settings, including model paths, mount positions, initial states, and physical properties. |
| [`simulation/tasks/mdps/`](simulation/tasks/mdps/) | Contains the observation and event implementations referenced by task configurations. |
| [`simulation/tasks/mdps/events/`](simulation/tasks/mdps/events/) | Defines environment events such as randomizing object poses and appearance on reset. |
| [`simulation/tasks/mdps/observations/`](simulation/tasks/mdps/observations/) | Reads joint states and camera images from the environment for the communication modules. |
| [`simulation/tasks/models/`](simulation/tasks/models/) | Stores local models and dependencies referenced by task configurations. |
| [`simulation/tasks/models/adam_u/`](simulation/tasks/models/adam_u/) | Contains the Adam_U URDF and DAE and STL meshes. |
| [`simulation/tasks/models/scene/`](simulation/tasks/models/scene/) | Contains USD models for scenes and props, along with materials, textures, and other dependencies. |
| [`simulation/dds_communication/`](simulation/dds_communication/) | Manages DDS publishers and subscribers for the body and hands and maps between DDS messages and simulation data. |
| [`simulation/robot_action/`](simulation/robot_action/) | Creates and manages action sources and fills action tensors in the environment's joint order. |
| [`simulation/camera_stream/`](simulation/camera_stream/) | Creates camera stream objects, manages image buffers, and registers publishing tasks. |
| [`simulation/utils/`](simulation/utils/) | Provides shared memory, rate scheduling, and ZMQ and WebRTC publishers. |
| [`simulation/test/`](simulation/test/) | Provides scripts for sending control commands, monitoring DDS receive rates, and inspecting camera streams. |
| [`examples/`](examples/) | Contains parameter files, launch scripts, and test scripts organized by experiment. |
| [`assets/`](assets/) | Contains the demo media used in the README. |

## ⚙️ Environment Setup

- **Operating system and GPU** — Ubuntu and an NVIDIA GPU with a CUDA 12.8-compatible driver. Run `nvidia-smi` to check your setup.
- **Simulation dependencies** — Python 3.11, Isaac Lab 2.3.2.post1, and Isaac Sim 5.1.0.0. PyTorch 2.7.0 and torchvision 0.22.0 come from the cu128 package index.

Run the following commands in an Ubuntu terminal. The installer uses the current directory as the project root, so run it from the cloned repository.

```bash
sudo apt-get update
sudo apt-get install -y git curl cmake build-essential openssl

git clone https://github.com/Incalos/PNDbotics-Sim-IsaacLab.git
cd PNDbotics-Sim-IsaacLab
bash ./install.sh
```

[`install.sh`](install.sh) checks for uv and installs it if needed, installs TurboJPEG and media dependencies via apt, and creates `.venv` from `uv.lock`. It builds Cyclone DDS into `dependencies/cyclonedds/install/`, installs `pnd_sdk_python` in the virtual environment, and generates the WebRTC certificate and key at `simulation/utils/certificates/cert.pem` and `simulation/utils/certificates/key.pem`.

## 🚀 Quick Start With Multi-Gear Assembly

### ▶️ Launch the Simulation

```bash
bash examples/multi_gear_assembly/1_start_isaacsim_venv.sh
```

The launcher derives the experiment name `multi_gear_assembly` from its directory, loads [`exp_params.yaml`](examples/multi_gear_assembly/exp_params.yaml), and uses `task_name` to create the `ADAM_U_MULTI_GEAR_ASSEMBLY` environment. The scene contains Adam_U, a workbench, a gear base, and three gears of different sizes.

- **Wait for the simulation to start.** The log shows `Config loaded`, `Environment created and reset`, and `Entering main loop`. Wait for `Robot relocated to ...` before sending teleoperation or test commands.
- **Reset the props.** With the simulation window focused, press **A** to randomize the poses and colors of the three gears again. This shortcut runs the reset events while the robot continues under its current control. The example leaves rewards and termination conditions empty. You can observe the assembly in the simulation window or a camera stream.

**Headless mode.** Append `--headless` to the last command in the [launch script](examples/multi_gear_assembly/1_start_isaacsim_venv.sh) and keep `--enable_cameras`.

```bash
uv run simulation/sim_main.py --experiment_name="${EXPERIMENT_NAME}" --enable_cameras --headless
```

Save the change and run the launch script again. The simulation continues rendering and publishing camera images for external subscribers.

### 🧪 Verify DDS and Camera Streams

The demo targets a DDS state publish rate of **400 Hz**. ZMQ publishes the head camera at **1080p** (1920 × 1080) and each wrist camera at **480p** (640 × 480), with a target of **30 FPS** for all three streams. The subscriber scripts display the measured receive rates.

Keep the simulation running and launch the following scripts in separate terminals. They use the demo's default DDS topics and ZMQ ports.

| Command | Expected result |
| --- | --- |
| `bash examples/multi_gear_assembly/2_adam_u_open_arms.sh` | Press Enter to start. The script waits for `lowstate`, then sends position targets to `lowcmd` and `handcmd`. The robot repeatedly opens its arms and returns to the zero pose while moving its hands. Press Ctrl+C to exit. |
| `bash examples/multi_gear_assembly/3_test_dds_rate.sh` | Prints the receive rates for `lowstate` and `handstate` once per second. If both stay at zero, check the simulation log, DDS domain, topics, and network interface. Press Ctrl+C to exit. |
| `bash examples/multi_gear_assembly/4_test_zmq_rate.sh` | Opens an OpenCV window showing the head, left wrist, and right wrist streams and their measured frame rates. The script connects to ports `55555`, `55556`, and `55557` on `127.0.0.1`, respectively. Press `q` or Ctrl+C to exit. |

If the arm demo is waiting for state feedback, run the DDS rate monitor to confirm that the state topics are receiving messages. If the ZMQ preview is blank, check that the simulation was started with `--enable_cameras`, that `enable_zmq` is enabled for the relevant cameras in the YAML, and that the ports match the subscriber. The simulator can run headless while the OpenCV preview runs on a graphical desktop.

#### 🖥️ Windowed Mode

Watch the robot move in Isaac Sim alongside the DDS rate output and ZMQ camera feeds.

![DDS and ZMQ tests with Isaac Lab running in windowed mode](assets/gui.gif)

#### 💻 Headless Mode

Run with `--headless` and use the DDS and ZMQ subscribers to verify robot state and camera output.

![DDS and ZMQ tests with Isaac Lab running in headless mode](assets/headless.gif)

### 🥽 View the Ego Stream and Connect Meta Quest

The example streams the head camera over WebRTC at **1080p**, with a target of **30 FPS**.

1. **Open the video URL.** Connect the Quest and simulation host to a local network where they can reach each other. In the simulation log, find the LAN address under `Access URLs` and open it in the headset browser. The default URL has the form `https://<simulation-host-LAN-IP>:60003/`.
2. **Check the head camera.** Verify the host address, follow the browser prompts for the self-signed certificate, and click **Start Ego-View** to view `head_camera`. If the page fails to load, look for `Server started` in the log and verify the protocol, IP address, and port.
3. **Start teleoperation.** In a separate terminal, load the `pnd_teleoperation` environment and run `spteleop teleop adam_u webvr mink`. Follow the toolchain prompts to connect the Quest. Run the control process on the same host and in the same network namespace as the simulation so it can discover the DDS endpoints over `lo`. Match the DDS domain and topics to the YAML. The example uses domain `0` and namespace `/adam_u`. [pnd_teleoperation setup instructions](https://github.com/pndbotics/pnd_teleoperation)

The demo below uses a phone browser in place of the headset to show the Ego stream.

![Ego camera stream viewed in a phone browser](assets/ego.gif)

## 🛠️ Create a Custom Task

This walkthrough uses `my_task`. The experiment directory determines which YAML file is loaded. The `task_name` field in that YAML selects the Gymnasium environment. Multiple experiments can reference the same task ID.

### 📂 Create the Experiment Directory and Launcher

From the repository root, create the new experiment directory and copy the example parameters and launch script.

```bash
mkdir -p examples/my_task
cp examples/multi_gear_assembly/exp_params.yaml examples/my_task/exp_params.yaml
cp examples/multi_gear_assembly/1_start_isaacsim_venv.sh examples/my_task/start_isaacsim_venv.sh
```

`start_isaacsim_venv.sh` uses its parent directory name for `--experiment_name`, so it loads `examples/my_task/exp_params.yaml`.

### 🧩 Define the Environment in `simulation/tasks/`

Copy the example environment configuration.

```bash
cp simulation/tasks/adam_u_gears_assembly_env_cfg.py simulation/tasks/adam_u_my_task_env_cfg.py
```

Rename the scene and environment classes to `MyTaskSceneCfg` and `MyTaskEnvCfg`, then update the environment class to reference the new scene class.

- **Scene (`InteractiveSceneCfg`).** Put the scene USD files and their dependencies in [`simulation/tasks/models/scene/`](simulation/tasks/models/scene/). Define the USD paths, initial poses, and collision properties in [`simulation/tasks/configs/`](simulation/tasks/configs/). Give each asset a distinct `{ENV_REGEX_NS}/...` prim path. Import its configuration into the task and declare a field on the scene class, such as `workpiece = WORKPIECE_CFG`. Keep `robot = ADAM_U_CFG` when using Adam_U. [Example gear asset configuration](simulation/tasks/configs/factory_gears_configs.py)
- **Events (`EventsCfg`).** Reuse `randomize_object_pose("workpiece", pose_range=...)` or implement an event in [`simulation/tasks/mdps/events/`](simulation/tasks/mdps/events/), wrap it in `EventTermCfg`, and import and assign it to an `EventsCfg` field. The asset name in an event must match the scene field, as in `SceneEntityCfg("workpiece")`. When replacing props, update the associated events and the shader paths used for color randomization. Events with `mode="reset"` run when the environment resets or when you press **A** in the simulation window.
- **Observations (`ObservationsCfg`).** Keep the body and hand state observations for DDS publishing and retain `concatenate_terms = False`. Add a `get_camera_image` observation for each camera stream. Its `SceneEntityCfg` name, scene sensor field, and YAML camera key must match.
- **Actions (`ActionsCfg`).** For DDS control, retain the `joint_pos` action, the `robot` asset name, and `use_default_offset=True`. Match the action `scale` to `robot.action_scale` in the YAML.
- **Environment (`ManagerBasedRLEnvCfg`).** Combine the scene, observations, actions, events, rewards, and termination settings in the environment class. The launcher creates one environment.

### 📝 Register the Gymnasium Task

Add the following registration to [`simulation/tasks/__init__.py`](simulation/tasks/__init__.py). The YAML `task_name` must match the registered ID.

```python
gymnasium.register(
    id="ADAM_U_MY_TASK",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.adam_u_my_task_env_cfg:MyTaskEnvCfg",
    },
)
```

### ⚙️ Configure `exp_params.yaml`

Open `examples/my_task/exp_params.yaml` and change the top-level `task_name`. Keep the remaining settings from the example for the first launch, then adjust them once the environment starts successfully.

```yaml
task_name: ADAM_U_MY_TASK
device: cpu
seed: 42
```

| YAML field | Purpose and configuration |
| --- | --- |
| `task_name`, `device`, `seed` | Registered Gymnasium task ID, environment compute device, and random seed for resets. The example uses `cpu` and `42`. |
| `robot_type`, `hand_type`, `action_source`, `camera_type` | Use `adam_u`, `pnd_hand`, `dds`, and `isaacsim`, respectively, to reuse the example's control and camera setup. |
| `fix_waist`, `fix_neck` | When enabled, the DDS adapter uses `robot.initial_pose` for the corresponding commanded and reported joint positions. The example fixes the waist and leaves the neck movable. |
| `dds.domain_id`, `dds.hz`, `dds.namespace`, `dds.*_topic` | The example uses domain `0`, a target publish rate of `400` Hz, and namespace `/adam_u`. Topic names starting with `rt` are used directly. Other names are expanded as `rt{namespace}{topic}`. The simulator subscribes to `rt/adam_u/lowcmd` and `rt/adam_u/handcmd` and publishes `rt/adam_u/lowstate` and `rt/adam_u/handstate`. |
| `robot.initial_position`, `robot.initial_pose` | Robot root position after startup, in meters relative to the environment origin, and default joint angles in radians. |
| `robot.body_joints`, `robot.hand_joints`, `robot.action_scale` | Joint names must match the model. When reusing the Adam_U and PND hand interfaces, keep the example's ordering for the 19 body joints and 24 simulated hand joints. The action scale must be nonzero. The example uses `1.0`. |
| `cameras.<camera_name>.fps/width/height` | Sensor update rate and resolution. When adding a camera, read these parameters in its Python `CameraCfg` and mount the sensor in the scene. |
| `zmq.host`, `zmq.fps`, `zmq.<camera_name>` | Bind address, target frame rate, and per-camera settings. Set `enable_zmq` and assign a distinct `zmq_port` to each enabled camera. Choose `jpeg` or `webp` and set the corresponding `jpeg_quality` or `webp_quality`. |
| `webrtc.host`, `webrtc.fps`, `webrtc.<camera_name>` | Bind address, target frame rate, and per-camera settings. Set `enable_webrtc` and choose a preferred `webrtc_codec`. All enabled cameras share the same `webrtc_port`. The example enables only the head camera, binds to `0.0.0.0:60003`, and prefers H.264. |

`cameras.<camera_name>.fps` controls how often a sensor updates. `zmq.fps` and `webrtc.fps` set the target frame rates for their respective streams. For example, to view the head camera only over WebRTC, keep `webrtc.head_camera.enable_webrtc: true` and disable the ZMQ streams you do not need.

### ✅ Launch and Verify the Custom Task

```bash
bash examples/my_task/start_isaacsim_venv.sh
```

1. **Check task loading.** Confirm that `Config loaded` points to `examples/my_task/exp_params.yaml` and wait for `Environment created and reset`. If the task is unregistered, check the YAML `task_name`, the registered ID, and the module and class names in `env_cfg_entry_point`.
2. **Check the scene and events.** Confirm that the robot, new models, and cameras are in the intended positions. Press **A** to test reset events. If a prop fails to load, verify the USD and dependency paths. If an event cannot find an asset, check that its `SceneEntityCfg` name matches the scene field.
3. **Check the external interfaces.** Reuse the example's DDS and ZMQ tests when using the default parameters. If you change the DDS domain, topics, or ZMQ addresses and ports, update the constants in the relevant [`simulation/test/`](simulation/test/) scripts. For new cameras, check that the scene field, observation sensor name, and YAML camera key match.
