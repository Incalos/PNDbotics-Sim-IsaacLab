# PNDbotics Sim IsaacLab

> **中文文档**: README_CN.md | **English Documentation**: [README.md](./README.md)

## 📖 项目介绍

PNDbotics Sim IsaacLab 是基于 Isaac Lab 的 Adam_U 机器人仿真平台。它将机器人及灵巧手的物理仿真接入真机使用的 DDS 通信接口，并提供头部和双腕相机的实时图像流。配合遥操工具链 [pnd_teleoperation](https://github.com/pndbotics/pnd_teleoperation)，可通过 Meta Quest 在局域网内进行第一人称 VR 遥操。

### 🤖 机器人仿真与任务配置

仿真环境包含 Adam_U 本体、PND 灵巧手和机载相机。任务以 Gymnasium 环境注册，使用 Isaac Lab 配置组织场景资产、关节动作、观测和重置事件。场景文件定义物体的初始位姿、碰撞和物理属性，事件可在环境重置时更新物体位置或外观。实验 YAML 选择要运行的任务，并设置机器人初始姿态、相机分辨率、通信参数和随机种子。同一任务可以供多套实验配置复用。

### 🔌 DDS 控制与状态反馈

控制端通过 `lowcmd` 和 `handcmd` 下发关节目标位置。仿真端按模型的关节顺序将指令转换为 Isaac Lab 动作，再通过 `lowstate` 和 `handstate` 返回仿真状态。本体状态包含关节位置、速度和力矩，手部适配器负责在 12 个 DDS 控制值与 24 个仿真手部关节之间转换。沿用相同消息和话题的真机客户端可复用控制与状态订阅代码。

### 🎥 多视角图像与 Ego 预览

头部和左右腕部相机分别提供第一人称视角和手部操作视角。仿真将 RGB 相机观测写入图像缓冲区，可通过 ZMQ 发布 JPEG 或 WebP 图像，也可通过 WebRTC 向浏览器推流。实验配置可单独启用每路传输，并设置相机分辨率、传感器更新频率和流发布目标帧率。

### 🥽 Meta Quest 遥操

头显浏览器通过 WebRTC 查看 Ego 画面，`pnd_teleoperation` 的 Adam_U WebVR 客户端处理遥操输入并通过 DDS 下发控制目标。仿真端的 DDS 当前绑定本机回环接口，控制端与仿真应在同一主机、同一网络命名空间内运行。头显通过局域网访问视频与遥操入口。

## 📁 代码结构

运行时，`simulation/sim_main.py` 读取实验参数并创建任务环境。DDS 指令经动作模块进入环境，相机和机器人状态由观测模块读出，再由对应的发布器对外提供。

| 路径 | 用途 |
| --- | --- |
| [`simulation/sim_main.py`](simulation/sim_main.py) | 仿真入口，负责读取实验参数、初始化 Isaac Sim、推进环境和管理服务的启停。 |
| [`simulation/tasks/`](simulation/tasks/) | 注册 Gymnasium 任务，并组合各任务的场景、动作、观测、事件、奖励和终止配置。 |
| [`simulation/tasks/configs/`](simulation/tasks/configs/) | 组织机器人、相机及场景资产配置，定义模型路径、安装位置、初始状态和物理属性。 |
| [`simulation/tasks/mdps/`](simulation/tasks/mdps/) | 存放任务配置引用的观测和事件实现。 |
| [`simulation/tasks/mdps/events/`](simulation/tasks/mdps/events/) | 定义环境事件，包括重置时的物体位姿和外观随机化。 |
| [`simulation/tasks/mdps/observations/`](simulation/tasks/mdps/observations/) | 从环境中读取机器人关节状态和相机图像，并将数据提供给通信模块。 |
| [`simulation/tasks/models/`](simulation/tasks/models/) | 存放任务配置引用的本地模型及其依赖资源。 |
| [`simulation/tasks/models/adam_u/`](simulation/tasks/models/adam_u/) | 存放 Adam_U 的 URDF 和 DAE、STL 网格。 |
| [`simulation/tasks/models/scene/`](simulation/tasks/models/scene/) | 存放场景和道具的 USD 模型及材质、纹理等依赖。 |
| [`simulation/dds_communication/`](simulation/dds_communication/) | 管理本体与灵巧手的 DDS 发布和订阅，适配协议消息与仿真数据。 |
| [`simulation/robot_action/`](simulation/robot_action/) | 创建和管理动作源，按环境关节顺序填充动作张量。 |
| [`simulation/camera_stream/`](simulation/camera_stream/) | 根据实验配置创建相机对象，管理图像缓冲区，并注册图像发布任务。 |
| [`simulation/utils/`](simulation/utils/) | 提供共享内存、频率调度、ZMQ 和 WebRTC 发布器等公共组件。 |
| [`simulation/test/`](simulation/test/) | 提供仿真联调入口，用于发送控制指令、监测 DDS 接收频率和检查图像流。 |
| [`examples/`](examples/) | 按实验存放参数文件、启动脚本和联调脚本。 |
| [`assets/`](assets/) | 存放 README 引用的演示媒体。 |

## ⚙️ 环境配置

- **系统与显卡**：Ubuntu，NVIDIA GPU 和兼容 CUDA 12.8 的驱动。可用 `nvidia-smi` 查看。
- **仿真依赖**：Python 3.11、Isaac Lab 2.3.2.post1、Isaac Sim 5.1.0.0。PyTorch 2.7.0 和 torchvision 0.22.0 来自 cu128 索引。

在 Ubuntu 终端运行下面的命令。安装脚本以当前目录为项目根目录，因此应先进入刚克隆的仓库。

```bash
sudo apt-get update
sudo apt-get install -y git curl cmake build-essential openssl

git clone https://github.com/Incalos/PNDbotics-Sim-IsaacLab.git
cd PNDbotics-Sim-IsaacLab
bash ./install.sh
```

[`install.sh`](install.sh) 会检查或安装 uv，通过 apt 补齐 TurboJPEG 和音视频依赖，再按 `uv.lock` 创建 `.venv`。脚本将 Cyclone DDS 编译到 `dependencies/cyclonedds/install/`，把 `pnd_sdk_python` 安装到虚拟环境，并在 `simulation/utils/certificates/` 生成 WebRTC 所需的 `cert.pem` 和 `key.pem`。

## 🚀 快速运行多齿轮装配案例

### ▶️ 启动仿真

```bash
bash examples/multi_gear_assembly/1_start_isaacsim_venv.sh
```

脚本从目录名得到实验名 `multi_gear_assembly`，加载该目录下的 [`exp_params.yaml`](examples/multi_gear_assembly/exp_params.yaml)，并按 `task_name` 创建 `ADAM_U_MULTI_GEAR_ASSEMBLY` 环境。场景包括 Adam_U、工作台、齿轮底座和大、中、小三个待装配齿轮。

- **仿真就绪**。日志依次出现 `Config loaded`、`Environment created and reset` 和 `Entering main loop`。等待 `Robot relocated to ...` 后开始发送遥操或测试指令。
- **重置道具**。仿真窗口获得焦点时，按 **A** 可再次随机化三个齿轮的位姿和颜色。该快捷键只执行重置事件，机器人保持当前控制流程。装配结果通过窗口或相机流观察，案例的奖励与终止配置为空。

**无窗口运行**：在 [启动脚本](examples/multi_gear_assembly/1_start_isaacsim_venv.sh) 的最后一条命令追加 `--headless`，保留 `--enable_cameras`。

```bash
uv run simulation/sim_main.py --experiment_name="${EXPERIMENT_NAME}" --enable_cameras --headless
```

保存后重新执行启动脚本。仿真继续渲染相机并发布图像，可通过外部订阅端查看画面。

### 🧪 验证 DDS 和相机流

演示配置下，DDS 以 **400 Hz** 为目标发布状态。ZMQ 发布三路图像，头部为 **1080p**（1920 × 1080），左右腕部均为 **480p**（640 × 480），目标帧率均为 **30 FPS**。订阅端脚本会显示实际接收频率和帧率。

保持仿真运行，在其他终端执行以下脚本。脚本使用案例默认的 DDS 话题和 ZMQ 端口。

| 命令 | 效果 |
| --- | --- |
| `bash examples/multi_gear_assembly/2_adam_u_open_arms.sh` | 按 Enter 开始。脚本先等待 `lowstate`，再向 `lowcmd` 和 `handcmd` 发送目标位置。机器人循环展臂、回零并联动手部。按 Ctrl+C 退出。 |
| `bash examples/multi_gear_assembly/3_test_dds_rate.sh` | 每秒打印 `lowstate` 和 `handstate` 的接收频率。若持续为 0，检查仿真日志及 DDS 域、话题和网络接口。按 Ctrl+C 退出。 |
| `bash examples/multi_gear_assembly/4_test_zmq_rate.sh` | 在图形桌面打开 OpenCV 窗口，显示头部、左腕和右腕画面及实测帧率，分别订阅 `127.0.0.1` 的 `55555`、`55556`、`55557` 端口。按 `q` 或 Ctrl+C 退出。 |

如果展臂脚本卡在等待状态，可先运行 DDS 频率监测，确认状态话题已经收到消息。如果 ZMQ 窗口无画面，检查仿真是否保留 `--enable_cameras`，以及 YAML 中对应相机是否开启 `enable_zmq`、端口是否与订阅脚本一致。仿真可无窗口运行，OpenCV 预览仍需在图形桌面中打开。

#### 🖥️ 有窗口运行

可在 Isaac Sim 窗口观察机器人动作，并与 DDS 监测输出和相机画面对照。

![Isaac Lab 有窗口运行的 DDS 和 ZMQ 测试](assets/gui.gif)

#### 💻 无窗口运行

使用 `--headless` 运行，通过 DDS 和 ZMQ 订阅端验证仿真状态与相机输出。

![Isaac Lab 无窗口运行的 DDS 和 ZMQ 测试](assets/headless.gif)

### 🥽 查看 Ego 画面并接入 Meta Quest

案例默认通过 WebRTC 提供 **1080p** 头部画面，目标帧率为 **30 FPS**。

1. **打开视频地址**。将 Quest 和仿真主机接入可互通的局域网。从仿真日志的 `Access URLs` 中找到局域网地址，在头显浏览器访问。默认地址形如 `https://<仿真主机局域网 IP>:60003/`。
2. **确认头部画面**。核对主机地址，按浏览器提示处理自签名证书，然后点击 **Start Ego-View**，确认 `head_camera` 有画面。页面未打开时，先确认服务日志已出现 `Server started`，再核对协议、主机 IP 和端口。
3. **启动遥操控制**。在独立终端加载遥操工具链环境 [pnd_teleoperation](https://github.com/pndbotics/pnd_teleoperation)，运行 `spteleop teleop adam_u webvr mink`，按工具链提示连接 Quest。控制端需与仿真在同一主机、同一网络命名空间运行，并能通过回环接口 `lo` 发现仿真的 DDS 端点。按当前 YAML 核对域和话题，案例使用域 `0`、命名空间 `/adam_u`。

下方演示使用手机浏览器代替头显展示 Ego 画面。

![手机浏览器中的 Ego 视角画面](assets/ego.gif)

## 🛠️ 创建自定义任务

以下以 `my_task` 为例。实验目录决定加载哪份 YAML，其中的 `task_name` 决定创建哪个 Gymnasium 环境。同一个任务 ID 可供多个实验复用。

### 📂 创建实验目录和启动脚本

在仓库根目录创建实验目录，再复制案例的参数和启动脚本。

```bash
mkdir -p examples/my_task
cp examples/multi_gear_assembly/exp_params.yaml examples/my_task/exp_params.yaml
cp examples/multi_gear_assembly/1_start_isaacsim_venv.sh examples/my_task/start_isaacsim_venv.sh
```

`start_isaacsim_venv.sh` 以所在目录名作为 `--experiment_name`，因此会加载 `examples/my_task/exp_params.yaml`。

### 🧩 在 `simulation/tasks/` 定义环境

复制案例的环境配置。

```bash
cp simulation/tasks/adam_u_gears_assembly_env_cfg.py simulation/tasks/adam_u_my_task_env_cfg.py
```

将场景和环境类分别改名为 `MyTaskSceneCfg`、`MyTaskEnvCfg`，并让环境类引用新的场景类。

- **场景 `InteractiveSceneCfg`**。将新场景的 USD 及依赖放入 [`simulation/tasks/models/scene/`](simulation/tasks/models/scene/)，在 [`simulation/tasks/configs/`](simulation/tasks/configs/) 定义 USD 路径、初始位姿和碰撞等属性。为每项资产指定独立的 `{ENV_REGEX_NS}/...` Prim 路径，然后导入配置并在场景类中声明字段，例如 `workpiece = WORKPIECE_CFG`。沿用 Adam_U 时保留 `robot = ADAM_U_CFG`。[齿轮资产配置示例](simulation/tasks/configs/factory_gears_configs.py)
- **事件 `EventsCfg`**。可复用 `randomize_object_pose("workpiece", pose_range=...)`。也可在 [`simulation/tasks/mdps/events/`](simulation/tasks/mdps/events/) 新增事件，实现函数并封装成 `EventTermCfg`，再导入任务配置并赋给 `EventsCfg` 字段。事件引用的资产名须与场景字段一致，例如 `SceneEntityCfg("workpiece")`。替换道具时同步更新相关事件和颜色随机化所用的 Shader 路径。环境重置或在窗口内按 **A** 时会执行 `mode="reset"` 的事件。
- **观测 `ObservationsCfg`**。保留本体和手部状态观测以发布 DDS 状态，并保留 `concatenate_terms = False`。为每路需发布的相机添加 `get_camera_image` 观测，确保 `SceneEntityCfg` 名称、场景传感器字段和 YAML 相机键一致。
- **动作 `ActionsCfg`**。沿用 DDS 控制时，保留 `joint_pos` 动作、`robot` 资产名和 `use_default_offset=True`，并让动作 `scale` 与 YAML 的 `robot.action_scale` 一致。
- **环境 `ManagerBasedRLEnvCfg`**。在环境类中组合场景、观测、动作、事件、奖励和终止配置。启动入口固定创建一个环境。

### 📝 注册 Gymnasium 任务

在 [`simulation/tasks/__init__.py`](simulation/tasks/__init__.py) 添加以下注册项。YAML 中的 `task_name` 必须与注册 ID 一致。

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

### ⚙️ 配置 `exp_params.yaml`

打开 `examples/my_task/exp_params.yaml`，先修改顶层的 `task_name`，并保留从案例复制的其余配置，确认环境能启动后再逐项调整。

```yaml
task_name: ADAM_U_MY_TASK
device: cpu
seed: 42
```

| YAML 字段 | 代码中的作用与配置要求 |
| --- | --- |
| `task_name`、`device`、`seed` | 分别指定已注册的 Gymnasium ID、环境计算设备与重置种子。案例使用 `cpu`、`42`。 |
| `robot_type`、`hand_type`、`action_source`、`camera_type` | 复用案例链路时分别填 `adam_u`、`pnd_hand`、`dds`、`isaacsim`。动作工厂通过 DDS 接收目标关节位置。 |
| `fix_waist`、`fix_neck` | 启用时，DDS 适配器使用 `robot.initial_pose` 覆盖对应关节的指令位置及发布状态中的位置值。案例固定腰部，颈部可动。 |
| `dds.domain_id`、`dds.hz`、`dds.namespace`、`dds.*_topic` | 案例使用域 `0`、发布目标频率 `400` Hz、命名空间 `/adam_u`。以 `rt` 开头的话题直接使用，其余拼接为 `rt{namespace}{topic}`。仿真订阅 `rt/adam_u/lowcmd` 和 `rt/adam_u/handcmd`，发布 `rt/adam_u/lowstate` 和 `rt/adam_u/handstate`。 |
| `robot.initial_position`、`robot.initial_pose` | 启动后机器人的根位置（相对环境原点，米）和关节默认角度（弧度）。 |
| `robot.body_joints`、`robot.hand_joints`、`robot.action_scale` | 关节名必须与模型匹配。沿用 Adam_U 和 PND 手接口时，保留案例中 19 个本体关节和 24 个仿真手部关节的顺序。动作缩放须非零，案例为 `1.0`。 |
| `cameras.<相机名>.fps/width/height` | 相机更新频率和分辨率。新增相机时，在 Python 的 `CameraCfg` 中读取这些参数并挂载传感器。 |
| `zmq.host`、`zmq.fps`、`zmq.<相机名>` | 设置绑定地址、目标帧率和单路参数。通过 `enable_zmq` 启用，每路分配独立的 `zmq_port`。可选 `jpeg` 或 `webp`，并配置对应的 `jpeg_quality` 或 `webp_quality`。 |
| `webrtc.host`、`webrtc.fps`、`webrtc.<相机名>` | 设置绑定地址、目标帧率和单路参数。通过 `enable_webrtc` 启用，`webrtc_codec` 指定首选编码。各启用相机使用相同的 `webrtc_port`。案例仅启用头部相机，绑定 `0.0.0.0:60003`，首选 H.264。 |

配置相机时，`cameras.<相机名>.fps` 决定传感器的更新频率，`zmq.fps` 和 `webrtc.fps` 分别设置传输目标帧率。例如，只通过 WebRTC 看头部画面时，可以保留 `webrtc.head_camera.enable_webrtc: true`，同时关闭不需要的 ZMQ 输出。

### ✅ 启动并验证新任务

```bash
bash examples/my_task/start.sh
```

1. **检查任务加载**。确认 `Config loaded` 指向 `examples/my_task/exp_params.yaml`，并等待 `Environment created and reset`。若提示任务未注册，核对 YAML 的 `task_name`、注册 ID 和 `env_cfg_entry_point` 中的模块路径及类名。
2. **检查场景和事件**。确认机器人、新模型和相机出现在预期位置。按 **A** 验证重置事件。如果道具加载失败，检查 USD 文件及其依赖路径。如果事件找不到资产，检查 `SceneEntityCfg` 使用的名称是否与场景字段一致。
3. **检查对外接口**。沿用默认参数时，直接复用多齿轮装配案例的 DDS 和 ZMQ 测试。若修改 DDS 域、话题或 ZMQ 地址和端口，同步更新 [`simulation/test/`](simulation/test/) 对应脚本中的固定值。新增相机时，核对场景字段、观测中的传感器名称和 YAML 相机键。
