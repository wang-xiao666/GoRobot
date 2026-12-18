# GoRobot 双臂仿真与 ZED 2i 感知

GoRobot 使用 AVIATOR 的 MuJoCo 3.4.0 双臂和双手物理场景。ZED 2i 节点发布操作员骨骼，独立映射节点根据 URDF 计算关节目标。视觉控制需要显式启动，仅用于仿真。

![双臂初始位姿](docs/home.png)

## 双臂双手自主装配

在项目根目录运行 `./scripts/eyes.sh` 打开仿真。双臂从统一的待机姿态出发，根据两路 RGB 画面判断光轴或螺纹，自动抓住工具、对准并插入或旋拧。运行时无需提供示范或指定任务。右边两幅图显示控制器实际收到的最近一次相机采样。

运行 `./scripts/eyes.sh evaluate val --show` 观看并记录验证，或用 `./scripts/eyes.sh evaluate val --workers 6` 并行计算。真人录像用于学习动作，工件辨识和定位使用标定、光学标记与几何算法。在带标记、导向和棘轮的 MuJoCo 工位上，独立验证轴孔装配通过 839/840，螺纹旋拧通过 838/840。尚未进行实机验证。[操作与验证说明](docs/eyes/README.md) · [双臂回放](docs/eyes/validation.mp4) · [逐例结果](docs/eyes/val.jsonl)

## 旧版双臂装配与输入示范

运行 `./scripts/bimanual.sh` 即可观看两台 AR5 与两只 RH56E2 在 MuJoCo 中交替验证轴孔装配和螺纹旋拧。运行 `./scripts/bimanual.sh evaluate val --show` 可同步记录全量结果。

模型根据真人示范选择插入或旋拧，预测横向位移和右腕摆幅。夹具、手指目标、轴向行程、逆运动学和反馈控制仍由程序提供。左下角显示输入视频和模型选择。详见[训练与验证说明](docs/bimanual/video/README.md)、[正常示范](docs/bimanual/video/paired.mp4)和[交换示范](docs/bimanual/video/swapped.mp4)。[旧版时序对照](docs/bimanual/README.md)由程序指定任务。

## 旧版单臂合成视频实验

[轴孔装配和螺纹旋拧](docs/assembly/README.md)使用独立的 AR5 右臂仿真工位、带定位环的双视角合成视频和法兰电动主轴。独立验证的轨迹几何通过率分别为 840/840 和 825/840。详见[模型执行回放](docs/assembly/val-replay.mp4)及[分组验证结果](docs/assembly/val-summary.json)。尚未验证实机接触和拧紧扭矩。

运行 `./scripts/assembly.sh evaluate build/assembly val --show` 查看实时双视图仿真。空格暂停，`+` / `-` 调速，`N` 快进本例，`Esc` 关闭窗口并后台完成验证。只计算结果时使用 `--headless`。

运行 `./scripts/assembly.sh infer docs/assembly/val-thread-72631-00003.mp4 thread build/thread.csv` 可使用已训练模型输出相对动作。该命令不会启动硬件或改动遥操作配置。

## 本机启动

在项目根目录运行。终端一启动独立 ZMQ 总线和仿真。

```bash
./scripts/sim.sh
```

左键旋转，右键平移，滚轮缩放。按 C 切换双臂特写和原始座舱，R 恢复当前视角，Esc 关闭。双臂特写只过滤主窗口的显示，物理场景保持完整。默认关闭原 D436 仿真相机以节省渲染开销，ZED 不受影响。

终端二检查连接并启动人体和双手识别。按 Q 或 Esc 关闭预览。

```bash
./scripts/check_zed.sh
./scripts/zed2i.sh --show
```

正常的 ZED 2i 视频链路显示 5000 Mbps。独立的 HID 传感器接口显示 12 Mbps 属正常现象。视频为 480 Mbps 时默认退回 UVC 左目，单眼分辨率为 672×376，深度字段为空。使用 `--backend sdk` 可强制要求 SDK，使用 `--backend uvc` 可单独测试未校正的左目。只有 HID 时需检查连接。

其他启动方式如下。

```bash
# 无窗口运行 10 秒
./scripts/sim.sh --headless --duration 10
# 同时打开原始 D436 浮窗
GOROBOT_COCKPIT_CAMERA=1 ./scripts/sim.sh
# 只在本地显示，不发布数据
./scripts/zed2i.sh --show --no-publish --pose lite
# 单帧测试，输出 JSON 到标准输出
./scripts/zed2i.sh --image build/pose.jpg --frames 1 --json --no-publish
# 本机已下载 Stereolabs 官方 ZED 2 录制样例
./scripts/zed2i.sh --svo build/zed/runners.svo --show --no-publish
```

样例位于本机 build 缓存。重新获取可使用 [Google 人体样图](https://storage.googleapis.com/mediapipe-assets/pose.jpg)、[双手样图](https://storage.googleapis.com/mediapipe-assets/woman_hands.jpg)和 [Stereolabs SVO](https://support.stereolabs.com/articles/9966071424)。程序默认不录制画面。

## 双 ZED 2i

双机默认使用 [ChArUco 原图](<docs/calib.io_charuco_200x150_5x5_15_11_DICT_4X4(1).pdf>)，当前 A4 打印件五格实测总宽为 100 mm，已写入 [配置](config/dual_zed.yaml) 的 `board_mm`。换纸时按实测值更新，也可用 `--board-mm` 指定。HD720 远距离可用同图案的 [A3 放大版](docs/charuco-A3-270mm.pdf)。第一次使用时按[双机接线、标定和复核指南](docs/dual-zed.md)操作。

```bash
./scripts/dual_zed.sh check
./scripts/dual_zed.sh calibrate --auto
./scripts/dual_zed.sh verify --auto
./scripts/teleop.sh --dual
```

可用 `./scripts/teleop.sh --dual --side-palms` 启用侧视手掌融合。仿真默认使用速度前馈，运行 `GOROBOT_FEEDFORWARD=0 ./scripts/teleop.sh --dual` 可对照原控制。详见[优化记录和复测方法](docs/teleop-optimization.md)。

## 骨骼遥操作

双 ZED 使用带滑窗估计、目标频率为 100 Hz 的异步 IK、双臂及机械手碰撞约束和关节空间 MPC 的 AVIATOR 仿真，请运行以下命令。单机去掉 `--dual`。该模式需要新版仿真节点，原来的 `classic` 仍是默认选项。详见[适用边界与录像回放验收](docs/teleop-optimization.md)。

```bash
cmake --build build --target simulation aviator_bus -j6
GOROBOT_ALGORITHM=horizon ./scripts/teleop.sh --dual
```

试用基于骨段协方差的观测修正、短时预测和双臂联合求解，运行 `GOROBOT_ALGORITHM=advanced ./scripts/teleop.sh --dual`。省略环境变量使用原算法。四段录像的整段仿真跟随改善有限，部分 P95 偏高，详见[分模块开关和对照数据](docs/teleop-optimization.md#2026-12-17-人体状态估计与双臂联合求解)。

建议直接运行 `./scripts/teleop.sh`。AVIATOR 默认启用[独立人体骨架与运动记忆](docs/teleop-optimization.md#独立人体骨架与运动记忆)。双臂按躯干相对姿态绝对映射。肘腕短时遮挡时最多预测 150 ms，橙色圆环表示预测，红色表示保持。

AVIATOR 各模式都在逆运动学求解前抑制静止时的骨骼抖动。原始画面上的检测点仍可能抖动。手指独立跟随，详见[静止判定与复测](docs/teleop-optimization.md#静止时隔离骨骼识别抖动)。

需要预先提供骨长时可运行 `./scripts/teleop.sh --calibrate`，按卡通提示平举双臂，再屈肘向上。每步约 1 秒。完成后放松双臂，在相机窗口按空格开始。按 `C` 重新校准，按 `S` 跳过。默认启动时自动估计骨长。详见[校准动作图和重叠处理](docs/teleop-optimization.md#关节点重叠与人体骨长校准)。

默认启用[躯干与肩带联合估计](docs/teleop-optimization.md#躯干与肩带联合估计)，无需初始零位。相机窗口的 `Torso FULL` 表示补偿转腰和身体倾斜，`Torso YAW` 表示只更新水平朝向。髋部被桌面挡住时可继续转腰，完整前倾补偿需要双髋可见。长时间丢失双肩参考时双臂暂停跟随。

[视觉遥操作优化方案](docs/teleop-optimization.md)包含深度融合、运动平滑、手部独立跟踪和验收方法。AVIATOR 默认启用[双掌协同与肩部防翻转](docs/teleop-optimization.md#双掌靠拢和右肩翻转)。靠拢时根据双掌相对位置修正腕点，可能小幅改变肘角。该功能需要双侧可靠的手部深度，腕心最小间距约束单独生效。

桌面上运行以下命令可同时打开 ZED 骨骼预览和双臂仿真。关闭其中一个窗口或按 Esc 即可退出整组进程。

```bash
./scripts/teleop.sh
```

左窗在相机原图上用黄色标注人体骨骼，绿色标注手部骨骼，顶部显示输入模式、处理帧率与点数，底部根据仿真反馈显示左右臂和手的状态。右窗展示 MuJoCo。面向相机，让双侧肩、肘、腕和手掌都入镜，采用绝对映射，起始姿势不会被设成零点。Bend 依次显示人体估计、补偿目标、仿真实测的肘部屈曲角，0° 表示伸直。双窗口默认使用配置中的 Pose Full，可用 `./scripts/teleop.sh --pose heavy` 切换。底部第一行显示仿真反馈，第二行显示臂的坐标来源、手部关联状态和手指目标是否更新。USB 2.0 模式下显示 `UVC / No depth`，此时人体三维关节来自模型估计。需要强制使用双目深度时运行 `./scripts/teleop.sh --backend sdk`。

**双窗口录像默认开启。** 每次运行 `./scripts/teleop.sh` 都会在 `recordings/日期-时间-随机后缀/` 建立独立目录。终端会打印保存路径。关闭窗口或按 Ctrl+C 后，等终端提示保存完成。录像包含相机拍到的人和环境，仅保存在本机，不采集麦克风和桌面其他窗口。默认目录已加入 `.gitignore`，历史录像不会自动删除。可用 `GOROBOT_RECORD_DIR=/path/to/directory ./scripts/teleop.sh` 更改位置，用 `GOROBOT_RECORD=0 ./scripts/teleop.sh` 临时关闭。

- `paired.mp4` 为 1920×760 的 H.264 并排录像，左边是骨骼、校准引导和状态栏，右边是当前 MuJoCo 视角。两个窗口按主机单调时钟以 30 Hz 采样。底部的秒数与播放时间对应，`age` 是采样时距离该窗口最近一帧的毫秒数。画面未更新时保留上一帧，超过 150 ms 会以橙色提示。两路渲染和识别异步运行，录像保留实际可见的响应延迟。
- `frames.jsonl` 每行对应一个录像帧。按 `t_ms` 查找视频时间。用 `operator.camera.sequence` 和 `operator.command.source_sequence` 区分画面与映射输入帧。查看 `operator.command.tracking` 中的坐标来源、手部关联、肘角等信息，并与 `operator.arms`、`operator.hands` 的仿真反馈对照。反馈是相机窗口绘制状态栏时的最新快照，独立的采样时间见各项 `sample_mono_us`。窗口尚未就绪时对应项为空。
- `sim.log` 保存本轮仿真启动与运行信息。首次更新到支持录像的版本时，在项目目录执行 `uv pip install -r requirements.txt` 并重新运行 `./scripts/build.sh`。

为排查识别异常，新版日志的 `operator.camera` 还保存双髋、肩肘腕六点、手部关键点、深度质量、图像尺寸与内参。与录像一同保存在本机，关闭录像也会关闭该记录。

也可分别打开三个终端，此方式不自动录制。等仿真显示 `vision control ready`，再启动映射和相机。

```bash
# 终端一，代替普通的 sim.sh
./scripts/sim.sh --retarget
# 终端二
./scripts/retarget.sh
# 终端三
./scripts/zed2i.sh --backend sdk --show
```

无相机时，只运行终端一和 `./scripts/retarget.sh --demo`。更换机械臂和机械手请见[换机配置、绝对映射和故障排查](docs/retarget.md)。默认仿真仍使用原设备服务，视觉控制模式独占仿真，关闭设备服务和座舱相机。

## 数据接口

| 功能 | 地址或话题 |
|---|---|
| 总线发布端连接 / 订阅端连接 | 127.0.0.1 端口 5855 / 5856 |
| 仿真设备服务 | 127.0.0.1 端口 5858 |
| 模拟双臂和手反馈 | `arm.state`、`hand.state` |
| ZED 骨骼观测 | `camera.skeleton` + UTF-8 JSON，两帧 |
| 仿真关节目标 | `retarget.joints` + UTF-8 JSON，独立关节和联动关节分开发布 |
| ZED 左目预览 | 5862，`camera.rgb.zed2i` + 元数据 JSON + JPEG，三帧 |
| D436 仿真 | `camera.detection` 和可选的 5861 预览，关闭时报告 OFFLINE |

相机参数在 [config/zed2i.yaml](config/zed2i.yaml)。默认 HD720、60 FPS、NEURAL 深度、Pose Full、最多两只手。60 FPS 是相机配置，人体和手部模型对同一帧并行推理，实际消息频率取决于负载。

### ZED 画面偶发错位

实机测试中曾出现单帧左右目同时横向错位、有效深度骤降，下一帧恢复的现象。设置 `camera.frame_guard: true`（默认）后，SDK 实时采集会在推理、显示和发布前检查图像和深度。相隔不到 200 ms 的两帧若采样灰度平均绝对差超过 30、超过 35% 的采样点灰度差大于 25，且有效深度占比降至上次采纳值的 60% 以下，则跳过该帧。日志会显示 `ZED skipped suspect stereo frame`。正常帧无需等待下一帧，丢弃的帧不会生成控制消息。SDK 主动报告损坏时可连续跳过 5 帧，持续报错则退出。UVC 和 SVO 回放不受影响。

该检查针对固定机位，快速搬动相机或突然遮挡镜头也可能触发。要对照原始表现，可暂设 `frame_guard: false` 并运行 `./scripts/zed2i.sh --backend sdk --show --no-publish`。如果错位频繁，可将同一配置中的 `fps` 改为 `30` 降低 USB 负载，代价是采样间隔变长。持续明暗波动、灯光横纹或桌面窗口闪烁需要单独排查。

- `CameraSkeleton` 包含 `source`、`frame_id`、主机收到帧的单调时间 `sample_mono_us`、SDK 图像时间 `sensor_us` 和相机内参。两个时间戳的时基不同。
- `pose` 为 33 点或空数组，左右肩为 11/12，肘为 13/14，腕为 15/16。`hands` 每项包含 21 个 `landmarks`、模型原始 `mp_label` 和分数。未进行镜像修正、腕部关联或跨帧身份锁定。
- `x,y` 为图像归一化坐标，`z` 为模型相对深度。`model_m` 是模型局部三维坐标，人体原点为髋部中心，手部原点为手的几何中心。二者不能直接相减。
- `camera_m` 通过同帧 5×5 邻域稳健深度中值和校正左目内参反投影，`depth_quality` 综合 SDK 深度置信度、有效点比例和深度离散度，单位米，右、下、前为正轴。无效时为 null。遮挡、背景混入和皮肤表面与关节中心偏移都会引入误差。
- `valid` 仅表示检测到人体或至少一只手。空帧发布 SEARCHING。接入运动控制前还要检查时间、可见性、左右手归属及深度有效性。

## 模型与构建

源项目为本机 AVIATOR 的 `23a3cd50fc7e723a56272142fe7450d9311099fb`。已复制完整 third_party、common、模型与仿真所需配置，保留 [原项目许可](LICENSE.AVIATOR) 和第三方各自许可。无需引用原仓库。当前构建只包含总线、仿真及其依赖，不构建飞控、硬件驱动和完整 Core 规划器。

模型包含两条七轴 AR5-5_07 和 RH56E2 左右手。每手沿用六通道 RH56FTP 仿真接口和手指联动约束。原模型通过 TCP 焊接模拟轮盘抓握，手指无独立接触碰撞，不适用于验证自由物体的指尖接触力。物理步长 1 ms。

Google [Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) 的 Lite、Full、Heavy 以及 [Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) 位于 `models/mediapipe`。下载脚本固定 float16 v1 并校验 SHA-256。

在 Ubuntu 22.04 x86_64、Python 3.10、CMake 3.22+、G++ 11、pkg-config、uv 环境下重建可执行以下命令。

```bash
uv venv --python /usr/bin/python3
uv pip install -r requirements.txt
python3 scripts/download_models.py
python3 scripts/local_deps.py
./scripts/build.sh -DAVIATOR_SIMULATION_TEST_EGL=ON
source scripts/gpu_env.sh
ctest --test-dir build --output-on-failure
.venv/bin/python scripts/render_home.py
```

本地依赖脚本按 apt 索引下载、校验并解包到 .deps，不修改系统。已通过系统安装 scripts/ubuntu-packages.txt 列出的包时可跳过。无 EGL 驱动时将测试选项改为 OFF。

## ZED SDK

本机 [ZED SDK 5.6.1](https://www.stereolabs.com/developers/release) 位于 `~/.local/opt/zed-5.6.1`，配套 pyzed 5.6、CUDA 13 运行时和 TensorRT 10.13。启动脚本自动加载环境。单独使用 SDK 工具时先执行 `source scripts/zed_env.sh`，运行 Python 时使用 `.venv/bin/python`。本机已完成以下安装步骤。

```bash
./scripts/install_zed.sh
./scripts/zed_permissions.sh
./scripts/check_zed.sh
```

权限脚本通过系统认证安装 `/etc/udev/rules.d/71-gorobot-zed2i.rules`，仅为当前桌面用户开放 ZED 2i 的传感器设备。当前内核 NVIDIA 595.99.02 与已更新的系统用户库 595.112.07 不一致。GoRobot 脚本临时使用 .deps 中从本机 apt 缓存提取的同版库。正常重启加载新驱动后会自动使用系统版本。

## 排查视频掉线

先执行 `./scripts/check_zed.sh`，若仅有 `ZED-2i HID INTERFACE`，说明系统当前只识别了传感器。运行以下命令可以同时观察 USB 速率和内核插拔事件。

```bash
lsusb -t
journalctl -k --since '5 min ago' --no-pager | grep -Ei 'ZED|SuperSpeed|USB disconnect|uvcvideo'
```

本机曾在 USB 路径 `4-3` 以 5000 Mbps 成功打开 HD720@60 和 NEURAL 深度。若该路径反复消失，先重新插紧相机端 USB-C 并固定线缆，优先使用主板后置 USB 3 口直连，再换已验证支持 5 Gbps 的线做对照。可参考 [Stereolabs USB 排查说明](https://support.stereolabs.com/articles/2190934729)。

重连后用 `./scripts/zed2i.sh --backend sdk --show --no-publish` 复测。让左右镜头都能看到纹理丰富的场景，再让上半身和双手入镜。SDK 状态 AVAILABLE 只表示可以尝试打开相机，预览中的骨架线才表示识别成功。
