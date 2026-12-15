# 用人体骨骼控制不同的机械臂和手

[运行方式](../README.md#骨骼遥操作) · [AVIATOR 整机配置](../config/retarget/aviator.yaml) · [分体机械臂与反向夹爪配置](../config/retarget/gantry.yaml)

## 独立估计人体骨架

可单独使用 `nodes.retarget.skeleton.HumanSkeleton`，无需加载机器人。每个相机会话持续复用一个实例。`frame.arms["left"].observation.body` 为滤波后的肩到腕、肩到肘两个向量。帧被拒绝时 `frame` 为 `None`，单臂暂时不可用时该侧 `body` 为 `None`。双臂的状态与真实观测时间分别保存在 `state` 和 `sample_us`。

```python
from nodes.retarget.skeleton import HumanSkeleton

human = HumanSkeleton({"reference_frame": {"mode": "torso"}, "prediction_ms": 150})
# 在接收相机消息的循环里调用，now_us 与相机使用同一单调时钟。
frame = human.process(message, now_us, clock_id)
```

AVIATOR 已经启用该模块。自定义映射配置设置顶层 `reconstruction: true` 启用运动记忆。配置、状态颜色和录像对照测试见[独立人体骨架与运动记忆](teleop-optimization.md#独立人体骨架与运动记忆)。

## 操作者参考系

AVIATOR 默认采用躯干绝对参考系。双髋可靠时使用胸廓三维朝向，坐姿遮挡髋部时根据肩线更新水平朝向。切换 `reference_frame.mode` 可选 `torso`、`torso_yaw` 或 `camera`，旧配置默认 `camera`。设置方法、补偿边界和测试结果见[躯干与肩带联合估计](teleop-optimization.md#躯干与肩带联合估计)。

## 双掌协同和异常恢复

AVIATOR 的双掌靠拢约束、肩部换解与累计行程限制、换机参数及录像验证见[优化文档](teleop-optimization.md#双掌靠拢和右肩翻转)。近距离时双臂共享掌心相对目标，肘部可以偏离独立映射角。

## 换机器人时改什么

映射节点只需要 URDF 的运动学信息和一份 YAML。URDF 描述结构、转轴、限位和联动关系。操作员左手对应哪条链、机械臂的初始姿态、基座安装方向、夹爪的闭合方向需要在 YAML 指定。网格、惯量、控制器和驱动程序不参与逆运动学。

1. 把展开后的 URDF 放到项目中。用以下命令查看根链接、每条链的父子关系、关节和联动来源。

   ```bash
   ./scripts/retarget.sh --inspect-urdf models/urdf/AR5-5_07L-W4C4A2.urdf
   ./scripts/retarget.sh --inspect-urdf models/urdf/RH56E2_L.urdf
   ```

2. 从上述两个 YAML 示例中选择一种复制。路径相对 YAML 所在目录。整机共用顶层 `urdf`，分体文件分别放在 `arm.urdf` 和 `hand.urdf`。可只配置一侧，也可省略 `hand`。两侧重复使用同名模型时设置不同的 `prefix`，配置中仍写原名。
3. 为每侧指定 `arm.base`、`arm.tip` 和 `home`。前两个是链接名，建议选基座和腕部。初始值按基座到腕部的独立关节顺序填写，与接收端初始姿态对齐，旋转用弧度，平移用米。建议避开完全伸直的奇异姿态。可选 `elbow` 是链内肘部链接名。腕部另有固定安装板时，用 `tool_xyz` 和 `tool_rpy` 表示从 tip 到目标腕部的固定变换，已包含安装板时无需重复配置。
4. 为每侧指定 `camera_to_base`。它是将所选参考系中的向量旋转到该侧基座坐标系的 3×3 矩阵，可写在顶层或各自的 `arm` 中。默认假设人面向相机，向相机伸手、向人体左侧移、抬手分别对应整机的 +X、+Y、+Z。若单独的臂基座相对整机旋转为 R，该侧矩阵为 R 的转置乘整机矩阵。相对位移会抵消固定的坐标原点偏差。
5. 填写 `hand.base` 和 `hand.joints`。选定子树的每个独立关节都要绑定一个动作特征。URDF 的 `mimic` 自动展开，不填入驱动表。多个关节可绑定同一个特征。最后检查配置和数值输出。

   ```bash
   ./scripts/retarget.sh --profile config/retarget/gantry.yaml --check
   ./scripts/retarget.sh --profile config/retarget/gantry.yaml --demo --json --no-publish --frames 90
   ```

第二份示例使用三条直线轴、三个旋转轴以及双指夹爪，左右复用同一组零件。它是运动学测试模型。当前 C++ 物理仿真仅适配 AVIATOR，严格检查 `robot_id` 和独立关节名。更换物理场景时还需提供对应的 MJCF 或其他仿真后端，并接收下述关节目标。加载 YAML 不会生成新的动力学场景。

## 手指如何绑定

| 特征 | 意义 |
|---|---|
| `thumb`、`index`、`middle`、`ring`、`little` | 单指综合弯曲量 |
| `opposition` | 拇指尖靠近小指掌指关节的程度 |
| `thumb_cmc`、`thumb_mcp`、`thumb_ip` | 拇指各节的弯折量 |
| `index_mcp`、`index_pip`、`index_dip` | 食指各节的弯折量，也可替换为 middle、ring、little |
| `grasp`、`pinch` | 四指平均弯曲量、拇指和食指尖接近程度 |

特征范围为 0 到 1。短写 `left_index_1_joint: index` 将这个区间映射到有效下限和上限。长写 `jaw: {feature: grasp, open: 0.04, closed: 0}` 使夹爪从 4 厘米收至零。连续旋转手指需给出有限的开合端点。弯折量来自骨段夹角，距离按掌宽归一化。这些量是动作近似，不能保证机械指尖接触，也没有实现各指独立侧摆或力反馈。

支持串联臂和树状手的 fixed、revolute、continuous、prismatic 关节。运动关节需要正的速度上限，非连续关节还需要明确的位置上下限。逐级折算 mimic 的倍率、偏移、限位和速度上限，包括负倍率。闭环并联机构或非线性传动需要另写运动学约束。

## 肩部映射和关节翻转

若手抬到肩前出现翻转，先检查 `tracking` 中的 `human_flex_deg` 和 `depth_rejection`。`DEPTH_FOLD` 表示肩腕接近时拒绝了不可信的深度骨链。此时 `MODEL` 为模型实测降级，和使用历史外推的 `PREDICTED` 分开记录。判断条件和录像回放命令见[肩腕重叠引起的翻转](teleop-optimization.md#肩腕重叠引起的翻转)。

`shoulder_ik.recovery_step_deg` 限制停跟或预测恢复时的首帧增量。`model_quiet_deg` 设为 0 可关闭模型骨链的小幅修正平滑。启用时 `model_quiet_hz` 两项分别控制肩肘组和腕部组的小幅修正响应。AVIATOR 使用 0.18 和 0.10 Hz。修正量增大时平滑逐渐退出，识别出连续同向动作时直接跟随。`directed_motion` 和 `palm_motion` 分别记录上肢与手掌的运动判断。

AVIATOR 配置启用顶层 `shoulder_ik`。它适用于三个独立旋转轴组成的球肩、单轴肘和绕腕心转动的腕关节。加载时通过 URDF 正运动学检查关节顺序和旋转中心。其他结构可省略整段配置，沿用通用阻尼最小二乘求解。两种方式均保留绝对映射。

1. 肩关节以肩到肘的方向为目标，再用屈肘平面的法向确定上臂扭转。肘接近伸直时，微小的视觉噪声就可能改变法向。补偿后的屈曲角在 5° 内时保持上臂轴向关节，到 30° 逐渐恢复扭转跟踪。
2. 肩轴接近平行时，两个关节可能大幅反向旋转，肘和腕却只移动一点。对角速度雅可比矩阵做奇异值分解，只在接近奇异的方向增加阻尼，对很小的残差设置死区，减轻长时间保持姿态时的漂移。
3. 对 AVIATOR 这种零位第一、第三轴同向，第二、肘轴同向且两组正交的结构，额外求出两组等效肩角。根据实际关节行程、偏离 home 的幅度和越限造成的误差选解。离奇异位较远时使用几何解，接近平行时逐步过渡到局部阻尼解。这里的 home 只用于在多个解间取舍。
4. 先算肩、肘，再由腕关节独立追踪手掌旋转。腕关节到达限位时接受朝向误差，避免用肩部补偿。分开求解后 `elbow_weight` 只用于通用求解器，`orientation_weight` 仍可调节腕部响应，设为 0 会关闭腕部朝向跟踪。
5. 若上臂方向单次变化超过 9° 加上按 270°/秒和观测间隔计算的转角，暂时保持该臂。100 ms 内再次测得相近方向（相差不超过 12°）可确认变化。原有位置跳变和超时检查继续生效，手指跟踪保持独立。

`shoulder_ik.speed_deg_s` 分别限制肩、肘、腕各轴的目标速度，与 URDF 限速取较小值。每次映射的增量还受 `max_step_deg` 约束。低帧率、大幅动作或重识别时，机器人可能需要更多时间跟上。以上约束作用于关节指令，物理关节反馈需单独测量。

运行 `./scripts/retarget.sh --json --no-publish` 可查每侧的 `tracking`。其中 `shoulder_sigma` 是本次迭代前肩部角速度雅可比矩阵的最小奇异值，接近 0 表示轴耦合严重。`shoulder_error_deg` 是迭代后上臂与补偿目标的夹角，`max_step_deg` 是当次全臂单轴最大指令增量。`SHOULDER_JUMP` 代表上臂方向突变，等待再次观测。

## 绝对姿态与跟踪

AVIATOR 直接跟随当前人体姿势。手臂在启动和断流恢复时等待 3 帧可靠观测用于滤波。第一帧人体姿势不作为零点。机器人从 `home` 开始，在位置及速度限位内逐步趋近目标。

- 对有明确肩肘腕的机械臂，指定 `arm.anatomy.shoulder`、`arm.elbow`、`arm.anatomy.wrist` 的链接名，原点应分别落在三个转动中心。`anatomy.flexion_joint` 指定肘部的独立转动关节，`bend_sign` 为屈肘时的方向，填 1 或 -1。此模式适用于肩中心固定、肘关节为单轴铰链、臂段长度固定的结构。
- 程序根据 URDF 推导两段臂长和伸直偏置。分别把人体上臂、前臂方向旋转到基座坐标系，再按机器人的臂长拼接。两段同向时屈曲角为 0°。AVIATOR 的肘关节此时约为 4.13°。肘关节目标独立限速，腕部姿态求解不能把它拉弯。
- `straight_deg` 为单目估计小角度误差留出伸直区间。当前配置下，估计屈曲角在 12° 以内按 0° 处理，12° 至 24° 平滑过渡，更大角度直接跟随并受 URDF 限位约束。单目模式下，若上臂和前臂均朝相机，或两段在画面上足够长且方向接近，阈值逐步放宽到 `mono_straight_deg`（26°）。当前阈值到两倍阈值之间逐渐恢复直接跟随。这种补偿可能将轻微屈肘判为伸直，若要保留微小弯曲，把两个阈值都设为 0。
- 无对应肘关节的机械臂可省略 `anatomy`。此时目标是固定的 `origin_m` 加上经过旋转和 `scale` 缩放的肩到腕向量，`radius_m` 限定以该原点为中心的范围。以 gantry.yaml 为例。
- `arm.palm.forward` 是从腕部指向指根的方向，`index_side` 是小指侧指向食指侧的方向，二者都用工具坐标系表示。手掌姿态由手腕和四个指根计算，即使手部丢失后重新识别，也使用固定安装关系。`orientation_weight`、`elbow_weight` 分别控制朝向和肘位置的权重。
- `coordinates: auto` 下，SDK 和 SVO 优先使用可靠深度。每点从同一帧光学坐标和置信度图提取信息。肘、腕和肩齐全且质量足够时按段估计骨长，使用最近 35 个可靠样本的中位数抑制跳变。掌根光学深度可信且匹配时可补全腕点。掌面几何一致时可辅助旋转估计。手指弯曲仍取手部模型坐标。
- `DEPTH` 表示使用深度骨链，`FUSED` 表示对齐后融合两种骨段方向。`MODEL` 表示使用整条模型骨链，包括单目、图片和深度失效后的降级。切换时对肩部相对坐标做有界过渡。每侧来源以 `tracking` 下的 `source` 为准，`depth_rejection` 给出降级原因。选择 `coordinates: camera_m` 或关闭 `model_fallback` 可禁止 SDK 模式降级。手部和人体模型的局部原点不同，不能直接相减。
- 手指与手臂分别跟踪。新身份需要先和人体腕点关联，手部两次有效观测后更新。已关联手可在肩肘不可见时按位置、运动预测和分类线索继续跟随。身份历史 200 ms 无观测时失效。交叉、歧义和手部几何异常时相应手指保持。不能在完全没有可靠身份的情况下仅凭左右手分类启动手指。手掌旋转可短时保持 120 ms。
- `filters` 的各组参数为 One Euro Filter 的最低截止频率（Hz）和速度系数。使用实际采样间隔，手掌在旋转空间滤波。减小最低截止频率可以平滑静止抖动，增加速度系数可减少快速动作滞后。手指 `deadband` 以开合全行程为单位，默认为 0.025。精细捏合时可调低。逆解中 `arm.continuity` 对关节增量提供衰减的速度先验，0 可关闭。
- `trajectory.arm` 和 `trajectory.hand` 各为最大加速度及加加速度。旋转关节单位是 rad/s² 和 rad/s³，平移关节用米制。速度取 URDF 并折算联动限制，启用肩部求解时还受分组速度上限约束。AVIATOR 在 1 ms 物理步长下每两步更新一次轨迹，经限速及两级滑动平均限制连续运行时的离散加速度和加加速度。失效时立即保持实测值，恢复时从实测值重新起步。急停、切换瞬间及物理关节的实际加速度不能用目标轨迹界限保证。当前无实机闭环或碰撞规避。

左窗底部的 Bend 三个数字依次为滤波后的人体估计角、补偿后的期望角、MuJoCo 实测角，单位为度。第一项来自 `human_flex_deg`，第三项来自 `arm.state` 的 `elbow_flex_deg`，根据物理模型的关节中心重新测量。伸直区间、关节限位、限速和仿真跟踪滞后都会使三个角度不同。`target_flex_deg` 为限位后的期望值，`command_flex_deg` 是限速后的指令。`wrist_error_m` 表示逆运动学残差，不能衡量视觉识别精度。

| 日志 | 排查方式 |
|---|---|
| `CALIBRATING` | 暂时保持姿势，确保肩、肘、腕持续可见 |
| `TRACKING` | 手臂更新，手指状态独立显示 |
| `WRIST`、`HISTORY` | 当前腕点匹配或历史轨迹匹配，cmd ON 表示手指目标已发布 |
| `NO_HAND`、`UNMATCHED`、`ACQUIRING` | 未检测到手、尚未建立身份或等待下一次有效检测 |
| `AMBIGUOUS`、`CROSSING` | 归属不明确或发生交叉，分开双手后再试 |
| `BAD_GEOMETRY`、`SIZE_JUMP` | 骨段几何异常或掌宽跳变，检查遮挡 |
| `HOLD/NO_POSE`、`HOLD/LOW_CONFIDENCE` | 检查是否有人入镜和关节点可见度 |
| `HOLD/INVALID_DEPTH`、`HOLD/INVALID_MODEL` | 检查所选坐标是否有效 |
| `HOLD/LIMB_LENGTH`、`OUTLIER` | 检查深度是否采到背景，或手腕是否出现跳变 |

## 人体骨长与短时重建

[校准动作、算法与复测](teleop-optimization.md#关节点重叠与人体骨长校准)适用于开启顶层 `reconstruction: true` 的映射配置。相机消息可包含 `arm_lengths_m`，以 `left`、`right` 为键，值为按上臂和前臂排列的米制数组。每侧跟踪输出中的 `calibration` 为 GUIDED、AUTO、AUTO_OVERRIDE 或 LEARNING。AUTO_OVERRIDE 表示在线可靠样本与引导骨长偏差超过 12%，采用在线值。`fit` 为 RAW、REBUILT、PREDICTED 或 HOLD 等状态。RAW 表示直接使用融合结果，即使完成了校准，正常跟踪仍以 RAW 为主。`projection_weight` 分别表示两段投影的可信度，`elbow_uv` 是有内参时的归一化肘部投影。预测帧请以 `arm_sample_us` 检查实际观测年龄。`held_features` 表示本帧因指骨异常而保持的手指特征。

## 数据接口与回归

映射器订阅本机 `camera.skeleton`，向本机总线发布两帧 ZMQ 消息，首帧为 `retarget.joints`，第二帧是 UTF-8 的 `RetargetJoints` JSON。保留骨骼的 `sample_mono_us` 和 `source_sequence`。用 `--json` 打印消息，用 `--no-publish` 观察而不发送。一个仿真只运行一个映射器。

- `robot_id` 用于选择接收方。`positions` 将独立关节名映射到弧度或米，`mimic` 给出展开的从动关节值，接收端不应重复驱动它们。
- `valid` 表示至少一组手臂或手指目标有效。每侧的 `tracking.left/right.arm` 和 `hand` 分别指示两组目标是否有效。接收端应对失效组保持位置，排除过期、乱序、异时钟、错误型号、关节集不完整或越限的消息。合成输入包含 `demo: true`。
- 新版仿真接收端要求 `motion_limits` 为各独立关节的速度、加速度、加加速度数组，`arm_sample_us` 和 `hand_sample_us` 为各组独立的单调观测时间。仅有效组使用时间字段，失效组为 0。`*_lost_ms` 记录本次连续不可用时长，恢复帧的 `*_recovered_ms` 记录中断时长。更新代码后请用 `./scripts/build.sh` 同步重建 C++ 接收端。
- `--retarget` 模式的实际反馈在 `arm.state` 和 `hand.state`。手部归一化反馈 1 表示张开。正常仿真模式忽略视觉目标。

```bash
source scripts/gpu_env.sh
ctest --test-dir build -R retarget --output-on-failure
```

[离线测试](../tests/test_retarget.py)检查 URDF 与 MuJoCo 的初始腕姿、雅可比矩阵、四份分体文件与整机文件的一致性、变更自由度、手指联动、遮挡和恢复跟踪。[集成测试](../tests/retarget_sim_test.py)使用独立端口发送合成骨骼，检查两臂和两手的物理反馈、伸直和 90° 屈肘时的关节中心及断流后的状态。
