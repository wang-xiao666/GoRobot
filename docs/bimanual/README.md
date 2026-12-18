# 旧版双臂动作时序对照

本页记录第一版时序模型，任务与几何目标由程序指定。当前默认命令和视频决策评估见[真人示范驱动的双臂验证](video/README.md)。

两台 AR5 各带一只 RH56E2。左手握住橙色孔座，右手握住蓝色工具。两手协同移动到装配位置，右臂完成插入，或由右腕反复转动单向棘轮完成两圈旋入。整个流程只在 MuJoCo 中运行。

[观看回放，含旋拧不足的案例](validation.mp4) · [模型权重](../../models/bimanual/human.npz) · [逐例记录](val-bimanual.json) · [汇总](val-summary.json)

![双臂与装配局部视图](preview.jpg)

## 查看实时验证

在仓库根目录运行。需要项目的 `.venv`、[依赖](../../requirements.txt)、可用的 EGL 驱动和中文字体。实时窗口还需要桌面显示环境。

```bash
./scripts/bimanual.sh timing-view
./scripts/bimanual.sh timing-view --indices 0 197 --speed 2
./scripts/bimanual.sh timing-evaluate val --show
./scripts/bimanual.sh timing-evaluate val --headless
```

第一条命令逐例运行仿真，关闭窗口即退出。第二条仅展示每个任务的第 0 和第 197 号工况。第三条在显示的同时记录结果，关闭窗口后并行算完剩余工况。第四条直接并行计算。结果写入 `build/human/val-bimanual.json` 和 `build/human/val-summary.json`。两个任务都严格超过 90% 时验证命令才返回成功。

空格暂停或继续，`+` 和 `-` 调速，`N` 快进当前工况，拖动旋转全景，滚轮缩放，`R` 重置视角，`Esc` 关闭窗口。

## 真人数据和训练

| 用途 | 来源 | 取用内容 |
| --- | --- | --- |
| 训练 | [NIST 2017 装配板演示](https://www.nist.gov/video/robotic-grasping-and-manipulation-competition-task-1-task-board-assembly) | 9 次轴孔或齿轮安放、5 次螺纹件移送、19 次手指旋转与回程 |
| 训练 | [KIT 双手操作数据](https://bimanual-actions.humanoids.kit.edu/original_dataset) | subject_1 的 task_6_w_hard_drive，take 0–7，分别提取左右手接近阶段 |
| 留出 | KIT 同一受试者的 take 8–9 | 两次独立录制的双手动作 |
| 留出 | [NIST 2022 装配板演示](https://www.nist.gov/video/nist-task-board-ntb-assemblydisassembly-human-hands) | 另一块装配板上的 4 段移动 |

先按原始录制划分，再提取片段。9 段训练源与 3 段留出源共 12,568 帧。对全部解码帧做 SHA-256 比较，两组完全相同的帧数为 0。KIT 划分没有隔离受试者。[数据核查](data-audit.json)和[训练清单](../../models/bimanual/human.json)可供复核。

[训练代码](../../nodes/bimanual/learn.py)使用人工标记的时间段、KIT 动作标签、RGB 帧差和指尖运动，拟合带正则化的径向基函数，预测各阶段归一化动作进度。左右手的接近曲线也用于手指闭合。训练没有使用合成视频、仿真轨迹或旧单臂权重。

留出视频只评估归一化进度的平均绝对误差，数值越低越好。这些视频没有机器人执行结果。

| 留出动作 | 真人视频训练模型 | 匀速对照 |
| --- | ---: | ---: |
| KIT 双手接近 | 0.0223 | 0.0825 |
| NIST 零件移动 | 0.1321 | 0.1513 |

## 独立仿真验证

| 任务 | 使用模型的控制系统 | [匀速对照](linear.json) |
| --- | ---: | ---: |
| 轴孔装配 | 840/840（100%） | 840/840 |
| 螺纹旋拧 | 839/840（99.88%） | 840/840 |

[工况生成和判定](../../nodes/bimanual/evaluate.py)固定随机种子。验证与开发工况使用互不重叠的直径、横向偏移、角度分量绝对值和螺距。每项任务覆盖 6 种直径与 7 种工具横向偏移的所有组合，每种组合 20 次。工具初始方向偏移和工位中心随机变化，两端使用共同装配轴线。

| 参数 | 验证取值 |
| --- | --- |
| 轴或螺纹公称直径 | 7、9、11、13、15、16.5 mm |
| 各工具横向偏移 | 10、13、17、19、22、25、28 mm，方向各自随机 |
| 每端轴向偏移 | 15–30 mm |
| 轴线的两个倾角分量 | 各自取 0、±4、±8、±12、±16° |
| 螺距 | 1.5、1.7、2.0、2.4 mm |

从对准阶段开始，每 10 ms 检查两手的掌部与至少两个手指接触点，要求两手同时达标的采样占比至少 99%，滑移不超过 1.5 mm。检查双臂碰撞和关节速度。插入超过 0.1 mm 后，轴孔和旋拧允许的最大横向误差分别为 0.60 和 0.35 mm。插入深度目标等于轴径，允许偏差 0.25 mm。旋拧要求 2–2.12 圈，进给与螺距的最大偏差不超过 0.15 mm，最终深度与两倍螺距之差不超过 0.30 mm。

唯一失败为旋拧编号 197，直径 13 mm、螺距 2.4 mm、倾角分量 4° 和 16°、横向偏移 28 mm。最终深度 4.780 mm，转动 1.991147 圈，按未满两圈计失败。该直径与偏移组合的旋拧通过率为 19/20，其余组合均为 20/20。

## 结果适用范围

[对照试验](controls.json)中，取消任一只手的闭合后，两项任务各为 0/10。固定右腕时旋拧为 0/10。将所有学习曲线换成匀速曲线后，完整验证两项均为 840/840。真人学习改善了留出视频上的动作进度拟合，当前试验没有显示它能提高装配成功率。

[控制器](../../nodes/bimanual/task.py)已知工具初始位姿、目标轴线、工件尺寸和螺距。动作顺序、抓握目标、行程与腕部摆幅由程序指定。双臂逆运动学结合滑台位置和转角反馈产生关节指令。模型没有从图像估计三维位姿。

[仿真工位](../../nodes/bimanual/rig.py)从工具附近开始，采用高刚度理想关节位置控制、简化手部接触垫和带重力补偿的被动导向滑台。工具通过接触运动，导向结构约束装配朝向。螺纹采用螺距耦合力和被动棘轮，未逐牙模拟接触。结果不涵盖散放工件的自由抓取、未知姿态、实机容差或最终拧紧扭矩。

## 复现

首次下载需要网络及 `uvx`，下载脚本调用 yt-dlp 获取 NIST 视频，并从 KIT 数据包提取所用的 RGB 帧。已有完整缓存时可跳过下载。

```bash
./scripts/bimanual.sh fetch
./scripts/bimanual.sh timing-learn build/human
./scripts/bimanual.sh check_data
./scripts/bimanual.sh timing-evaluate dev --headless
./scripts/bimanual.sh timing-evaluate val --headless
./scripts/bimanual.sh controls
./scripts/bimanual.sh controls --full-linear
./scripts/bimanual.sh timing-view --indices 0 197 --movie build/human/validation.mp4
.venv/bin/python -m unittest discover -s tests -p test_bimanual.py
```
