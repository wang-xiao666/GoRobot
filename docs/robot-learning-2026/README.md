# 具身智能与机器人技能学习｜研究导航

2026 年 12 月 16 日　·　[离线检索页](index.html)　·　[Excel 论文与团队表](robot-learning.xlsx)　·　[BibTeX 文献库](robot-learning.bib)

本文聚焦从示范获得动作、组合多个技能并在新场景执行。若从 GoRobot 开始，优先打通双臂同步示范、动作分块和回放评测。等基线稳定，再检验三维观测、触觉与通用策略的增益。

2026-12-16 检索。200 篇去重论文，含 24 篇期刊文章、135 篇已有会议论文集记录的工作及 41 篇 CoRL 2026 正会录用论文。后者单列，前两类合计 159 篇。2025 和 2026 年共 103 篇。

## 先看七组实验依据

**多任务预训练能否帮助新任务**　TRI 用仿真和实机随机盲测对比单任务策略，发现多任务预训练能提高鲁棒性、减少学习新任务所需的数据。读这项研究时，重点检查任务间相似度和预训练数据覆盖。 [大行为模型实证 · 2026](https://doi.org/10.1126/scirobotics.aea6201)、[捷径学习 · 2025](https://proceedings.mlr.press/v305/xing25a.html)

**简单触觉也值得单独测试**　一项 Science Robotics 研究把单目图像与二值触觉结合，在涉及 25 个物体的五项任务中报告 85% 成功率。仿真可先对比有无接触标记，再决定是否需要连续力值。 [视触多任务 · 2026](https://doi.org/10.1126/scirobotics.ady2869)、[VT-Refine · 2025](https://proceedings.mlr.press/v305/huang25b.html)

**动作块可以缩短决策序列**　ACT 在论文列举的开调料杯和装电池等任务上，用约 10 分钟示范报告了 80% 至 90% 的成功率。迁移到不同手型前，先测动作块长度与控制周期。 [ACT · 2023](https://www.roboticsproceedings.org/rss19/p016.html)、[动作分块机理 · 2026](https://openreview.net/forum?id=u56Z5KqtkI)

**手部映射要保留物体接触**　DexUMI 同时处理运动学和图像外观差异，在两类灵巧手上报告平均任务成功率 86%。DexImit 进一步从单目视频恢复双手与物体交互。两者的数据采集条件不同。 [DexUMI · 2025](https://proceedings.mlr.press/v305/xu25b.html)、[DexImit · 2026](https://www.roboticsproceedings.org/rss22/p003.html)、[ManipTrans · 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Li_ManipTrans_Efficient_Dexterous_Bimanual_Manipulation_Transfer_via_Residual_Learning_CVPR_2025_paper.html)

**分开检查精度与力控制**　FACT 在五个接触任务、近 2500 次实机执行中，报告平均成功率 66%，其最强对照为 41%。这组差异只适用于论文的硬件、协议和任务。 [FACT · 2026](https://openreview.net/forum?id=BV0T1o1ZIL)、[LIFT · 2026](https://openreview.net/forum?id=19iADsbO9A)、[Reactive-DP · 2025](https://www.roboticsproceedings.org/rss21/p052.html)

**区分零样本与预训练暴露**　ZETA 在预训练中加入 5% 目标本体数据后，平均目标本体任务进度提高 13.4 个百分点。指标是进度，不能直接换算为完成率。 [ZETA · 2026](https://openreview.net/forum?id=4RLjGPEfpH)、[Open-X-Embodiment · 2024](https://ieeexplore.ieee.org/document/10611477)

**测试集也要检验**　评测审计发现，在训练范围内随机化 CALVIN 积木位置也会让所测策略表现下降。建议记录每项任务的尝试次数与成功次数，复用相同初始状态做配对测试。 [评测审计 · 2026](https://openreview.net/forum?id=RdvH11pAfJ)、[CALVIN · 2022](https://ieeexplore.ieee.org/document/9788026)、[PolaRiS · 2026](https://www.roboticsproceedings.org/rss22/p062.html)

## 15 个团队正在研究什么

依据代表性方法、公开工具或基准、持续发表与近期实验选取 15 个团队。团队标签只标注代表性关联，可含跨机构合著。方向据 2025 至 2026 年公开工作归纳。官方模型发布只作近况佐证。

### [Stanford REAL｜Shuran Song](https://real.stanford.edu/research.html)

Diffusion Policy 与 UMI 提供了策略和野外示教接口，DexUMI 又把示教扩展到灵巧手。研究如何从人手数据恢复机器人可执行动作，并让视觉策略继续吸收力觉等新信号。HoMMI 把学习范围扩到移动双臂。

代表工作与近期证据见 [Diffusion-Policy · 2023](https://www.roboticsproceedings.org/rss19/p026.html)、[UMI · 2024](https://www.roboticsproceedings.org/rss20/p045.html)、[DexUMI · 2025](https://proceedings.mlr.press/v305/xu25b.html)、[多感知持续学习 · 2026](https://openreview.net/forum?id=NEtxISu52Q)、[HoMMI · 2026](https://www.roboticsproceedings.org/rss22/p205.html)、[Gated-Memory · 2026](https://openreview.net/forum?id=TZM6J864Lf)。

**可借鉴的实验**　把采集、手部映射和策略训练分开测试。

### [Stanford IRIS｜Chelsea Finn](https://irislab.stanford.edu/publications.html)

ACT、Mobile ALOHA 与 OpenVLA 等合作工作提供了双臂示范和通用策略基线。从动作块预测转向高效微调、自由形式的偏好反馈，以及实机与仿真评测的一致性。

代表工作与近期证据见 [ACT · 2023](https://www.roboticsproceedings.org/rss19/p016.html)、[Mobile-ALOHA · 2024](https://proceedings.mlr.press/v270/fu25b.html)、[OpenVLA · 2024](https://proceedings.mlr.press/v270/kim25c.html)、[OpenVLA-OFT · 2025](https://www.roboticsproceedings.org/rss21/p017.html)、[自由形式偏好 · 2026](https://openreview.net/forum?id=FYlYM2c6Xc)、[PolaRiS · 2026](https://www.roboticsproceedings.org/rss22/p062.html)。

**可借鉴的实验**　先复现动作分块，再比较偏好标注与直接纠正。

### [清华 TEA Lab｜许华哲](https://iiis.tsinghua.edu.cn/en/Research/Research_Groups/Tsinghua_Embodied_AI_Lab.htm)

DP3 开源点云策略，参与 Reactive Diffusion Policy 和 DexImit。把三维输入、人类视频迁移与部署后强化学习结合。PIVOT 关注如何用多轮实机经验改进双臂接触任务。

代表工作与近期证据见 [DP3 · 2024](https://www.roboticsproceedings.org/rss20/p067.html)、[Reactive-DP · 2025](https://www.roboticsproceedings.org/rss21/p052.html)、[DexImit · 2026](https://www.roboticsproceedings.org/rss22/p003.html)、[真实操作强化学习 · 2026](https://doi.org/10.1126/scirobotics.aed6267)、[PIVOT · 2026](https://openreview.net/forum?id=2vx7I6aRPS)。

**可借鉴的实验**　把感知误差与策略纠错分开做消融。

### [北大 EPIC｜王鹤及合作者](https://cfcs.pku.edu.cn/people/faculty/hewang/)

StereoVLA、ZETA 与 BiDexGrasp 分别覆盖双目输入、跨本体测试和双手协作，前两项有公开仓库。量化相机几何、机器人形态与数据暴露对泛化的影响，并研究不同物体尺寸下的双手抓取。

代表工作与近期证据见 [StereoVLA · 2026](https://www.roboticsproceedings.org/rss22/p088.html)、[ZETA · 2026](https://openreview.net/forum?id=4RLjGPEfpH)、[BiDexGrasp · 2026](https://openreview.net/forum?id=ODnu3ohjEQ)。

**可借鉴的实验**　在同一数据划分中比较单目、双目、点云三种输入。

### [上海交大 MVIG｜卢策及合作者](https://rh20t.github.io/)

RH20T 提供多模态操作数据，Reactive Diffusion Policy 给出快慢双环基线。从视触觉策略扩展到 VLA 的力反馈后训练，研究在线纠正数据与快速反应的互补作用。

代表工作与近期证据见 [Reactive-DP · 2025](https://www.roboticsproceedings.org/rss21/p052.html)、[LIFT · 2026](https://openreview.net/forum?id=19iADsbO9A)。

**可借鉴的实验**　单独记录首次接触时刻及动作延迟，检查何时需要快速反馈。

### [上海 AI Lab｜庞江淼及合作者](https://mujc2021.github.io/deximit/)

DexImit 入选 RSS，HumanX 入选 CoRL，两个项目均有公开实现。从单目人手视频推断双手与物体交互，再把运动技能扩展到人形机器人与环境互动。

代表工作与近期证据见 [DexImit · 2026](https://www.roboticsproceedings.org/rss22/p003.html)、[HumanX · 2026](https://openreview.net/forum?id=USXQ0bDfAz)。

**可借鉴的实验**　对比保留接触关系和直接复制关节角的差别。

### [UC Berkeley RAIL｜Sergey Levine](https://rail.eecs.berkeley.edu/)

BridgeData V2、Octo 和 HIL-SERL 覆盖数据、通用策略与在线改进。用人工干预与部署数据改善精细操作，另有合作工作分析动作分块为何有效及跨环境评测。

代表工作与近期证据见 [BridgeData-V2 · 2023](https://proceedings.mlr.press/v229/walke23a.html)、[Octo · 2024](https://www.roboticsproceedings.org/rss20/p090.html)、[HIL-SERL · 2025](https://doi.org/10.1126/scirobotics.ads5033)、[动作分块机理 · 2026](https://openreview.net/forum?id=u56Z5KqtkI)、[PolaRiS · 2026](https://www.roboticsproceedings.org/rss22/p062.html)。

**可借鉴的实验**　保留示范、接管和自主片段标签，用相同交互预算比较。

### [UT Austin RPL｜Yuke Zhu](https://rpl.cs.utexas.edu/publications/2026/06/06/he-cvpr26-viral/)

LIBERO 与 RoboCasa 是可复用的技能迁移和家庭仿真评测平台。用全身规划生成移动操作示范，研究长任务中的历史检索与视觉仿真迁移。

代表工作与近期证据见 [LIBERO · 2023](https://papers.nips.cc/paper_files/paper/2023/hash/8c3c666820ea055a77726d66fc7d447f-Abstract-Datasets_and_Benchmarks.html)、[RoboCasa · 2024](https://www.roboticsproceedings.org/rss20/p050.html)、[MimicGen · 2023](https://proceedings.mlr.press/v229/mandlekar23a.html)、[HumanoidMimicGen · 2026](https://openreview.net/forum?id=9kXz22fI7a)、[记忆检索 · 2026](https://www.roboticsproceedings.org/rss22/p010.html)、[VIRAL · 2026](https://openaccess.thecvf.com/content/CVPR2026/html/He_VIRAL_Visual_Sim-to-Real_at_Scale_for_Humanoid_Loco-Manipulation_CVPR_2026_paper.html)。

**可借鉴的实验**　独立保留未见物体、布局和技能组合测试集。

### [Stanford IPRL｜Jeannette Bohg](https://stanford-iprl-lab.github.io/fact/)

SimToolReal、HoMMI 和 FACT 涵盖工具迁移、人类示教及接触评测。在接触密集任务中拆解 VLA 的失效原因，结合物体中心表示和全身人类示范。

代表工作与近期证据见 [SimToolReal · 2026](https://www.roboticsproceedings.org/rss22/p151.html)、[HoMMI · 2026](https://www.roboticsproceedings.org/rss22/p205.html)、[FACT · 2026](https://openreview.net/forum?id=BV0T1o1ZIL)。

**可借鉴的实验**　把失败标为定位、接近、接触或施力错误。

### [CMU LeCAR｜Guanya Shi](https://lecar-lab.github.io/publications.html)

OmniH2O 和 ASAP 发布了人形全身跟踪及动力学迁移代码。从人体实时跟踪与动力学补偿走向视觉驱动的全身移动操作，关注仿真策略在真实硬件上的执行。

代表工作与近期证据见 [OmniH2O · 2024](https://proceedings.mlr.press/v270/he25b.html)、[ASAP · 2025](https://www.roboticsproceedings.org/rss21/p066.html)、[VIRAL · 2026](https://openaccess.thecvf.com/content/CVPR2026/html/He_VIRAL_Visual_Sim-to-Real_at_Scale_for_Humanoid_Loco-Manipulation_CVPR_2026_paper.html)。

**可借鉴的实验**　先验证跟踪控制器，再训练上层操作策略。

### [ETH Zürich RSL｜Marco Hutter](https://rffr.leggedrobotics.com/works/viserdex/)

多篇 Science Robotics 工作验证了复杂地形、感知运动和跑酷技能。一条路线延续移动与操作协同，另一条把仿真迁移用于手内操作，研究抓取演化与视觉鲁棒性。

代表工作与近期证据见 [敏捷运动 · 2019](https://doi.org/10.1126/scirobotics.aau5872)、[感知运动 · 2022](https://doi.org/10.1126/scirobotics.abk2822)、[ANYmal · 2024](https://doi.org/10.1126/scirobotics.adi7566)、[DexEvolve · 2026](https://www.roboticsproceedings.org/rss22/p059.html)、[ViserDex · 2026](https://www.roboticsproceedings.org/rss22/p150.html)、[稀疏奖励移动操作 · 2026](https://openreview.net/forum?id=5b4j0e21aJ)。

**可借鉴的实验**　分别对动力学与相机参数加入扰动，识别迁移瓶颈。

### [Physical Intelligence｜π 系列](https://www.pi.website/blog)

π₀ 与 π₀.₅ 共享 openpi 实现，后续论文覆盖经验学习和记忆。从开放场景迁移到可引导策略。π*₀.₆ 用执行经验改进，MEM 处理长短期记忆，RL Token 支持在线优化。

代表工作与近期证据见 [π₀ · 2025](https://www.roboticsproceedings.org/rss21/p010.html)、[π₀.₅ · 2025](https://proceedings.mlr.press/v305/black25a.html)、[π*₀.₆ · 2026](https://www.roboticsproceedings.org/rss22/p087.html)、[MEM · 2026](https://openreview.net/forum?id=5TiiTY1fK3)、[π₀.₇ · 2026](https://openreview.net/forum?id=5XKFwWrW0v)、[RL-Token · 2026](https://openreview.net/forum?id=RYXo2ktK1M)。

**可借鉴的实验**　分别记录执行成功率、人工干预次数和单位时间完成数。

### [Google DeepMind Robotics](https://deepmind.google/blog/gemini-robotics-2-5-accelerates-real-world-physical-intelligence/)

RT-1、RT-2 与 Open X-Embodiment 奠定了多任务、跨机器人数据训练路线。2026 年 11 月的 Gemini Robotics 2.5 把推理、跨机器人控制和灵巧任务结合。该更新来自官方发布。

代表工作与近期证据见 [RT-1 · 2023](https://www.roboticsproceedings.org/rss19/p025.html)、[RT-2 · 2023](https://proceedings.mlr.press/v229/zitkovich23a.html)、[Open-X-Embodiment · 2024](https://ieeexplore.ieee.org/document/10611477)、[ALOHA-Unleashed · 2024](https://proceedings.mlr.press/v270/zhao25b.html)。

**可借鉴的实验**　用同一物体配不同语言指令，检查模型是否真正利用指令。

### [NVIDIA GEAR 与机器人研究团队](https://research.nvidia.com/labs/gear/gr00t-2/)

RVT、MimicGen、DreamGen 等项目覆盖三维策略、示范生成与合成数据。RoboTTT 研究上下文长度，GRAIL 生成全身数据。2026 年 11 月 GR00T 2 官方发布强调联合预测未来视频与动作及快速适配。

代表工作与近期证据见 [RVT · 2023](https://proceedings.mlr.press/v229/goyal23a.html)、[MimicGen · 2023](https://proceedings.mlr.press/v229/mandlekar23a.html)、[DreamGen · 2025](https://proceedings.mlr.press/v305/jang25a.html)、[RoboTTT · 2026](https://openreview.net/forum?id=NHE9q2cz1n)、[GRAIL · 2026](https://openreview.net/forum?id=2dEfANeQL7)、[HumanoidMimicGen · 2026](https://openreview.net/forum?id=9kXz22fI7a)。

**可借鉴的实验**　让合成示范只进入训练集，另用原始轨迹评估。

### [Toyota Research Institute｜Russ Tedrake 等](https://pubmed.ncbi.nlm.nih.gov/41984998/)

参与 Diffusion Policy 与 UMI，2026 年在 Science Robotics 系统评估多任务大行为模型。研究数据配比、联合训练和模型选择对灵巧行为的影响，也参与视频规划与全身接触操作。

代表工作与近期证据见 [Diffusion-Policy · 2023](https://www.roboticsproceedings.org/rss19/p026.html)、[UMI · 2024](https://www.roboticsproceedings.org/rss20/p045.html)、[大行为模型实证 · 2026](https://doi.org/10.1126/scirobotics.aea6201)、[全身接触 · 2025](https://doi.org/10.1126/scirobotics.ads6790)、[大视频规划器 · 2026](https://openreview.net/forum?id=PniGejQAdF)。

**可借鉴的实验**　固定示范总时长，比较单任务训练与混合训练。

## GoRobot 的六步实验路线

以下是结合项目现有双臂双手仿真和视觉重定向设计的实验建议。每次只改变一类变量，按试次报告成功率、执行时长和干预次数。

### 01  检查示范　重定向能否保留接触？

记录相机帧时刻、人体关节、映射目标和实际关节。对照回放，把跟踪丢失、关节限位和接触失败分开计数。 [AnyTeleop · 2023](https://www.roboticsproceedings.org/rss19/p015.html)、[UMI · 2024](https://www.roboticsproceedings.org/rss20/p045.html)、[DexUMI · 2025](https://proceedings.mlr.press/v305/xu25b.html)、[DexImit · 2026](https://www.roboticsproceedings.org/rss22/p003.html)

### 02  建立基线　双臂如何配合？

先做一臂扶盒、另一臂放块。固定相同示范和观测，对比单步行为克隆、ACT、扩散策略。分别报告单臂和整段成功率。 [robomimic · 2021](https://proceedings.mlr.press/v164/mandlekar22a.html)、[ACT · 2023](https://www.roboticsproceedings.org/rss19/p016.html)、[Diffusion-Policy · 2023](https://www.roboticsproceedings.org/rss19/p026.html)、[InterACT · 2024](https://proceedings.mlr.press/v270/lee25a.html)

### 03  检验三维输入　深度在哪些场景有用？

固定策略容量和训练预算，比较 RGB、双目和点云。分组改变视角、遮挡与深度缺失，记录到达误差和推理延迟。 [DP3 · 2024](https://www.roboticsproceedings.org/rss20/p067.html)、[StereoVLA · 2026](https://www.roboticsproceedings.org/rss22/p088.html)、[深度噪声 · 2026](https://openreview.net/forum?id=r8MOxo93Mv)

### 04  检验技能组合　技能能否迁移到未见组合？

按物体、相机位姿和操作者划分数据，将同一条原始演示及其增强版本放入同一集合。分报抓取、交接、放置以及全链成功率。 [XSkill · 2023](https://proceedings.mlr.press/v229/xu23a.html)、[MimicGen · 2023](https://proceedings.mlr.press/v229/mandlekar23a.html)、[LIBERO · 2023](https://papers.nips.cc/paper_files/paper/2023/hash/8c3c666820ea055a77726d66fc7d447f-Abstract-Datasets_and_Benchmarks.html)、[评测审计 · 2026](https://openreview.net/forum?id=RdvH11pAfJ)

### 05  定位接触失败　失败来自定位还是接触？

在仿真中先用接触事件做诊断，比较有无反馈和人工修正。实机没有对应观测时，单列使用仿真特权信息的结果。 [Reactive-DP · 2025](https://www.roboticsproceedings.org/rss21/p052.html)、[VT-Refine · 2025](https://proceedings.mlr.press/v305/huang25b.html)、[FACT · 2026](https://openreview.net/forum?id=BV0T1o1ZIL)、[HIL-SERL · 2025](https://doi.org/10.1126/scirobotics.ads5033)

### 06  评估通用策略　预训练是否值得？

以相同微调数据量和动作频率对比专用基线。区分目标机器人从未出现和曾参与预训练的情况，并列报告成功率和算力开销。 [OpenVLA · 2024](https://proceedings.mlr.press/v270/kim25c.html)、[π₀.₅ · 2025](https://proceedings.mlr.press/v305/black25a.html)、[π*₀.₆ · 2026](https://www.roboticsproceedings.org/rss22/p087.html)、[ZETA · 2026](https://openreview.net/forum?id=4RLjGPEfpH)

## 检索边界与出处

**统计口径**　2026-12-16 检索。200 篇去重论文，含 24 篇期刊文章、135 篇已有会议论文集记录的工作及 41 篇 CoRL 2026 正会录用论文。后者单列，前两类合计 159 篇。2025 和 2026 年共 103 篇。

**入选原则**　围绕技能获取、表示、复用、执行或评测，优先收录有代表性的方法、真实操作实验、可复用基准及近期新方向。排除仅有预印本的工作、研讨会稿和同一工作的重复版本。保留基础综述、实证研究和数据集。

**覆盖范围**　重点覆盖 RSS 和 CoRL，补充 Science Robotics、IJRR、Nature Machine Intelligence、IEEE RA-L 及其他主要会议。样本偏向操作学习，未系统穷举所有 ICRA、IROS、T-RO 或导航论文。

**年份与书目**　会议按举办年分组，期刊按卷期年。PMLR 部分卷次次年出版，出版年另列。BibTeX 使用出版年，录用项使用会议年并标注状态。编号是本目录索引。

**团队与影响力**　依据代表性方法、公开工具或基准、持续发表与近期实验选取 15 个团队。团队标签只标注代表性关联，可含跨机构合著。方向据 2025 至 2026 年公开工作归纳。官方模型发布只作近况佐证。

**GitHub**　107 篇配有 105 个不同 GitHub 仓库。核对仓库页面及项目关联，含训练代码、平台、部分组件、数据与评测。星标是访问时页面快照，可能受缓存影响。未逐仓安装、运行或核验权重及许可，空白表示未确认入口。

**阅读方法**　先读覆盖核心方法的 25 篇，再通过标签深入。GoRobot 标记覆盖 44 篇，与 MuJoCo、双臂双手、ZED 感知或动作映射相关。建议实验未经本项目验证。数值摘自论文摘要或项目材料，不宜跨任务直接排序。

**核验层级**　用论文集、期刊 DOI、Crossref 和会议录用表核对题名与出处。借助项目索引定位仓库。阅读重点为中文导读，并未逐篇复现或精读所有全文。遇到付费墙或登录限制时可用题名与 DOI 检索。

[RSS 2026 论文集](https://www.roboticsproceedings.org/rss22/) · [RSS 2025 论文集](https://www.roboticsproceedings.org/rss21/) · [CoRL 2026 录用表](https://www.corl.org/program/accepted-papers) · [CoRL 2025 论文集](https://proceedings.mlr.press/v305/) · [CoRL 2024 论文集](https://proceedings.mlr.press/v270/) · [期刊元数据 Crossref](https://www.crossref.org/) · [索引 OpenAlex](https://openalex.org/) · [RSS 项目线索](https://github.com/jaywu109/rss-2026-papers) · [CoRL 项目线索](https://github.com/jaywu109/corl-2026-papers)
