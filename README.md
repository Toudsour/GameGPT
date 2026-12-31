# GameGPT

基于游戏画面与历史按键的因果 Transformer 智能体研究框架，当前实验环境为 NES《Super Mario Bros.》。

## 目录结构

```text
src/gamegpt/
├── cli.py                  # 统一入口（train / demos / campaign / suite / evaluate / transfer / play）
├── config.py               # 配置校验与模型预设（MODEL_PRESETS）
├── models/
│   ├── agent.py            # Agent, History, CausalBlock, CNN/ViT 编码器, joint_logits
│   └── world_model.py      # FrameHead（动作条件帧差分世界模型头）
├── envs/
│   ├── controls.py         # NES 按键布局（standard14 / full36 等）与映射
│   ├── openings.py         # base/dev/test 开局协议、ROM 路径与灰度工具
│   ├── mario.py            # MarioEnv（完整环境）与 PixelMarioEnv（纯像素无奖励环境）
│   └── vec_env.py          # VecEnv 多进程模拟器工作池
├── data/
│   ├── demos.py            # 用冻结教师模型（默认 checkpoints/mario-research.pt）采集教学轨迹
│   └── dataset.py          # TrajectoryCorpus / ContextWindows 轨迹回放与因果窗口打包
├── algorithms/
│   ├── ppo.py              # Clipped PPO + GAE
│   ├── ppg.py              # Phasic Policy Gradient (PPG)
│   ├── intrinsic.py        # 纯像素内在激励（Episodic / RND / ForwardDynamics / VisualGoalBank）
│   ├── rl_trainer.py       # 有奖励在线 RL（PPO / PPG）主循环与对照实验
│   ├── pixel_rl.py         # 纯像素无外部奖励 RL 训练主循环
│   ├── bc.py               # 离线行为克隆与模型架构 / 帧预测联合对比实验
│   ├── world_model.py      # 帧差分预测世界模型头训练与评测
│   └── counterfactual.py   # 反事实双动作分支世界模型与 PPO 联合训练
└── eval/
    ├── policy.py           # GreedyPolicy, SampledPolicy, load_policy, save_checkpoint
    ├── runner.py           # 单关 / 连关 / 32 关套件 / 零样本迁移评测与录屏
    └── fast_eval.py        # CUDA Graph 批量评测与配对 bootstrap 对比
```

配置文件位于 `configs/`：`ppo.yaml` 以及 `intrinsic_{episodic,rnd,dynamics,control,goals}.yaml`。保留的最强 14 键基线权重位于 `checkpoints/mario-research.pt`。

## 快速开始

使用 Python 3.12 和 `uv`，准备好 World 版 NES ROM（默认路径 `games/super-mario-bros/Super Mario Bros. (World).nes`，或设置环境变量 `GAMEGPT_ROM`）：

~~~bash
uv sync --frozen
# 运行保留的最强模型连续通关
uv run --frozen gamegpt campaign --device cuda
# 用最强模型生成教学数据
uv run --frozen gamegpt demos --output outputs/teacher.json.gz --device cuda
~~~

## 常用实验命令

~~~bash
# 在线 RL（PPO / PPG）
uv run --frozen gamegpt train --config configs/ppo.yaml --device cuda

# 纯像素内在奖励训练（intrinsic_episodic / rnd / dynamics / control / goals）
uv run --frozen gamegpt train --config configs/intrinsic_rnd.yaml --device cuda

# 离线架构对比 / 帧预测联合训练
uv run --frozen python -m gamegpt.algorithms.bc --input outputs/teacher.json.gz --output outputs/bc.csv --trials cnn vit forecast --device cuda

# 帧预测世界模型头与反事实分支联合训练
uv run --frozen python -m gamegpt.algorithms.world_model --init checkpoints/mario-research.pt --output outputs/world_model --device cuda
uv run --frozen python -m gamegpt.algorithms.counterfactual --init outputs/world_model/policy.pt --output outputs/counterfactual --device cuda

# 快速批量评测与单元测试
uv run --frozen python -m gamegpt.eval.fast_eval checkpoints/mario-research.pt --cases 16 --device cuda
uv run --frozen pytest
~~~
