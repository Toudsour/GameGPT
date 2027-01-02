# GameGPT

基于游戏画面与历史按键的因果 Transformer 智能体研究框架，当前实验环境为 NES《Super Mario Bros.》。

## 标准训练/测试 Pipeline

所有模型架构、奖励定义和训练算法共用唯一的 `ExperimentRunner`（`src/gamegpt/pipeline.py`）和标准评测入口（`gamegpt eval`），通过 4 个解耦层实现热插拔：

1. **`envs/` + `rewards/`**：环境只产出观测与状态，`RewardSource` 独立定义奖励（`extrinsic` / `episodic` / `rnd` / `dynamics` / `controllability` / `goals` / `mixed`）。
2. **`models/`**：通过 `build_model()` 注册表实例化架构（CNN / ViT、因果 Transformer、分解动作头、`FrameHead` 世界模型头），统一暴露 `act()` 与 `forward()`。
3. **`algorithms/`**：统一 `Algorithm` 协议（`PPOAlgorithm`、`PPGAlgorithm`）与可组合辅助目标 `aux.py`（示范回放、世界模型反事实分支损失），以及独立离线行为克隆 `bc.py` 与世界模型训练 `world_model.py` / `counterfactual.py`。
4. **`eval/`**：冻结 `train` / `dev` / `test` 三套切分；训练中可按 `eval.every` 自动跑 `dev` 面板并保存 `best_dev.pt`，每次运行自动落盘 `config.yaml`、`meta.json`（含 `git_commit`）、`metrics.jsonl` 与 TensorBoard。

## 目录结构

```text
src/gamegpt/
├── cli.py                  # 唯一 CLI：train / eval / play / demos
├── config.py               # 声明式配置加载、校验与 MODEL_PRESETS
├── pipeline.py             # ExperimentRunner：唯一训练/定期 dev 评测/断点续训主循环
├── rewards/                # RewardSource：ExtrinsicReward / IntrinsicReward / MixedReward
├── models/                 # Agent (CNN/ViT/CausalBlock/factorized) 与 FrameHead 世界模型头
├── envs/                   # MarioEnv, PixelMarioEnv, VecEnv, controls, openings
├── data/                   # 教师轨迹采集 (demos.py) 与因果窗口数据集 (dataset.py)
├── algorithms/             # ppo.py, ppg.py, aux.py, bc.py
└── eval/                   # policy.py + evaluator.py (统一 CUDA Graph 面板 / 单关 / 连关 / 录屏)
```

配置文件均遵循同一份声明式 YAML 格式（`env` / `reward` / `model` / `algorithm` / `train` / `eval`）：`configs/ppo.yaml`、`configs/ppg.yaml` 及 `configs/intrinsic_{episodic,rnd,dynamics,control,goals}.yaml`。
如需在任意在线 RL 实验中端到端联合训练帧预测世界模型，只需在 YAML 里配置 `model.world_model: true` 和 `algorithm.world_model_weight: 0.1`（正式评测时 `frame_head` 不会参与推理）。

## 快速开始

~~~bash
uv sync --frozen
# 运行保留的最强模型（checkpoints/mario-research.pt）
uv run --frozen gamegpt eval checkpoints/mario-research.pt --split base --device cuda
uv run --frozen gamegpt eval checkpoints/mario-research.pt --split dev --cases 16 --device cuda

# 用最强模型生成教学数据
uv run --frozen gamegpt demos --output outputs/teacher.json.gz --device cuda

# 统一入口训练（换 reward / model / algorithm / world_model 只需改 YAML）
uv run --frozen gamegpt train --config configs/ppo.yaml --device cuda
uv run --frozen gamegpt train --config configs/ppg.yaml --device cuda
uv run --frozen gamegpt train --config configs/intrinsic_rnd.yaml --device cuda

# 离线架构对比（可选联合训练帧预测头）
uv run --frozen python -m gamegpt.algorithms.bc --input outputs/teacher.json.gz --output outputs/bc.csv --trials cnn vit forecast --device cuda

# 运行全部测试
uv run --frozen pytest
~~~
