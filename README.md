# GameGPT

GameGPT 使用游戏画面与历史按键预测下一次操作。当前实验在 NES 版《Super Mario Bros.》上进行，32 关共用一份网络权重。

## 研究模型

**在 128 个保留开局中，研究模型有 36 次从标题画面连续打完 32 关，原始发布模型为 0 次。** 两者都在训练见过的原始开局连续全通。推理使用实时画面与按键历史，不提供关卡编号、动作脚本、读档或重试。

| 同一组保留开局 | 发布模型 | 研究模型 |
| --- | ---: | ---: |
| 连续全通 | 0/128 | 36/128（28.1%） |
| 平均连续通过 | 0.63 关 | 9.97 关 |
| 每关独立启动 | 1,038/4,096（25.34%） | 1,332/4,096（32.52%） |
| 至少成功一次的独立关卡 | 26/32 | 30/32 |

研究模型保留 56 × 60 灰度输入、8 步上下文和 CNN，采用包含 ↑、↓ 及单独 B 的 14 类控制器。关键进展来自搜索和复核不同开局的成功轨迹、学习起步时机以及复习容易选错的动作。独立测试中 7-1 和 8-3 仍为 0/128，关中丢失一次输入的压力测试也出现退步。

仓库内的研究权重为 `checkpoints/mario-research.pt`，配对验收结果在 `results/mario-research.json`。准备好下文所述依赖和本地 ROM 后，用以下命令运行。

~~~bash
uv run --frozen gamegpt campaign --checkpoint checkpoints/mario-research.pt --device cuda
~~~

[研究结论与分步记录](docs/mario-research.md) · [实验复现](docs/mario-experiments.md) · [计划与验收标准](docs/mario-research-plan.md) · [14 动作配置](configs/research.yaml)

## 原始发布模型

保留[原始权重](checkpoints/best.pt)和命令行默认行为，便于复核既有基线。原始模型从训练见过的开局全通时执行 11,307 次决策，结束时保留 3 条命。在保留开局最远连续通过 5 关。下面的成绩、复现和单模型打包命令对应原始发布模型。

[原始训练过程](docs/training.md) · [发布指标](results/summary.json) · [逐关结果](results/stages.csv) · [权重校验](checkpoints/SHA256SUMS)

## 快速运行

在项目根目录使用 Python 3.12 和 uv。发布结果在 Linux x86-64、RTX 4090、PyTorch 2.10.0 和 stable-retro 1.0.2 上测得。首次安装需要下载依赖。

自行准备可使用的 World 版 NES ROM。默认路径为 `Games/super-mario-bros/Super Mario Bros. (World).nes`。也可以将环境变量 `GAMEGPT_ROM` 指向外部文件。程序会校验文件摘要。项目不包含游戏本体、存档或游戏画面。

~~~bash
uv sync --frozen
# ROM 存放在其他目录时设置
# export GAMEGPT_ROM="/path/to/your-game.nes"
uv run --frozen gamegpt campaign --device cuda
~~~

命令从标题画面启动，保留关间状态，在首次失败或最终胜利时结束。过程中不会选关、读档回滚或重试。终端显示通过关数和保存路径，运行记录写入 `outputs/`。默认使用 `checkpoints/best.pt`，无需额外下载模型。

## 如何读成绩

| GPU 评估方式 | 原始开局 | 保留开局 |
|---|---:|---:|
| 从 1-1 连续玩到最终结算 | 全通 1/1 | 全通 0/128 |
| 每关独立启动 | 32/32 | 1,038/4,096（25.34%） |

独立评估对每关使用 128 个保留开局。26 关至少通过一次，只有 4-3 达到 90% 通关率（118/128）。连续评估只在 1-1 设置开局，随后由游戏自行推进。所有关卡都参与过训练，以上结果衡量同一个游戏中开局变化的影响。

模型有 5,112,557 个参数，使用 56 × 60 灰度图、8 步上下文和 12 种按键组合。每个动作持续 6 帧。训练用内存奖励引导探索，并用成功轨迹做模仿学习。推理时网络只接收画面和按键历史。环境负责过场等待与计分，单关上限为 900 次决策。

## 重新生成评估结果

下面三次运行使用同一份权重。输出目录应为新目录。最后一条命令根据原始日志重建 `results/summary.json` 和 `results/stages.csv`。

~~~bash
uv run --frozen gamegpt campaign --device cuda --output outputs/release-check/campaign.json
uv run --frozen gamegpt campaign --device cuda --split test --output outputs/release-check/openings.json
uv run --frozen gamegpt suite --device cuda --split test --output outputs/release-check/suite
uv run --frozen python scripts/summarize.py
~~~

## 训练与打包

[全关 PPO 配置](configs/all-stages.yaml)可从发布权重开始微调。发布文件仅供推理和参数初始化，不含优化器或原始训练轨迹。训练数据构成、动作设置和复现范围见[训练记录](docs/training.md)。

~~~bash
(cd checkpoints && sha256sum -c SHA256SUMS)
python3.12 scripts/package_release.py
~~~

打包脚本按文件清单生成 `dist/GameGPT-0.1.0.zip`，包含源码、测试、配置、精简结果和唯一的模型权重。请使用生成的压缩包分发，避免将本地 ROM、依赖或实验文件一起打包。
