# Mario 实验复现

[研究记录](mario-research.md) · [原始基线](training.md)

## 直接验证已交付的模型

仓库另附一份冻结的研究模型。在已准备本地 ROM 的项目根目录运行第一条命令，可复核真实连续路线。第二条只在内存中汇总原始开局和 8 个开发开局，不会生成逐局记录。

~~~bash
uv run --frozen gamegpt campaign --checkpoint checkpoints/mario-research.pt --device cuda
uv run --frozen python -m gamegpt.research.measure checkpoints/mario-research.pt --cases 8
~~~

## 从原始模型重做实验

在项目根目录执行。依赖与本地 ROM 说明见 [README](../README.md)。下文默认 CUDA。CPU 验证可给模型命令加 `--device cpu`。把中间产物放在独立目录，示范只临时用于训练。完整测试只在确定最终模型后进行。

## 动作、基线和训练数据

| 配置值 | 物理操作 | 网络输出 |
| --- | --- | --- |
| legacy12 | 水平三种选择与 A、B 组合 | 12 类 |
| release12 | 用 ↓ 替换单独的 B | 12 类 |
| standard14 | 旧标准 12 类加 ↓、↑ | 14 类 |
| full36 | 水平、垂直、A、B 的合法组合 | 36 类，或设置 model.factorized 为 true 使用 10 个分数 |

从头训练的默认画面配置使用 standard14。无 controls 字段的旧文件仍按原配置解码。旧发布权重同时保留原始[微调配置](../configs/all-stages.yaml)。[研究配置](../configs/research.yaml)允许按键语义扩展，保留历史按键起始符。四个独立输出头的分数相加后，在 36 个合法动作上归一化。这等价于四组概率的乘积，PPO 针对完整动作计算一次概率比。每个动作持续 6 帧。

~~~bash
work=outputs/mario-lab
uv run --frozen python -m gamegpt.research.measure "$work/expanded.pt" --migrate configs/research.yaml --cases 8 --output "$work/zero.json"
uv run --frozen python -m gamegpt.research.demos --cases 24 --output "$work/teacher.json.gz"
uv run --frozen python -m gamegpt.research.probe --input "$work/teacher.json.gz" --output "$work/recovery.json.gz"
~~~

采集程序重新运行原始发布权重。示范只包含训练开局描述和压缩按键，训练时在内存中还原灰度图并验证自然结算。原始开局属于训练分布。开发与测试开局禁止加入示范。模拟器版本、计算设备和浮点误差都可能影响长路线，原始通关复核失败时程序会停止生成示范。

## 训练算法与视觉模型

~~~bash
uv run --frozen python -m gamegpt.research.online --modes online replay recovery --output "$work/ppo.csv"
uv run --frozen python -m gamegpt.research.online --algorithms ppg --modes online replay --output "$work/ppg.csv"
uv run --frozen python -m gamegpt.research.offline --trials cnn joint factor h1 h4 h16 h32 --seeds 314159 271828 --epochs 50 --output "$work/ablation.csv"
~~~

在线比较复用同一个学习器，默认每个种子 262,144 次决策。PPO 采用裁剪目标和 GAE。PPG 用单独的价值网络，每 4 批进入一次辅助阶段，固定当前策略作为 KL 参照，辅助训练 2 轮。标准训练入口也支持 train.algorithm 取 ppo 或 ppg，train.optimizer 取 adam 或 adamw。仅恢复用的 latest.pt 包含优化器、模拟器以及尚未完成的辅助阶段状态。

离线比较从随机权重开始，使用相同示范和采样顺序。每批 512 个位置，按 16 步切块共享图像编码。每个位置仍有独立的完整历史。末块填充不计入损失。用开发开局实玩选型，动作拟合率只能衡量训练数据上的预测。现有示范来自 12 动作教师，不能据此判断新动作在自由探索中的全部价值。

## 搜索与联合训练

~~~bash
uv run --frozen python -m gamegpt.research.rejoin --output "$work/merged.json.gz"
uv run --frozen python -m gamegpt.research.diversity --output "$work/diverse.json.gz"
uv run --frozen python -m gamegpt.research.refine --extra "$work/merged.json.gz" --output "$work/rejoined.pt"
uv run --frozen python -m gamegpt.research.refine --init "$work/rejoined.pt" --extra "$work/merged.json.gz" "$work/diverse.json.gz" --copies 8 --passes 48 --output "$work/combined.pt"
uv run --frozen python -m gamegpt.research.measure "$work/combined.pt" --cases 32 --output "$work/combined.json"
~~~

搜索只发生在训练阶段。连续示范从标题画面运行到最终结算，旧路线的后续动作只有从新开局完整验证成功才能加入训练。计时只用来筛选候选，游戏记忆、关卡编号、时间和路线库都不进入模型。变更任务后优先使用新的输出路径，避免将不同设置追加到同一汇总表。

## 验收与存储

不指定 --cases 时默认使用全部 128 个开发开局。指定 --test-sha256 时只接受已经冻结的文件摘要，禁止截取测试子集。--compare-release 会同时复核原始权重，按开局类型分层、对相同开局做 5,000 次配对重采样，每个开局的 32 关结果一起抽取。区间描述这组固定开局的变化，不代表新游戏或新关卡。

研究命令在内存中汇总各局。结果只写每次实验一行或每个冻结模型一份概览。每个模拟器独立更新历史，自动过场不能跳过。连续挑战从标题开始，失败即停，禁止回滚或重试。

## 分离训练因素

以下对照共享已生成的示范。先分别验证只增加连续路线、改变训练开局覆盖，以及扩展单关数据三种做法。最后一项搜索需要的模拟器时间较长。

~~~bash
uv run --frozen python -m gamegpt.research.refine --init "$work/rejoined.pt" --extra "$work/merged.json.gz" --copies 8 --epochs 12 --passes 48 --output "$work/routes-only.pt"
uv run --frozen python -m gamegpt.research.measure "$work/routes-only.pt" --cases 32 --compare-release --output "$work/routes-only.json"
uv run --frozen python -m gamegpt.research.rejoin --align --output "$work/align-merged.json.gz"
uv run --frozen python -m gamegpt.research.rejoin --align --seed 6071 --rounds 3 --output "$work/moving.json.gz"
uv run --frozen python -m gamegpt.research.refine --init "$work/routes-only.pt" --extra "$work/merged.json.gz" "$work/align-merged.json.gz" "$work/moving.json.gz" "$work/diverse.json.gz" --copies 10 --epochs 12 --passes 40 --fill-missing --thin --output "$work/mixed.pt"
uv run --frozen python -m gamegpt.research.diversity --attempts 12 --checks 64 --limit 12 --output "$work/wide.json.gz"
~~~

训练候选的 --align 只对搜索阶段生效。--fill-missing 只给教师尚未成功的关卡与开局类型组合补充独立示范。--thin 先重放完整轨迹，仅在行为克隆阶段去掉相同动作序列中画面完全相同且历史已重合的尾部。训练结束后按预测分数差筛选薄弱决策，混入随机示范复习。原始开局与自然连续示范在处理相同输入的冲突标签时优先。

## 补充对照

~~~bash
uv run --frozen python -m gamegpt.research.online --optimizers adamw --modes online replay recovery --output "$work/adamw.csv"
uv run --frozen python -m gamegpt.research.probe --input "$work/teacher.json.gz" --repair --output "$work/repair.json.gz"
uv run --frozen python -m gamegpt.research.robust --input "$work/wide.json.gz" --output "$work/robust.json.gz"
uv run --frozen python -m gamegpt.research.diversity --all-profiles --seed 6083 --attempts 8 --checks 32 --limit 12 --output "$work/profiles.json.gz"
~~~

--repair 只保留原序列未能完成、但额外改动下一个按键可以完成的轨迹。--focus 8 限制回放采样范围到扰动后的前 8 步。相邻开局搜索仅使用训练开局，按同一规则为成功开局少于 6 个的路线尝试短按键替换。仅当覆盖确实改善且能从起点通过真实过场才接受替换。

## 按训练覆盖补充示范

~~~bash
uv run --frozen python -m gamegpt.research.refine --init "$work/routes-only.pt" --extra "$work/merged.json.gz" "$work/robust.json.gz" "$work/profiles.json.gz" --copies 8 --epochs 12 --passes 36 --fill-missing --thin --output "$work/coverage.pt"
uv run --frozen python -m gamegpt.research.offline --trials medium large vit high vit-high --seeds 314159 271828 --epochs 50 --output "$work/vision.csv"
~~~

大模型改变网络宽度、层数和头数，无法区分各自贡献。高分辨率 CNN 在投影前池化到和基线相同的网格。ViT 将单帧转换成 7 × 8 个图像块，用两层双向空间注意力处理，再由同一个因果时序网络生成操作。两种输入分辨率使用相同的图像块数量。

## 研究首次按压的持续时间

~~~bash
uv run --frozen python -m gamegpt.research.tempo --output "$work/tempo.json.gz"
uv run --frozen python -m gamegpt.research.refine --extra "$work/tempo.json.gz" --copies 16 --epochs 16 --passes 40 --workers 10 --thin --output "$work/tempo.pt"
~~~

候选筛选只使用训练开局。为适配持续时间不同的轨迹，去重时按序列末端对齐，并保留起始标记、按键历史或画面仍有差别的所有窗口。

## 复核原始动作的遗忘

~~~bash
uv run --frozen python -m gamegpt.research.retention --init "$work/coverage.pt" --output "$work/retained.pt"
uv run --frozen python -m gamegpt.research.measure "$work/retained.pt" --device cpu --cases 32 --compare-release --output "$work/retained-cpu.json"
~~~

上述输出层调整只使用原始训练开局，最多投影 128 次，失败时不导出。CPU 对照作为跨设备诊断。

## 单关时间变化与自由探索

~~~bash
uv run --frozen python -m gamegpt.research.tempo --teacher "$work/robust.json.gz" --independent --output "$work/wait.json.gz"
uv run --frozen python -m gamegpt.research.refine --init "$work/tempo.pt" --extra "$work/tempo.json.gz" "$work/wait.json.gz" --copies 16 --epochs 10 --passes 28 --rate 0.000025 --workers 8 --fill-missing --thin --output "$work/wait.pt"
uv run --frozen python -m gamegpt.research.online --scratch cnn joint factor --scale 1 --rate 0.00015 --output "$work/scratch.csv"
~~~

从零训练的 cnn、joint、factor 分别使用 14 类、36 类和四个独立输出头。三个方案都保留四个方向和 A、B 键，均排除同时按相反方向。

## 补充单关示范后的回归验证

~~~bash
uv run --frozen python -m gamegpt.research.retention --init "$work/wait.pt" --output "$work/wait-guarded.pt"
uv run --frozen python -m gamegpt.research.measure "$work/wait-guarded.pt" --cases 32 --output "$work/wait-guarded.json"
uv run --frozen python -m gamegpt.research.tempo --seed 19573 --rounds 6 --limit 32 --output "$work/tempo2.json.gz"
~~~

--audit 会在批量评估结束后，用项目原有的单台模拟器调用重新核对原始开局和各类型第一个成功开局。只统计复核一致数与累计按键次数。复核不会修改首次评估的结果。

## 延长训练与纠错对照

~~~bash
uv run --frozen python -m gamegpt.research.online --scratch cnn joint factor --scale 1 --rate 0.00015 --updates 256 --cases 32 --output "$work/scratch-extended.csv"
uv run --frozen python -m gamegpt.research.online --modes recovery --focus 8 --perturbed "$work/repair.json.gz" --output "$work/focus.csv"
uv run --frozen python -m gamegpt.research.online --modes recovery --focus 8 --perturbed "$work/recovery.json.gz" --output "$work/focus.csv"
uv run --frozen python -m gamegpt.research.tempo --parent "$work/tempo.json.gz" --rounds 3 --limit 40 --seed 4925 --output "$work/evolved.json.gz"
~~~

## 更长的在线比较与按键时刻扫描

~~~bash
uv run --frozen python -m gamegpt.research.online --modes replay --algorithms ppo ppg --updates 256 --cases 32 --output "$work/extended.csv"
uv run --frozen python -m gamegpt.research.intervals --input "$work/robust.json.gz" "$work/teacher.json.gz" "$work/profiles.json.gz" --output "$work/intervals.json.gz"
~~~

扫描只在训练环境等待。最早的候选时刻在最长的训练热身加上完整的历史窗口之后。对每个候选，检查长度为 6 帧的滑动区间，优先选择多种帧位置都能成功的路线。全面重放后，每种帧位置最多保留 3 个开局。单关奖励和最长决策次数不因等待而豁免。

## 从等待后的状态补充探索

~~~bash
uv run --frozen python -m gamegpt.research.intervals --input "$work/intervals.json.gz" --supplement 10 --output "$work/augmented-intervals.json.gz"
uv run --frozen python -m gamegpt.research.refine --init "$work/tempo.pt" --extra "$work/tempo.json.gz" "$work/augmented-intervals.json.gz" --copies 16 --epochs 10 --passes 28 --rate 0.000025 --workers 6 --fill-missing --thin --output "$work/intervals.pt"
uv run --frozen python -m gamegpt.research.online --parent "$work/wait-guarded.pt" --extra "$work/tempo.json.gz" "$work/wait.json.gz" --modes replay --cases 32 --output "$work/continuation.csv"
~~~

最后一条命令复用上游学习过的示范。它校验示范摘要和重建的监督样本数，防止用不同的数据冒充同一回放对照。为节省空间，最终交付不保留中间示范。需要复现时请按前面的命令重新生成同一轮配套文件。

## 平衡两种训练起步时刻并复核最后阶段

~~~bash
uv run --frozen python -m gamegpt.research.balance --input "$work/augmented-intervals.json.gz" --output "$work/balanced.json.gz"
uv run --frozen python -m gamegpt.research.refine --init "$work/tempo.pt" --extra "$work/tempo.json.gz" "$work/balanced.json.gz" --copies 16 --epochs 10 --passes 28 --rate 0.000025 --seed 314159 271828 161803 --workers 8 --fill-missing --both-phases --thin --output "$work/balanced.pt"
uv run --frozen python -m gamegpt.research.online --parent "$work/wait-guarded.pt" --extra "$work/tempo.json.gz" "$work/wait.json.gz" --modes replay --updates 1500 --cases 128 --seeds 314159 271828 161803 --keep "$work/long-eligible.pt" --output "$work/long.csv"
~~~

多种子联合训练共用一次数据重放，临时模型文件名带种子后缀。多种子在线比较只在原始独立与连续均通过 32 关的候选之间保留一份权重。若无合格候选，只有汇总表，不会生成权重文件。

## 控制器对照

~~~bash
uv run --frozen python -m gamegpt.research.buttons "$work/wait-guarded.pt" --device cpu --cases 8
~~~

该诊断冻结模型，在每次选择动作前分别屏蔽含 ↑、含 ↓ 或仅 B 的控制组合，模型仍然看实时画面并根据实际动作继续决策。屏蔽操作只用于诊断，不参与训练和正式成绩计算。

## 完整开发验证

在主试验和两个复核种子上都先使用完整的 128 个开发开局。第三个种子在原始训练动作上有一个分类错误，因此额外应用同一项输出层恢复约束。前两个种子在原始训练动作上均无分类错误。

~~~bash
uv run --frozen python -m gamegpt.research.measure "$work/tempo.pt" --cases 128 --output "$work/tempo-dev.json"
uv run --frozen python -m gamegpt.research.measure "$work/wait-guarded.pt" --cases 128 --output "$work/full-dev.json"
uv run --frozen python -m gamegpt.research.measure "$work/intervals.pt" --cases 128 --output "$work/intervals-dev.json"
uv run --frozen python -m gamegpt.research.measure "$work/balanced-314159.pt" --cases 128 --output "$work/balanced-314159-dev.json"
uv run --frozen python -m gamegpt.research.measure "$work/balanced-271828.pt" --cases 128 --output "$work/balanced-271828-dev.json"
uv run --frozen python -m gamegpt.research.retention --init "$work/balanced-161803.pt" --output "$work/balanced-161803-guarded.pt"
uv run --frozen python -m gamegpt.research.measure "$work/balanced-161803-guarded.pt" --cases 128 --output "$work/balanced-161803-dev.json"
uv run --frozen python -m gamegpt.research.refine --init "$work/tempo.pt" --extra "$work/tempo.json.gz" "$work/balanced.json.gz" --copies 16 --epochs 10 --passes 28 --rate 0.000025 --seed 314159 --workers 6 --fill-missing --both-phases --thin --up-before-move 2 --output "$work/up.pt"
~~~

## 只更新视觉编码器

~~~bash
uv run --frozen python -m gamegpt.research.refine --init "$work/balanced-314159.pt" --extra "$work/tempo.json.gz" "$work/balanced.json.gz" --copies 16 --epochs 0 --passes 48 --review-rate 0.00004 --vision-only --workers 8 --fill-missing --both-phases --thin --output "$work/vision-refined.pt"
~~~

此命令跳过全网络拟合，复核时只更新视觉编码器。它与历史发布时的视觉补训实现相互独立。

## 复核相同视觉训练方法

~~~bash
uv run --frozen python -m gamegpt.research.refine --init "$work/balanced-271828.pt" --extra "$work/tempo.json.gz" "$work/balanced.json.gz" --copies 16 --epochs 0 --passes 48 --review-rate 0.00004 --vision-only --seed 271828 --workers 7 --fill-missing --both-phases --thin --output "$work/vision-271828.pt"
uv run --frozen python -m gamegpt.research.refine --init "$work/balanced-161803-guarded.pt" --extra "$work/tempo.json.gz" "$work/balanced.json.gz" --copies 16 --epochs 0 --passes 48 --review-rate 0.00004 --vision-only --seed 161803 --workers 7 --fill-missing --both-phases --thin --output "$work/vision-161803.pt"
uv run --frozen python -m gamegpt.research.measure "$work/up.pt" --cases 128 --output "$work/up-dev.json"
uv run --frozen python -m gamegpt.research.measure "$work/vision-refined.pt" --cases 128 --output "$work/vision-dev.json"
~~~

## 诊断一次输入丢失

~~~bash
uv run --frozen python -m gamegpt.research.buttons checkpoints/best.pt --stress
uv run --frozen python -m gamegpt.research.buttons "$work/vision-refined.pt" --stress
~~~

每关原始开局运行 8 次，分别在第 10、30、50、70、90、110、130、150 次决策将一次操作替换成空输入并持续 6 帧。历史中记录实际执行的空操作，之后仍由模型决策。该诊断不参与选模，若原本就会选择空输入则单列剔除后的计数。

## 冻结与验收

如果只想运行已交付的模型，使用首页的快速运行命令。完整复现实验时，应先完成开发面板，再独立把选定文件复制到新位置。下面的冻结命令只接受完整开发集，拒绝使用保留集成绩排序，也拒绝评估后发生变化的权重。长程试验没有达到原始开局门槛，因此没有生成额外的合格权重。

~~~bash
uv run --frozen python -m gamegpt.research.freeze \
  --candidate "$work/tempo.pt" "$work/tempo-dev.json" \
  --candidate "$work/wait-guarded.pt" "$work/full-dev.json" \
  --candidate "$work/intervals.pt" "$work/intervals-dev.json" \
  --candidate "$work/balanced-314159.pt" "$work/balanced-314159-dev.json" \
  --candidate "$work/balanced-271828.pt" "$work/balanced-271828-dev.json" \
  --candidate "$work/balanced-161803-guarded.pt" "$work/balanced-161803-dev.json" \
  --candidate "$work/up.pt" "$work/up-dev.json" \
  --candidate "$work/vision-refined.pt" "$work/vision-dev.json" \
  --candidate "$work/vision-271828.pt" "$work/vision-271828-dev.json" \
  --candidate "$work/vision-161803.pt" "$work/vision-161803-dev.json" \
  --output "$work/selected.pt"
digest=$(sha256sum "$work/selected.pt" | cut -d ' ' -f 1)
uv run --frozen python -m gamegpt.research.measure "$work/selected.pt" \
  --test-sha256 "$digest" --compare-release --audit --output "$work/acceptance.json"
~~~

复现前请区分“开发开局”和“保留开局”。所有训练和选模都应在运行最后一条命令之前结束。复现结果受设备、并行批量和浮点误差影响。
