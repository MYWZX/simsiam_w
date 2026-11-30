# 排序监督拟合与迁移诊断（只推理）

读取已完成semantic repair **rank**模型与该实验绑定的τ=0.1直接对照。
默认两个数据集、quality与joint两种预先声明的选模方式，共8次逐个模型加载。
不训练、不构建优化器、不更换评分路径、不访问test图片、不覆盖结果。
原历史基线仍独立保留，本诊断不重新定义最好基线。

## 数据与权重

- TRAIN直接读取rank实验保存的`semantic_training_pairs.json`，SHA必须与实际训练配置和元数据一致。不重新挑选、扩充或自动复核标签。
- VAL读取此前完成诊断的`input_cases.json`，必须匹配同目录`report.json`的原指纹。默认在`run_logs`下发现；同内容备份允许，不同内容多份则拒绝自动择优。
- 原数据加载器重建实际成员，与运行记录和身份摘要核对；核验图像路径/SHA与原Prompt，拒绝TRAIN/VAL成员混入、实体图像重叠、外国数据集或变更的复核内容。
- 只统计`confirmed_original_better`；candidate/rejected/equivalent均不进入方向胜率。原模型辅助复核来源原样保留，不升级成人工金标准。
- 两集合使用相同确定性整图eval变换。TRAIN是监督样本上的eval拟合检查，不是增强训练损失的重建。
- 推理前核验60轮完成状态、选中轮次/策略、来源、物理权重SHA和配置；推理时严格加载全部参数及非持久缓冲区，全部冻结、eval、inference_mode。缺权重明确停止，不能以预训练或日志替代。

## 统计口径

对Global、Local、Final分别计算`Δ = 原描述分数 − 修改描述分数`。
Δ>1e-6为win，Δ<-1e-6为loss，其余为tie。平局不算成功。
输出N、图像数、胜/负/平局数、胜率、分差均值/中位数/范围、达到原训练margin=.02的比例。
同时报告按配对统计及按图像均衡统计的胜率，避免一图多配对导致权重差异。

分开记录“Local为win而Final为loss”和“Local为win而Final非win（含平局）”。
同配对比较rank相对control的分差变化、纠正与退化，并保存实际全局门控权重。
符号反转不构成门控导致失败的因果证明。

TRAIN/VAL胜率差只描述两个小样本集合，不能排除类别构成差异，不构成过拟合的统计证明。
验证配对已经被多轮观察，属于探索性诊断，不是新的独立测试集。
两种选模均保留，不能根据这些诊断或测试结果临时择优改主协议。

## 服务器命令

先同步。audit不构建模型、不启动推理、不创建结果目录：

```bash
git pull --ff-only origin work
bash scripts/run_semantic_rank_fit.sh audit
```

默认复用`run_logs/semantic_train_pairs_ai_review_v1`的训练封存配对、
`run_logs/semantic_capture_plan_v1/models.json`声明的精确直接对照，
以及`run_logs`中旧语义诊断/词元探针的`report.json`和`input_cases.json`。
发现多份不同验证内容时，显式选择此前完成的诊断目录（不是候选生成目录）：

```bash
bash scripts/run_semantic_rank_fit.sh audit \
  --validation-3k run_logs/semantic_token_probe_3k_v1 \
  --validation-2023 run_logs/semantic_token_probe_2023_v1
```

后台执行整组推理，避免VS Code断开影响；启动器先audit，通过后才nohup：

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/launch_semantic_rank_fit_background.sh
```

若audit用了显式路径，给后台命令传相同参数。脚本打印PID、日志位置及tail监控命令。
默认结果`run_logs/semantic_rank_fit_v1`，已存在则拒绝覆盖。新一轮用`--output 新目录`。
可用`--dataset agiqa3k|aigciqa2023`单独检查，或`--selection quality|joint`只检查指定策略；默认全部。
`--device cpu`允许小规模CPU推理，仍不训练。命令只读取原训练/验证数据，不读取test图片。

## 输出

- `scores.csv`：每对原/改Global、Local、Final、分差、方向、门控值及质量不变性核查。
- `summary.csv`、`report.json`：按数据集/模型/选模/集合/类别统计，保留分母和来源。
- `paired_changes.csv`：相同配对上rank相对control的改善、退化及分差变化。
- `fit_gaps.csv`：同模型同策略下TRAIN/VAL胜率及平均分差。
- `win_rates.png/pdf`：TRAIN/VAL与Global/Local/Final胜率柱图，每柱标真实胜数/N。
- `local_final_deltas.png/pdf`：Local与Final分差散点，右下象限为局部方向正确而最终方向错误。
- `report.html`：完整图像和统计。PNG长边至少4000像素，PDF保留矢量元素。
- `completion_manifest.json`：推理和渲染全部成功后才写入，保存所有派生产物SHA。

完成后打包（再次核验所有指纹，目标存在则拒绝覆盖）：

```bash
bash scripts/run_semantic_rank_fit.sh pack
```

生成`semantic_rank_fit_v1_results.tar.gz`，含CSV/JSON/HTML/PNG/PDF及原配对副本，
不含权重或原始图片。复核数据只在服务器本地保存，不提交GitHub。
自定义结果目录通过`--input`打包；`--output 新文件.tar.gz`指定新包名。

先判断训练配对是否学会，再比较封存VAL的相同指标。
TRAIN未拟合时再考虑采样/权重/目标；TRAIN正确而VAL退化时优先检查覆盖、标签范围与泛化，
不因这些小样本结果自动启动新的训练。
