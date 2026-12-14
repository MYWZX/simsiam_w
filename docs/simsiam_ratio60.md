# 四组SimSiam固定总权重比例搜索（GPU0）

四项顺序为I–I、I–Answer、I–Prompt、Prompt–Answer，原系数0.15/0.20/0.25/0.05，相对比例3:4:5:1，总和0.65。此前扫描单项时同时改变了总权重；本轮固定系数总和0.65，围绕原比例扫描三个方向。

| 名称 | I–I | I–Answer | I–Prompt | Prompt–Answer |
|---|---:|---:|---:|---:|
| control | .150 | .200 | .250 | .050 |
| ii125 | .125 | .210 | .2625 | .0525 |
| ii175 | .175 | .190 | .2375 | .0475 |
| prompt275 | .150 | .175 | .275 | .050 |
| answer225 | .150 | .225 | .225 | .050 |
| pa025 | .150 | .2125 | .2625 | .025 |
| pa075 | .150 | .1875 | .2375 | .075 |

I–I变化时保持另外三项4:5:1相对比例；Prompt/Answer方向互相挪动0.025；Prompt–Answer方向变化时保持I–I与两个图文项的系数差不变。每组是一次比例扰动，不是在之前其他优化上叠加。不重新改变框架、学习率、CE/negative、5上下文、GLQA/GLA融合或NSS。固定原projection_only_v1、旧六维legacy NSS和其他全部目标。

“固定总权重”只控制四项系数之和，不能保证原始损失尺度、梯度范数、PCGrad处理后贡献相等。I–I仍归质量任务，其他三组仍归一致性任务；不改PCGrad任务划分。局部图文关系/词级关系仍各0.05，人工质量/一致性回归排序、Component Anchors/Ordinal等不变。训练记录实际生效四系数、总和及加权后的四损失贡献；拒绝lambda_quality_view_siam覆盖I–I造成名义比例与实际比例不一致。旧协议缺省行为保留。

## 不重复已有对照预训练

control预训练明确复用已完成60轮的 richhf18k_projection_only_v1_v2_main_region_60_v1_control_seed42，第9轮Component Anchor来源。固定权重SHA256：88466f0b07e9c932404b316c33ef1a3facb09aaf03d1f7ec3a8576a09ff35814；完成清单SHA256：a9e811d2bc4deb980213b675be847f04626960bebcb497658d1d6453c16c8a51。加载前校验完整60轮、配置/官方划分/初始LR/选模/来源SHA，原目录只读不改写。控制来源缺失或不符时拒绝启动，不自动换权重或重新预训练。

已有该对照的旧下游走CLIP region-word/固定0.1路径，与本轮原P0路径不同。本轮仅补跑control的3K和2023原路径下游，放入新目录，不覆盖已有结果。其余6组从原始CLIP/ResNet初始化各预训练60轮，均不加载项目旧预训练权重、不resume、不额外热身。每组下游用本组max val_component_anchor_SROCC选出的best_component_anchor_pretrain.pth，完整表示迁移、评分与融合模块沿用原重置规则。

共7组×3阶段=21项状态，其中1项预训练是已完成来源复用，新增训练20次（6次预训练、14次下游）。所有操作固定GPU0串行。实际训练可耗时较长，可先用--arm挑选单组。参考旧19轮最好基线另行保留，不能与本轮同预算control混称。

预训练均官方train/val/test分离，1976批/轮，固定60轮、T_max60，max val_component_anchor_SROCC选模。下游AGIQA-3K/AIGCIQA2023各60轮，seed/split_seed42，原configs/current_tuning_reference路径，train/val/test分离、max val_quality_SROCC选模，同轮报告两个任务SROCC/PLCC；不跑1K。

## 如何确定本轮合适的比例

每组先按原规则完成检查点选模。比例之间的主排序分数预先固定为两个数据集的验证Quality SROCC和Alignment SROCC共四个值的平均数。排序只使用这些验证指标，PLCC及测试指标同时报告但不用于挑比例；并列时优先保留control。summarize输出本轮最佳观察值，不保证全局最优，不自动更新最好基线，不自动按测试成绩追加实验。若要宣称稳定提升，后续需要独立重复/seed确认。

## GPU0服务器命令

```bash
git pull --ff-only origin work && bash scripts/launch_simsiam_ratio60_background.sh
```

启动前一次核查控制来源、离线CLIP/ResNet缓存、全部数据划分和所有已有输出。原control预训练复用后，依次control两个下游、每个候选预训练→3K→2023。nohup+setsid支持VSCode断开，主机重启会中断。与此前GPU0队列共用锁，已有同锁队列时拒绝启动，不杀其他进程；不管理不使用该锁的其他GPU0程序。

状态/排序/打包：

```bash
bash scripts/run_simsiam_ratio60.sh status
bash scripts/run_simsiam_ratio60.sh summarize
bash scripts/run_simsiam_ratio60.sh pack
```

全部完成应显示Verified: 21 / 21（包含1项复用）。结果包projection_only_v1_v2_simsiam_ratio60_v1_results.tar.gz包含21阶段证据、配置、CSV、日志、来源/完成/划分指纹，validation_ratio_ranking.json、comparison.csv和协议，不含权重。原control目录只读打包。已有输出/同名包不覆盖，--continue只跳过核验通过的完整结果，部分目录保留并报错，不自动恢复。

仅查配置，不载入大权重或训练：

```bash
bash scripts/run_simsiam_ratio60.sh check-configs
```

单独候选/仅预训练示例：

```bash
bash scripts/run_simsiam_ratio60.sh run --arm prompt275 --continue
bash scripts/run_simsiam_ratio60.sh run --stage pretrain --continue
```

比例搜索只改训练损失系数，不增加或修改模型结构/参数，不需要新模型签名；来源依靠每组不可变配置、选模、完成清单、权重SHA及启动后加载校验匹配，不能从日志替代权重。云端CPU拒绝真实训练。历史3K基线未记录成员清单，不重建伪证据；本轮各组实际成员应一致。

## 验证

云端仅运行CPU合成输入/伪训练产物测试，未启动真实数据训练。103项预训练/核心测试及145项下游回归测试通过（共248项，包含7项新增专项测试）；另单独复跑7项专项测试通过。专项覆盖四项真实损失及PCGrad之前的参数梯度、旧系数缺省/覆盖行为、21份配置、完整来源/预算/有效系数、14组下游核验、验证集独立排序、部分目录保留及不含权重的打包。另通过shell语法、21配置dry检查及git diff --check。实际GPU训练数值稳定性及最优观察比例需服务器运行后确认。
