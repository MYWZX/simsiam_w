# 一致性困难排序比例与间隔对照

四组独立单因素：ratio020/ratio050将一致性困难样本对比例从0.35改为0.20/0.50；margin010/margin040将一致性排序margin从0.02改为0.01/0.04。每组3K和2023各60轮，共8次下游，GPU1串行，不跑1K、不重新预训练或追加热身。

新增 train.align_pairwise_hard_ratio 和 train.align_pairwise_rank_margin。未配置时分别沿用 hard_rank_ratio/rank_margin，历史默认输出/梯度不变。质量及final排序仍读取原共享字段，本轮保持0.35/0.02。只设置一个新字段，另一个仍回退原值；不改变 lambda_rank_align=0.03、任务倍率1、AG/AP/AT残差0.1及其他损失系数。

实际损失先选择有效、标签差大于margin的样本对，再计算 relu(margin - 预测分数差)，取损失最大的max(1,floor(有效对数×ratio))对求均值。比例表示困难样本对的保留率，不是取样图像比例；margin同时改变标签差过滤和预测间隔要求，本轮保留原公式。这是人工一致性评分的batch内成对排序，不是额外的图文负样本训练。比例必须有限且在(0,1]；margin必须有限且非负。显式设置比例但关闭hard rank会报错。沿用批内排序，因此每批有效对数和取整会影响实际保留数。

固定原最好基线预训练SHA256 fa702194827ea2023375cef8dfec6014e9dd91fd80207a00ecebbb7ae6e34686（第4轮Component Anchor）。从 configs/current_tuning_reference 复制，seed/split_seed均42，原六维legacy NSS、projection_only_v1、5上下文词元、negative和质量文本CE关闭；3K质量SROCC权重0.02，2023为0.04。全局投影LR1e-5，PI/PT和一致性组1e-4，CLIP/ResNet 2e-6。结构、预训练迁移、优化器分组及学习率保持原样。train/val/test不合并，max val_quality_SROCC选模并报告同轮两任务SROCC/PLCC；不按测试集选轮次。

每轮CSV记录实际生效的两个排序参数，运行后必须匹配配置；来源、完成状态、有效总损失、60轮连续记录、选模、实际划分成员、参数组/LR都继承原有严格核验。已有完整结果核验后才跳过；部分输出保留并报错，--continue不做断点恢复。2023可与旧基线核对实际划分成员，历史3K基线未记录成员时不得声称已逐成员验证。

## 服务器执行

```bash
git pull --ff-only origin work && bash scripts/launch_align_rank_shape_background.sh
```

后台nohup+setsid，GPU1依次执行8次下游。与此前GPU1队列共享锁；未使用该锁的其他程序不受管理。VSCode断开不终止后台队列，但主机重启会中断。

查看状态（全部完成显示Verified: 8 / 8）：

```bash
bash scripts/run_align_rank_shape.sh status
```

打包：

```bash
bash scripts/run_align_rank_shape.sh pack
```

生成 projection_only_v1_v2_align_rank_shape_v1_results.tar.gz，含候选及原基线CSV、配置快照、日志、元数据、来源/完成指纹、划分记录、协议，不含大模型权重；同名包拒绝覆盖。单独运行可用ratio或margin队列，单变体如ratio020 agiqa3k。检查配置/只打印计划：

```bash
bash scripts/run_align_rank_shape.sh check-configs
bash scripts/run_align_rank_shape.sh all --dry-run
```

云端仅执行合成测试，CPU拒绝真实训练，不覆盖旧实验。

## 云端验证记录

133项一致性相关测试（含本轮7项专项）和22项下游/投影/共享BN回归测试全部通过。本轮专项覆盖：精确单因素配置、原配置输出/损失/梯度完全一致、实际一致性排序损失与梯度、质量/final排序不变、参数组与LR不变、真实小模型合成训练循环记录生效参数、普通非hard排序与全无标签mask、非法值拒绝、8次模拟产物核验/无权重打包、已有结果跳过及部分输出保护、错误生效参数篡改拒绝。Python编译、shell语法、8组dry-run及配置检查通过。云端未启动真实训练。
