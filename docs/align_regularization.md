# 一致性Adapter正则化与余弦学习率下限

四个独立单因素对照：

| 组 | 修改 | 其他设置 |
|---|---|---|
| drop000 | align_adapter.dropout: 0.1 → 0 | 原学习率调度 |
| drop020 | align_adapter.dropout: 0.1 → 0.2 | 原学习率调度 |
| floor1e7 | scheduler.min_lr: 1e-6 → 1e-7 | 原Adapter dropout=0.1 |
| floor5e7 | scheduler.min_lr: 1e-6 → 5e-7 | 原Adapter dropout=0.1 |

每组AGIQA-3K/AIGCIQA2023各60轮，共8次下游，GPU1串行。不跑1K、不重新预训练、不追加热身。不叠加此前残差强度、任务倍率、困难比例或排序间隔实验结果。

Dropout是AG/AP/AT内部MLP的随机失活，与评分头dropout=0.2、QA dropout=0.1、门控dropout不同。本轮仅修改align_adapter.dropout。参数形状、层结构与表示迁移不变，残差系数0.1。dropout=0会改变训练随机数消耗，不承诺与旧训练逐位一致；eval模式dropout关闭，同一权重输入输出应相同。

余弦下限是所有组共同的绝对eta_min，包含CLIP、ResNet、全局投影、PI/PT及质量/一致性头；不是仅调整一致性，也不保持质量侧学习率轨迹不变。初始分组/LR不变：CLIP/ResNet=2e-6，全局投影/上下文=1e-5，PI/PT及质量/一致性组=1e-4。T_max=60，epoch e日志在scheduler.step之后，lr=eta_min+(initial_lr-eta_min)*(1+cos(pi*e/60))/2；打包前核验所有实际参数组60轮学习率轨迹。

固定 configs/current_tuning_reference 原最好基线，原预训练SHA256 fa702194827ea2023375cef8dfec6014e9dd91fd80207a00ecebbb7ae6e34686，第4轮Component Anchor。保持projection_only_v1、5上下文、legacy六维NSS、negative和质量文本CE关闭；AG/AP/AT残差0.1、任务倍率1、困难比例0.35、排序间隔0.02；3K质量Soft-SROCC=0.02，2023=0.04；seed/split_seed=42。train/val/test分开，最大val_quality_SROCC选模，同轮报告两个任务SROCC/PLCC。验证集用于候选比较，不按测试集选训练轮次；单seed小幅差异不能直接视为稳定提升。

候选源码/来源/配置/完整60轮/实际划分/优化器分组及损失核验沿用原流程。2023可逐成员比对原划分，历史3K未保存成员时只核验现有种子/划分证据，不补造清单。旧结果不覆盖，完整结果核验后跳过；部分输出保留并报错，--continue不是断点恢复。

## 服务器命令

```bash
git pull --ff-only origin work && bash scripts/launch_align_regularization_background.sh
```

nohup+setsid在GPU1后台串行运行8次。与已有GPU1队列共用锁，拒绝并行启动这些队列；不管理其他不使用该锁的程序。VSCode断开不终止后台进程，机器重启会中断。

查看进度，完成应显示Verified: 8 / 8：

```bash
bash scripts/run_align_regularization.sh status
```

打包：

```bash
bash scripts/run_align_regularization.sh pack
```

生成 projection_only_v1_v2_align_regularization_v1_results.tar.gz，含候选及基线CSV、配置快照、日志、元数据、来源指纹、完成清单和划分记录，不含权重；已有同名包拒绝覆盖。

仅检查或打印计划：

```bash
bash scripts/run_align_regularization.sh check-configs
bash scripts/run_align_regularization.sh all --dry-run
```

单队列可用dropout/floor，单变体如drop000 agiqa3k。云端CPU拒绝真实训练。

## 云端验证记录

139项一致性相关测试通过，包含6项本轮专项。专项验证精确单因素配置、原表示113个张量完整迁移、dropout在AG/AP/AT中生效且其他dropout不变、相同权重eval输出一致、参数组及初始LR不变、真实CosineAnnealingLR全部组60步轨迹/终点、8次模拟产物核验与无权重打包、有效LR篡改拒绝、CPU真实训练拒绝和旧结果/部分目录保护。配置检查、8组dry-run、Python编译和shell语法检查通过。模型与训练器源码未修改；云端没有真实训练。
