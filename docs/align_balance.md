# 一致性残差强度与任务平衡对照

四组单因素对照，每组AGIQA-3K/AIGCIQA2023各60轮，共8次下游。全部在GPU1串行，不重新预训练、不新增热身、不跑1K。

| 组 | 唯一实验因素 | 设置 |
|---|---|---|
| adapter050 | AG/AP/AT共同残差系数 | 0.1 → 0.05 |
| adapter200 | AG/AP/AT共同残差系数 | 0.1 → 0.2 |
| task050 | 完整一致性目标倍率 | 1 → 0.5 |
| task200 | 完整一致性目标倍率 | 1 → 2 |

残差按 x+s·MLP(x) 计算，现有模型的同一配置作用于全局图像AG、局部图像AP、文本AT，不是只改变AG/AT。层结构、投影和权重来源不变；s是Python浮点属性，不会被加载state_dict覆盖。两组均从原预训练继承相同表示权重。

源码中 lambda_align 只乘最终一致性MSE，不是任务总权重。因此任务组同时缩放四个启用系数：lambda_align=1、lambda_align_aux=0.3（同时作用全局和局部）、lambda_rank_align=0.03、lambda_srocc_align=0.04。0.5组对应0.5/0.15/0.015/0.02，2组对应2/0.6/0.06/0.08。这样 L=L_quality+c·L_alignment，质量目标保持原样。这是一个概念因素，并非把多个独立扫描叠加。负样本、质量文本CE、最终合并任务仍关闭。未更改训练器或旧默认行为。

固定使用 configs/current_tuning_reference 的原最好基线；预训练SHA256 fa702194827ea2023375cef8dfec6014e9dd91fd80207a00ecebbb7ae6e34686，第4轮Component Anchor来源，不使用最近parallel_local/main_region/warm检查点。seed/split_seed均42，train/val/test分离。3K质量Soft-SROCC=0.02，2023=0.04；原legacy六维NSS、projection_only_v1、5上下文词元。全局投影LR1e-5，PI/PT及一致性组LR1e-4，CLIP/ResNet LR2e-6，其余组不变。

每次完整60轮，按最大val_quality_SROCC选模，统一报告同轮Quality和Alignment SROCC/PLCC。候选比较以验证集为依据，不按测试成绩选择训练轮次。已有基线不重跑。配置、来源、完成状态、CSV、实际划分成员、参数组/LR、每轮有效损失均核验。已有完整结果核验后才跳过；部分结果保留并报错，--continue不是断点恢复。模型权重未包含在结果包中。

## 服务器命令

```bash
git pull --ff-only origin work && bash scripts/launch_align_balance_background.sh
```

此后台脚本先核验全部来源/基线/已有结果，然后在GPU1执行8次训练。nohup+setsid使VSCode断开后仍能运行；机器重启会中断。与此前GPU1实验共享队列锁，拒绝同时启动这些队列。其他未使用该锁的程序不受管理。

```bash
bash scripts/run_align_balance.sh status
```

全部完成后应显示 Verified: 8 / 8。如果报缺文件，表示未完成或结果不完整，不应删除目录或伪造完成清单。日志位置启动时打印，可用 tail -f 查看。

```bash
bash scripts/run_align_balance.sh pack
```

生成 projection_only_v1_v2_align_balance_v1_results.tar.gz，含8组候选和原基线CSV、配置快照、日志、划分成员、运行/来源/完成指纹及协议说明，不含模型权重。同名包拒绝覆盖。

可先只检查配置/打印计划，不读取大模型、不真实训练：

```bash
bash scripts/run_align_balance.sh check-configs
bash scripts/run_align_balance.sh all --dry-run
```

单独运行残差组或任务组可分别用 adapter/task，单组用 adapter050 agiqa3k 等；都固定GPU1。云端仅执行合成测试，CPU拒绝真实训练。

## 云端验证

126项 test_align_*.py 测试全部通过（包含6项本轮专项）。专项覆盖精确配置差异、完整一致性目标与真实梯度缩放、质量目标不变、完整表示迁移后AG/AP/AT残差属性生效、质量eval输出不变、参数组/LR不变、8次模拟训练产物核验与无权重打包、已有结果/部分目录保护、CPU真实训练拒绝及错误目标篡改拒绝。8组shell dry-run、配置检查、Python编译及shell语法检查通过。云端未启动真实训练。
