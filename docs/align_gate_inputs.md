# 一致性Gate输入结构对照

两组下游，每组3K/2023各60轮，共4次，GPU0后台串行。使用原最好基线预训练SHA256 fa702194827ea2023375cef8dfec6014e9dd91fd80207a00ecebbb7ae6e34686、第4轮Component Anchor。不重新预训练，不跑1K，不叠加此前调参结果，不追加热身。

| 模式 | 输入顺序 | 输入维度 | MLP |
|---|---|---:|---|
| 原默认 global_text_scores | g_A,t_A,s_G,s_L | 514 | 514→256→1 |
| local: global_local_text_scores | g_A,p_A,t_A,s_G,s_L | 770 | 770→256→1 |
| scores: scores_only | s_G,s_L | 2 | 2→256→1 |

配置为 model.align_gate.input_mode；未配置时保留历史参数、初始化和前向行为。局部输入是文本引导池化后的p_A，不是全部P_A token。非默认模式只支持当前下游双任务projection_only_v1原局部路径，拒绝预训练、quality-only、常数输出/均匀池化控制、region-word/evidence/额外门控监督等不支持的组合。

原MLP为Linear→GELU→Dropout(0.2)→Linear→sigmoid。仅第一层输入维度改变；隐藏256及dropout不变。先完成历史模块初始化，再在RNG隔离区域替换第一层，保证其他模块参数和后续RNG状态与原配置相同。Gate始终是明确重新初始化的下游模块，不迁移旧Gate或把形状不匹配悄悄当成完整迁移。原表示参数完整迁移，评分头和Gate按原representation策略重置。初始化事件记录模式、实际形状、参数SHA及不迁移策略；每轮CSV记录实际Gate输入维度与模式，打包前核验。

score-only表示Gate直接只接收两个分数，不表示上游特征停止训练；两个分数仍来自可训练图像/文本分支。local模式增加p_A的直接梯度路径，scores模式只经评分路径传播。最终仍为S_A=γs_G+(1−γ)s_L，不改变两个评分头或匹配/池化计算。Gate参数数量不同属于结构消融，不宣称等参数量或必然改进。

保持原基线seed/split_seed42、train/val/test分离、60轮、max val_quality_SROCC选模，同轮报告Quality/Alignment SROCC/PLCC。3K质量Soft-SROCC0.02，2023为0.04；AG/AP/AT残差0.1，困难比例0.35，排序间隔0.02；原legacy六维NSS、5上下文、negative及质量文本CE关闭；所有初始LR策略、调度、优化器分组保持，新增/删除第一层参数仍属于align组1e-4。

## 局部匹配维度

B为batch_size，N=196，D=256。P0经过AP得到P_A: B×196×256，仍是196个局部token。匹配图像Linear(256,256)+L2归一化后为B×196×256；t_A为B×256，经另一个Linear(256,256)+L2归一化后为B×256，广播成B×1×256；逐token余弦得到B×196，在196维上softmax得到w: B×196；扩展w为B×196×1，与原P_A相乘仍为B×196×256，按token维求和得到p_A: B×256。AP本身是x+0.1MLP(x)，不会将token池化，也不是最终评分头。两个匹配投影独立，局部P0绕过PI。

## 服务器命令

```bash
git pull --ff-only origin work && bash scripts/launch_align_gate_inputs_background.sh
```

GPU0依次执行4次下游，nohup+setsid支持VSCode断开。队列只与自身启动器共享锁，不管理其他GPU0程序；请避免同时启动其他GPU0训练。GPU1正则化队列可以单独继续，输出目录独立。

```bash
bash scripts/run_align_gate_inputs.sh status
```

全部完成显示Verified: 4 / 4，随后打包：

```bash
bash scripts/run_align_gate_inputs.sh pack
```

生成 projection_only_v1_v2_align_gate_inputs_v1_results.tar.gz，含候选与原基线CSV、配置快照、日志、运行/来源/完成指纹、划分记录和协议，不含权重。已有结果不覆盖；--continue只跳过核验通过的完整结果，部分目录保留并报错，不自动断点恢复。同名包拒绝覆盖。仅检查/打印计划：

```bash
bash scripts/run_align_gate_inputs.sh check-configs
bash scripts/run_align_gate_inputs.sh all --dry-run
```

单次可用local agiqa3k、scores aigciqa2023。云端CPU不真实训练。实际CUDA训练不承诺逐位复现。历史3K基线未记录完整成员，不补造划分证据。

## 云端验证记录

191项相关测试通过：145项一致性测试（含6项本轮专项），以及46项下游/投影/共享BN/主预训练/并行预训练/关系模块回归测试。专项覆盖默认模式逐张量eval一致、非Gate参数及RNG初始化不变、真实前向池化p_A和Gate输入顺序、只分数组无直接特征输入及两分数梯度保留、原表示迁移且旧Gate明确不加载、新第一层仍在align组1e-4、真实小模型CPU合成训练后Gate更新、每轮实际维度/模式记录、非法组合拒绝、4次模拟完成/打包和部分目录保护。4组配置、shell dry-run/语法、Python编译和diff检查通过。未在云端启动真实训练。
