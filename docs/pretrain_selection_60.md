# 同一次60轮预训练：比较迁移检查点的选择规则

版本：`projection_only_v1_v2_pretrain_selection_60_v1`。本协议只启动下游，不重新预训练、续训或从其他实验补权重。

## 来源

唯一允许的预训练运行是完整control：

`richhf18k_projection_only_v1_v2_main_region_60_v1_control_seed42`

其Component Anchor选中权重SHA256固定为`88466f0b07e9c932404b316c33ef1a3facb09aaf03d1f7ec3a8576a09ff35814`，完成清单SHA固定为`a9e811d2bc4deb980213b675be847f04626960bebcb497658d1d6453c16c8a51`。先完整核验该预训练的60轮、调度、划分、配置和已有完成记录，再读取同目录的真实权重：

| 来源规则 | 实际文件 | 选模指标 |
| --- | --- | --- |
| 原对照 | `best_component_anchor_pretrain.pth` | val Component Anchor SROCC，复用已完成下游 |
| align | `best_align_pretrain.pth` | `val_align_proxy_SROCC`最大 |
| joint | `best_joint_pretrain.pth` | `val_joint_SROCC`最大 |

源码中的两任务joint为`0.5×(val_quality_proxy_SROCC+val_align_proxy_SROCC)`，不是Component Anchor均值，也不是含Final的三任务均值。预检逐轮核对该公式、最早argmax、最终摘要和checkpoint顶层选模元数据。

两个辅助检查点在原训练代码中已按各自指标保存为完整的紧凑表示权重。它们的`cfg.train.pretrain_selection_metric`仍记录原运行的Component Anchor主规则；实际辅助选择依据是checkpoint顶层的`selection_metric/selection_value/epoch`。不可修改历史配置来伪造另一次训练。

必须保留真实的Component Anchor和两个辅助权重文件。缺文件、来源不符、未完成训练、配置/模式/轮次/指标不符、缺失或多出表示参数、shape/dtype不符、非有限参数都会阻止启动。逐张量检查键集合和schema与已核验的Component Anchor表示一致，计算包含参数名、shape、dtype和原始字节的整体张量指纹；记录每个文件实际SHA256。不从日志恢复模型，不新增随机表示参数，不改用其他预训练来源。下游评分头及区域投影的初始化仍严格沿用原control。

## 第14轮重复检查点

已有60轮control日志显示align与joint均选中第14轮。这是日志线索，不能代替实际权重检查。

服务器实际读取后若两者**全部表示张量完全相同**，默认仅运行align来源的3K和2023各一次，joint关联相同结果。两个文件因元数据不同可以有不同文件SHA，但张量指纹必须一致。归档明确记录`requested_source_policy`、`actual_run_source_policy`、`shared_result`和`independently_trained`，不复制CSV冒充独立实验，不制造不存在的joint运行目录，不把复用当成重复seed。

如果同一轮的两个文件张量不同，视为异常并拒绝训练。若两规则选择不同轮、实际张量不同，则自动运行四个独立下游；实际唯一运行数以预检为准。同轮数本身不是去重依据。

## 固定下游协议

结构保持完整PI/PT、AG/AT/AP、projection_only_v1、5个上下文、原六维NSS、损失系数及初始学习率。下游与完整60轮control一样使用现有CLIP区域—词元局部路径、两个局部投影显式随机初始化。本轮只更换同一预训练运行内的选中checkpoint，不叠加region主预训练、warmup、删除模块或额外监督。

3K、2023各60轮，seed与split_seed均42，train/val/test不合并。主要仍按下游验证质量SROCC选模，joint mean只作为另列诊断。对照结果复用原60轮control，绑定其CSV、完成清单、来源、实际划分和局部初始投影指纹。控制组下游大权重不是本次初始化输入；其封存CSV/元数据用于结果比较。新运行的实际选中下游大权重仍完整保存在服务器。

新版本独立目录；`run_logs/projection_only_v1_v2_pretrain_selection_60_v1/source_inventory.json`在首次成功预检后绑定来源及别名，之后输入权重或别名改变会拒绝继续。同源不是只靠文件名/路径判断。对照旧结果只读，不改写旧封存记录。

## GPU1命令

```bash
git pull --ff-only origin work
bash scripts/run_pretrain_selection_60.sh sources
```

`sources`只读真实权重并打印核验清单，不占用GPU训练、不创建训练目录。只有`all_available=true`才能继续；缺文件时从原实验保存的真实文件恢复，不能通过重命名旧模型/空文件或修改清单绕过。

一条后台命令自动完成需要的下游：

```bash
bash scripts/launch_pretrain_selection_60_background.sh
```

全部在GPU1串行，使用nohup/setsid和与关系消融共用的GPU1锁。先预检两种真实来源、对照结果、文本缓存和实际数据成员，再启动`train_cm_iqa.py`；没有预训练入口。原GPU0队列保持独立。

查看状态与完成后打包：

```bash
bash scripts/run_pretrain_selection_60.sh status
bash scripts/run_pretrain_selection_60.sh pack
```

若第14轮两种权重确实相同，实际应完成2/2，并显示`joint→align`关联；若不同且合法则为4/4。不要把“四个选模标签结果”计为四次真实训练。

包名为`projection_only_v1_v2_pretrain_selection_60_v1_results.tar.gz`，包含新运行CSV、配置/日志/来源/实际划分/选模记录、原control预训练和下游的封存元数据与CSV、实际张量去重证明和汇总，不含`.pth`大权重。目标存在则拒绝覆盖，可用`--output 新文件名.tar.gz`。

`check-configs`只展示四个请求配置，实际去重在读取权重后决定。`preflight --continue`只预检；`run --continue`仅跳过已完成且核验通过的结果。`--dataset agiqa3k`或`--dataset aigciqa2023`可单独处理。未完成目录保留并报错，目前不提供本协议的断点恢复，不自动重跑或覆盖。
