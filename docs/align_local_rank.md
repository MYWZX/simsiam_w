# 仅局部配对排序：删除最终分数的辅助排序项

后续独立的辅助梯度路由及匹配局部预训练对照见[梯度范围实验](align_gradient_scope.md)。

版本`projection_only_v1_v2_align_local_rank_v1`；训练损失版本`reviewed_train_local_rank_v1`。
只新增3K、2023各一条独立60轮下游轨迹，不重新预训练、不跑1K、不改原基线及历史rank结果。

## 唯一实验变量

旧版辅助目标：`0.02 × 0.5 × (L_pair_final + L_pair_local)`。
新版辅助目标：`0.01 × L_pair_local`。

只删除`0.01 × L_pair_final`，没有将局部项翻倍，也没有保留0.5再把局部项减半。
margin仍为0.02。旧配置`reviewed_train_rank_v1`及默认关闭路径行为保留。
新版本拒绝其他权重/margin或混用stats残差，不允许静默改变对照含义。

CSV的`semantic_pair_rank`在旧版是两项均值，新版是局部项本身，不能直接把两个raw值当相同目标比较。
`weighted_semantic_pair_rank`记录实际加入总损失的数值；版本和系数另写入元数据及包内协议。

最终`s_align`继续使用原有MOS回归、排序及SROCC目标，只移除它直接接受的额外反事实配对损失。
局部辅助损失仍沿原路径更新局部一致性模块及共享上游表示，因此仍可能间接影响最终分数和Quality。
没有新增冻结、detach、评分头或参数，没有宣称最终分数完全不受影响。
辅助前向沿用缓存图像特征、整图文本路径、原eval模式及BN/Dropout状态恢复，不重跑视觉/质量编码。

## 固定协议与来源

- 从原最好基线预训练`best_component_anchor_pretrain.pth`全新开始下游；SHA为`fa702194827ea2023375cef8dfec6014e9dd91fd80207a00ecebbb7ae6e34686`。不加载旧下游继续训练，不resume。
- projection_only_v1、5个上下文、原legacy六维NSS、QA/QL、PI/PT、固定匹配温度0.1、mean coverage及原MOS目标全部保持。
- seed=42、split_seed=42、原train/val/test划分；60轮、连续原cosine调度，无额外20轮、无合并train+val。
- shared_projection_mult=1、PI/PT初始1e-4、全局投影初始1e-5，其他组、参数数量及学习率保持原样。
- 仅使用上次已封存的TRAIN配对；不扩充、不重标注、不读取验证编辑或test图片参与训练监督。模型辅助复核不冒充人工金标准。
- 主协议仍按val_quality_SROCC选择；同一轨迹同时保留预声明joint验证平均SROCC选模。不得根据测试或诊断结果临时择优。

直接对照为已经完成的旧“双项rank”3K/2023，不重训它。启动前核验它的配置、完成状态、
实际选中权重SHA、训练配对指纹和成员；新配置必须仅有运行标识、损失版本及外层系数的预期变化。
旧rank的下游权重只用于核查/报告，不是新模型初始化来源。
完成核验要求新旧实际划分、随机区域投影初始化、优化器参数组/数量/学习率和TRAIN配对字节一致。

## 服务器运行

先同步，或只检查配置（不会查权重、下载或训练）：

```bash
git pull --ff-only origin work
bash scripts/run_align_local_rank.sh check-configs
```

默认使用`run_logs/semantic_train_pairs_ai_review_v1`；该根目录必须与旧rank启动时一致。
模板`configs/align_local_rank/*.yaml`保留空配对SHA用于审阅，实际运行由runner从原封存清单填入。
不要直接用空SHA模板训练，也不要重新seal或修改配对。

两张卡分别后台运行两个数据集，均只启动这次新实验：

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/launch_align_local_rank_background.sh --dataset agiqa3k
CUDA_VISIBLE_DEVICES=1 bash scripts/launch_align_local_rank_background.sh --dataset aigciqa2023
```

启动器先preflight，通过后才nohup，打印PID与日志监控命令；VS Code断开可继续。
若只用一张卡，省略dataset让两数据集顺序运行即可，不能同时重复启动同一数据集。
preflight核验固定来源、旧rank、配对、实际划分及原始CLIP文本本地缓存，不创建输出目录、不启动训练。
CPU云端拒绝真实训练。缓存缺失时停止，不换成随机文本编码器或其他预训练来源。

新目录：

`outputs/{agiqa3k|aigciqa2023}_projection_only_v1_v2_align_local_rank_v1_rank_train42_split42`。

已有完整结果必须核验后才能由`--continue`跳过；不完整目录拒绝覆盖，后台入口默认传`--continue`。
从完整检查点resume未包含在本轮授权内；中断时保留目录和CSV，先检查，不删除或假造完成标记。

## 状态与结果包

```bash
bash scripts/run_align_local_rank.sh status
```

两项均为`complete and verified`后打包：

```bash
bash scripts/run_align_local_rank.sh pack
```

生成`projection_only_v1_v2_align_local_rank_v1_results.tar.gz`。
包括新两次运行CSV、配置快照、元数据、日志、训练配对来源、选模SHA清单、旧双项rank对照CSV及来源记录；
不包含模型权重。`local_rank_protocol.json`单独说明被删除的项、保留系数、预算和对照指纹。
未启用任务梯度探针时继续如实报告not_enabled，不补造文件。
目标包已存在时拒绝覆盖，可用`--output 新文件.tar.gz`另存。

之后先按同一选模规则比较新旧MOS指标，再做配对诊断；不因少量验证编辑的正确率替换原基线。
