# PI / AG / AT：三组60轮消融

版本：`projection_only_v1_v2_relation_modules_60_v1`。用户要求在GPU1运行三次独立预训练，再进行对应下游。Cloud只做合成CPU验证。

参照为已实现的`projection_only_v1_v2_main_region_60_v1/control`，不是19轮或额外warmup实验。这里只删除指定模块，不同时更改主预训练局部一致性结构或叠加新的梯度隔离目标。

| 组别 | 删除模块 | 保留模块 |
| --- | --- | --- |
| `no_pi` | PI：`shared_image_projector` | PT、AG、AT、AP等其他模块 |
| `no_ag` | AG：`align_global_adapter` | PI、PT、AT、AP等其他模块 |
| `no_ag_at` | AG与AT：`align_global_adapter`、`align_text_adapter` | PI、PT、AP等其他模块 |

每组预训练和下游都采用同一删除方式。删除通过无参数Identity实现，不执行被删除MLP，不保留其权重、BN、Dropout或优化器状态。保留删除操作以外已有的归一化，因此no_pi为`g→L2归一化→AG`，PT仍保留原MLP。`shared_simsiam_projection=true`继续作为共享关系路由标志，不能据此认定PI仍有参数；实际模块、参数与检查点签名明确记录其删除。

PI是共享模块，删除覆盖其所有调用：I–I、图像—文本关系和下游全局一致性支路。AG的删除也覆盖全局图文路径和原局部区域SimSiam中的AG调用。AT不是CLIP文本编码器，也不是PT。AP保持原设置，不因去掉AG而一起删除。

质量路径继续使用g和原独立P₀、QA/QL、六维legacy NSS及原质量评分头，不改为经PI的质量路径。相同已知权重下，删除这些关系模块不改变质量eval前向；联合训练后的质量成绩可能改变，因为关系损失会影响共享主干。删除Dropout/BN等计算会改变训练随机过程，不承诺逐位复现。

为便于对照，先按控制组初始化顺序构造模块，再将指定模块替换为Identity，从而保持其余初始权重和后续Predictor初始化的种子一致。被删除模块不进入保存状态或优化器。其余参数保持原LR分组；PI删除后PT仍为共享投影组，下游初始1e-4，全局投影仍为fusion组、初始1e-5。删除AG/AT不改变其他参数学习率，空参数组自然消失。

## 训练和来源

每组从原始CLIP ViT-L/14、ResNet50.a1_in1k开始，不读取项目旧预训练或下游权重，不resume旧实验。主预训练`epochs=fixed_training_epochs=60`，60轮余弦调度，不早停，每轮1976批，共118560批；按最大`val_component_anchor_SROCC`选模，必须完整完成60轮才允许迁移。

下游为AGIQA-3K与AIGCIQA2023，各60轮。与60轮control一致，下游保留现有CLIP区域—词元局部一致性路径，其两个投影显式随机初始化；本组主预训练不新增region路径，不迁移任何warm投影。主要按验证质量SROCC选模，joint mean为另列诊断，不用测试集选模。seed与split_seed均42，5个上下文、g→关系支路、原负样本/质量文本CE关闭设置、Component Anchors/Ordinal、损失系数、官方train/val/test划分和初始学习率保持参照设置。

每组只能加载本组主预训练完整训练后选出的`best_component_anchor_pretrain.pth`。新签名严格区分三种删除方式；完整control、错误消融或旧检查点不得混载。剩余PI/PT、AG/AT、QA/QL、NSS、编码器/投影、上下文按原表示迁移规则完整恢复；所有应删除权重必须缺席，不能静默忽略。评分头仍按原协议重新初始化，SimSiam Predictor不作为下游表示模块迁移。

保存预训练和下游实际模块删除记录，核验来源SHA、选模、数据成员、学习率调度、实际批次与AMP更新计数。输出目录和版本独立，原结果保留。相同轮数/批数不等于相同参数量、FLOPs或耗时；结果按各自版本报告。与已存在的60轮control比较，不额外创建第四个预训练。

## GPU1服务器命令

在仓库执行一次：

```bash
git pull --ff-only origin work
bash scripts/launch_relation_modules_60_background.sh
```

后台先依次完成`no_pi→no_ag→no_ag_at`三个预训练，再依次完成每组的3K与2023下游，共三个预训练、六个下游。全部在GPU1串行，允许原GPU0队列独立运行；不停止或迁移其他进程。nohup/setsid抵抗VS Code断开，独立flock拒绝本版本重复启动。

查看完成状态：

```bash
bash scripts/run_relation_modules_60.sh status
```

完整通过应为9/9。全部完成后打包：

```bash
bash scripts/run_relation_modules_60.sh pack
```

得到`projection_only_v1_v2_relation_modules_60_v1_results.tar.gz`，包含CSV、配置、日志、预算、模块记录、来源/选模/划分指纹，不含大权重。拒绝覆盖已存在的包，可用`--output 新文件名.tar.gz`。

按阶段执行（不要与后台全流程重复启动）：

```bash
bash scripts/run_relation_modules_60.sh run --stage pretrain --continue
bash scripts/run_relation_modules_60.sh run --stage downstream --continue
```

`--arm no_pi`、`--arm no_ag`、`--arm no_ag_at`可只处理指定组。`check-configs`打印计划而不训练；`preflight --continue`只预检。`--continue`仅跳过完成且核验通过的结果，未完成目录会保留并报错，目前没有本协议断点恢复入口。
