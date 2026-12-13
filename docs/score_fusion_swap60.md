# GLQA与GLA最终分数融合方式的两个独立实验

| 组 | 改动 | 保持 | GPU |
|---|---|---|---:|
| quality_dynamic | GLQA从共享可学习β改为样本动态MLP Gate | 原GLA动态Gate | 0 |
| align_scalar | GLA从动态MLP Gate改为共享可学习β_A | 原GLQA标量β_Q | 1 |

不是同时交换两条分支。每组从原始CLIP/ResNet开始主预训练60轮，再分别3K和2023各60轮；共6阶段，两卡各串行3阶段。不跑1K、不加载旧项目权重、不resume、不追加热身、不合并train/val/test。

## 确切计算

quality_dynamic的输入是[全局质量Head实际接收的特征h_QG,局部质量Head接收的归一化特征q_L,s_QG,s_QL]，维度256+256+1+1=514。Gate结构与原GLA相同：Linear(514,256)→GELU→Dropout(0.2)→Linear(256,1)→sigmoid，得到样本独立的全局权重γ_Q，再计算S_Q=γ_Q*s_QG+(1−γ_Q)*s_QL。使用质量分支自己的两种表示，不引入Prompt，保持质量分支纯视觉。这个输入定义与GLA的[g_A,t_A,s_AG,s_AL]在任务语义上不同；共享的是动态融合方法及MLP结构，参数独立。新质量Gate复制原GLA Gate的初始值到独立参数，不共享权重，不消耗额外初始化RNG；原quality_mix_logit冻结且不进入优化器。不会使用旧的quality_sample_gate小网络（它是512→32→1且有额外标量偏置，方法不同）。

align_scalar删除GLA动态Gate，新增一个独立标量logit b_A，β_A=sigmoid(b_A)，S_A=(1−β_A)*s_AG+β_A*s_AL。初始化b_A=0，即β_A=0.5，但训练中更新，绝不是固定50%。同一模型对所有样本用同一β_A。诊断align_gate仍表示全局权重1−β_A。GLQA原β_Q不变，β_A与β_Q不共享。两个分支的评分头、局部池化、差值拼接、质量特征混合系数ρ/OAS等均不修改；β_A/β_Q是分数融合权重，ρ是OAS特征融合权重，三者独立。

预训练仍有四组SimSiam、Clean View人工质量/一致性回归排序监督、双质量残差、NSS、Component Anchors/Ordinal。只改变指定分支最终分数融合。动态质量Gate可能改变训练dropout随机数消耗；不承诺训练逐位复现。CPU验证要求其他模块初始权重和初始化RNG不变。

## 来源与迁移

model.score_fusion_swap显式记录version及variant，新增score_fusion_swap_signature随compact表示检查点保存。旧来源、跨模式、错选模元数据拒绝。仍完整继承原表示参数（包括全局投影、局部投影、PI/PT、QA/QL、AG/AP/AT、NSS等），匹配投影、评分头及分数融合参数在下游重置，不把预训练Gate或β混入下游。旧配置默认行为保持。

优化器按任务原语义：动态质量Gate预训练属于iqa_heads组1e-4，下游quality组1e-4；新增β_A预训练沿用原align_gate组1e-5，下游align组1e-4。全局投影继续1e-5；其他现有参数分组、初始LR、weight decay、60轮余弦调度均不变。无效的原β_Q或GLA Gate不会留在优化器内。

固定seed/split_seed42，projection_only_v1、5上下文词元、原legacy六维NSS，negative/质量文本CE关闭。原官方RichHF划分1976批/轮，60轮固定预算，max val_component_anchor_SROCC选预训练来源；下游基于configs/current_tuning_reference原路径，3K质量SROCC权重0.02、2023为0.04，其余不额外调参。下游仍按max val_quality_SROCC选同一轮并报告两个任务SROCC/PLCC。

每个阶段记录实际融合版本、参数形状/SHA、初始化/重置策略；预训练逐轮检查每批Clean View调用，后续逐轮核验模式。原历史最好基线实际预训练19轮，不能把本次60轮来源称为同预算消融；本轮未额外启动第三组原模式60轮对照。两新组相对旧结果包含预训练预算差异，结论需单独报告。

## 服务器运行

先同步一次：

```bash
git pull --ff-only origin work
```

终端1：实验1在GPU0，自动预训练→3K→2023。

```bash
bash scripts/launch_score_fusion_swap60_background.sh quality_dynamic
```

终端2：实验2在GPU1，自动预训练→3K→2023。

```bash
bash scripts/launch_score_fusion_swap60_background.sh align_scalar
```

nohup+setsid支持VSCode断开，机器重启会中断。GPU0复用此前GLA输入实验锁，GPU1复用既有预训练/调参队列锁；占用时拒绝启动，不杀进程，不管理未使用这些锁的其他程序。已有结果不覆盖；--continue仅核验后跳过完整阶段，部分目录保留并报错，不自动恢复。

状态与打包：

```bash
bash scripts/run_score_fusion_swap60.sh status
bash scripts/run_score_fusion_swap60.sh pack
```

全部应显示Verified: 6 / 6。生成projection_only_v1_v2_score_fusion_swap60_v1_results.tar.gz，含6阶段CSV、配置快照、日志、元数据、来源/完成/划分记录和协议，不含权重；同名包拒绝覆盖。单组可用status --arm quality_dynamic或pack --arm align_scalar（各3阶段、独立文件名）。仅预训练或下游可用run --arm 对应组 --stage pretrain/downstream --continue，分别固定GPU0/1，拒绝将两组都在一张卡启动。只查配置：

```bash
bash scripts/run_score_fusion_swap60.sh check-configs
```

原CLIP/ResNet离线缓存和官方数据必须齐全，启动前核验，不切换权重来源。历史预算文件只读。云端CPU拒绝真实训练。

## 云端验证

215项相关测试通过：145项一致性回归及70项下游/投影/主预训练/关系模块/GLA预训练/新融合测试，包含11项本轮专项。覆盖独立单因素配置、其他初始化参数及RNG不变、动态质量Gate公式和实际Head输入、质量不依赖Prompt、β_A共享且可训练、原另一条分支输出和四组关系不变、真实CPU合成预训练/下游优化、参数分组/LR、完整表示迁移和融合参数重置、跨模式拒绝、真实选中预训练检查点与60轮调用记录审计、4次模拟下游产物核验、六阶段无权重打包、CPU/部分目录保护。实际执行Shell配合伪解释器验证GPU0/1映射，不启动真实训练。Python编译、shell语法、六组配置和diff检查通过。云端未真实训练。
