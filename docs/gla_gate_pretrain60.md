# GLA两种Gate模式：主预训练与下游匹配

原始GLA已经在RichHF三视图预训练的Clean View上计算全局/局部一致性评分；本轮把新增两种Gate输入扩展到主预训练，不宣称首次引入GLA。

| 组 | 预训练和下游的Gate输入 | 维度 |
|---|---|---:|
| local | g_A,p_A,t_A,s_G,s_L | 770 |
| scores | s_G,s_L | 2 |

每组从原始CLIP/ResNet初始化，RichHF主预训练60轮，再分别3K、2023各60轮，共6阶段，GPU1串行。GLA沿用P0/AP独立局部路径，无跨注意力或z。四组SimSiam、双质量残差、NSS、Component Anchors/Ordinal及人工标签监督仍按原基线。没有热身、没有旧项目检查点初始化或resume、没有train/val合并，不跑1K。

模式配置：model.align_gate.input_mode及pretrain_protocol=projection_only_v1_v2_gla_gate_pretrain60_v1。新签名gla_gate_pretraining_signature随表示检查点保存；旧来源、跨模式签名、错误来源配置/选模元数据均拒绝，不允许将GPU0下游-only结果冒充本次预训练来源。已有GPU0下游-only配置默认行为保留，仍可加载原预训练来源。

## 迁移策略

保持原representation策略：完整继承CLIP/ResNet、全局/局部表示投影、PI/PT、AG/AP/AT、QA/QL/NSS等原表示参数。局部匹配投影align_patch_img_proj/align_patch_txt_proj、评分头及Gate都在下游重新初始化；Gate模式相同不代表Gate权重继承。这是匹配模式预训练的表示迁移实验，不是完整GLA参数迁移实验。临时/评分参数不会混入compact表示检查点。两组保持初始化/优化器分组语义，改变Gate首层不影响其他初始参数和RNG。

预训练保留原官方train/val/test，1976批/轮，60轮固定预算和T_max=60，max val_component_anchor_SROCC选模；学习率和目标权重均从原projection_only_v1基线恢复，不额外调参。每轮记录GLA在训练Clean View中的调用次数、实际输入维度和模式；必须每批调用，不能只记录配置而不执行。

下游沿用 configs/current_tuning_reference 原评分路径，不启用region-word/固定温度/evidence等其他实验。3K质量SROCC权重0.02，2023为0.04，其他恢复原基线；seed/split_seed42、60轮、max val_quality_SROCC选模，同轮报告Quality/Alignment SROCC/PLCC。下游只加载本组已完成并核验的selected预训练来源，核验SHA256、同模式配置及签名，不用最低loss选模。

## GPU1运行

```bash
git pull --ff-only origin work && bash scripts/launch_gla_gate_pretrain60_background.sh
```

顺序为local预训练→local 3K→local 2023→scores预训练→scores 3K→scores 2023。后台nohup+setsid支持VSCode断开；机器重启会中断。与GPU1既有调参队列共享锁，正在跑其他该类GPU1队列时拒绝启动；不操作GPU0队列、不杀其他进程。

状态和完整打包：

```bash
bash scripts/run_gla_gate_pretrain60.sh status
bash scripts/run_gla_gate_pretrain60.sh pack
```

状态应为Verified: 6 / 6。结果包 projection_only_v1_v2_gla_gate_pretrain60_v1_results.tar.gz 包含6阶段CSV、配置快照、日志、初始化/来源/完成/划分指纹和协议，不含大模型权重；同名包拒绝覆盖。已有输出不覆盖，--continue只核验后跳过完整结果，部分目录保留并报错，不自动恢复。

只执行两组预训练（不自动下游）或只执行已完成来源对应下游：

```bash
bash scripts/run_gla_gate_pretrain60.sh run --stage pretrain --continue
bash scripts/run_gla_gate_pretrain60.sh run --stage downstream --continue
```

只查配置，不加载权重或训练：

```bash
bash scripts/run_gla_gate_pretrain60.sh check-configs
```

首次预检要求原CLIP/ResNet离线缓存、官方数据、历史预算CSV/配置证据齐全；这些历史文件只读，不加载其项目权重。云端CPU拒绝真实训练。新实验独立报告；历史最好基线预训练实际19轮，不能与本次60轮来源直接称为同预算比较。此次没有额外重跑第三组原模式对照，因此两组之间可比较，相对旧基线的变化同时包含预训练预算变化，不能全部归因于Gate输入。GPU0两组下游-only结果继续独立保留。

## 云端验证

204项相关测试通过：145项一致性协议回归，以及59项下游/投影/主预训练/并行预训练/关系模块/新GLA预训练测试。其中7项本轮专项覆盖Clean View非零Gate梯度及真实CPU合成优化、四组关系与质量前向不变、同模式完整表示迁移且匹配投影/评分头/Gate保持重置、跨模式/旧来源拒绝、60轮配置与来源预算核验、实际选中检查点及调用计数审计、全部4次下游模拟产物核验、六阶段无权重打包与部分目录保护。预训练Gate沿用原align_gate组1e-5，下游Gate沿用align组1e-4；不额外调学习率。6份配置、Python编译、shell语法与diff检查通过。云端未真实训练。
