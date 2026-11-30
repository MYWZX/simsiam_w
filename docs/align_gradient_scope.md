# 配对辅助梯度范围与匹配局部热身：独立新对照

版本`projection_only_v1_v2_align_gradient_scope_v1`。只实现服务器运行脚本，云端CPU不启动真实训练。
保留历史最好基线、双项rank、仅局部rank及全部结果；所有新run_id/目录独立。

## 三组方案，共7次运行

| 下游组 | 配对辅助项 | 辅助梯度允许到达 | 直接对照 | 新运行 |
|---|---|---|---|---|
| head | 0.01×局部hinge，margin 0.02 | 仅align_patch_head | 已完成的仅局部rank | 两数据集各60轮 |
| local | 同上 | align_region_word + align_patch_head | 已完成的仅局部rank | 两数据集各60轮 |
| warm | 关闭配对辅助项 | 原MOS可训练路径 | 已有τ=0.1 semantic_capture | 局部热身后，两数据集各60轮 |

第三组另有**一次RichHF官方train/val分开的20轮局部预训练热身**。总计6次下游+1次热身。
不是从原始CLIP重新训练整个预训练框架，也不是下游60轮之后继续20轮。
热身有额外数据和计算成本，不能宣称与无热身组总预算相同。

head/local仍按原MOS目标、原可训练/冻结设置及优化器分组训练。原冻结CLIP文本权重继续冻结。
只有额外配对前向暂时限制参数梯度；
结束后完整恢复requires_grad及模块模式，不冻结主训练的CLIP、QA/QL或全局一致性模块。
缓存视觉特征只在这次辅助前向detach，主前向图保持；文本上游和未选参数在辅助图中不建参数梯度边。
辅助前向保持原AMP精度并禁用其权重缓存，避免复用主前向中带梯度边的半精度权重。
BN/Dropout沿用原辅助eval策略，不额外进行视觉/Quality前向；异常时同样恢复所有状态。
主MOS梯度保持原路径。新模式仍需实际实验，不承诺训练逐位复现。
这里隔离的是辅助loss的直接梯度路径；主MOS仍更新共享模型，原全局梯度裁剪也保持，
因此不保证最终全局/Quality参数更新或分数与旧组完全相同。

## 为什么加匹配热身

旧protected_local warmup未配置当前固定温度0.1及lexical-token筛选，因此本轮不重用其投影作为匹配对照。
新热身沿用既有局部预训练流程，但区域—词元计算配置与当前下游精确一致：
cosine匹配、空间温度0.1、mean coverage、同一lexical_mask、5个继承上下文。
从原最好基线预训练SHA `fa702194827ea2023375cef8dfec6014e9dd91fd80207a00ecebbb7ae6e34686` 初始化，
冻结所有继承模块（包括CLIP、ResNet、上下文、QA/QL、PI/PT、全局/质量头及其运行统计），
仅训练两个区域/文本投影和RichHF局部评分头；只使用clean view人工一致性MOS，
沿用原MSE/rank/Soft-SROCC权重与局部LR=1e-4、WD=.002，不构造新的伪负样本。

保持RichHF原始官方train/val/test成员分离。20轮最大val局部Alignment SROCC选模，不训练val，不评估test。
记录真实批数、成功更新、AMP跳过、标签CSV指纹、冻结前后参数/缓冲区摘要；缺失或非有限时拒绝完成。
原始CLIP文本缓存的实际文件SHA也绑定到热身来源，在训练前后及迁移时再次核对，不能悄悄改用另一缓存来源。

下游仍从同一原预训练FA权重全新开始，然后**只显式覆盖两个新投影**。
RichHF评分头及任何其他参数不迁移；下游原评分头保留相同seed42初始化。
元数据分别记录覆盖前的共同随机投影与覆盖后的实际投影SHA，并验证所有非投影参数未被更改。
旧温度/旧模式/不完整热身、错误来源、不同SHA、缺参数/形状或dtype不匹配都拒绝迁移。
完整下游快照加载不会重新覆盖投影；初始化迁移只用于fresh representation阶段。

## 共同协议

projection_only_v1，无跨注意力z；原legacy六维NSS、QA/QL、5个上下文、PI/PT、MOS损失不变。
下游train_seed=42、split_seed=42、原train/val/test分开，60轮cosine；不跑无一致性标签的1K。
shared_projection_mult=1，PI/PT初始1e-4、全局投影初始1e-5，其余分组和LR保持。
head/local只复用上次封存TRAIN配对，不重标注或扩充，不使用VAL编辑监督。
主选模仍是val_quality_SROCC，同轨迹保留joint验证平均选模，不能根据测试择优更换主协议。
head/local相对旧local_rank只改变辅助梯度路由；warm相对τ=0.1对照只增加已声明的投影热身来源。
验证旧对照实际权重、配置、来源、配对、分组/数量/学习率、实际成员及随机投影初始化。
task_gradient_probe仍未启用，不伪造任务梯度测量；路由声明和合成梯度测试不冒充服务器实测冲突。

## GPU0单卡顺序运行

20轮沿用已有局部热身预算，并非理论上必须。本组会增加RichHF数据暴露和计算，
只能研究额外局部预训练是否有效，不能与head/local称为同总预算公平比较。
head/local沿用已有共同预训练和相同60轮下游，适合本轮主对照。
若需判断热身目标本身的优势，还应给控制组相同20轮RichHF数据/更新预算；本轮未实现该预算控制，不能作该因果结论。

所有新阶段在GPU0依次运行（包含额外局部热身）：

```bash
git pull --ff-only origin work && \
CUDA_VISIBLE_DEVICES=0 bash scripts/launch_align_gradient_scope_background.sh all
```

顺序：RichHF局部热身20轮 → head两数据集 → local两数据集 → warm两数据集。
同一队列只同时运行一个trainer，子进程继承GPU0设置，后台日志路径自动打印。
若本轮只做同预算主对照，将all换为direct，运行4次下游，不启动局部预训练。
该选择对应的状态/打包命令为：

```bash
bash scripts/run_align_gradient_scope.sh status --queue direct
bash scripts/run_align_gradient_scope.sh pack --queue direct
```

只要求head/local四项完成，输出`projection_only_v1_v2_align_gradient_scope_v1_direct_results.tar.gz`，
不依赖或包含热身，协议记录额外预训练轮数为0。默认status/pack仍对应all的7项。
已有进程不能靠更改CUDA_VISIBLE_DEVICES迁移；若此前两卡队列已启动，先核查并停妥原队列，避免重复启动。

## 两卡入口仍保留，当前请求不使用

```bash
git pull --ff-only origin work
CUDA_VISIBLE_DEVICES=0 bash scripts/launch_align_gradient_scope_background.sh direct
CUDA_VISIBLE_DEVICES=1 bash scripts/launch_align_gradient_scope_background.sh warm-chain
```

GPU0：head两数据集 → local两数据集，共4次下游。
GPU1：新RichHF热身20轮 → warm两数据集，共3次运行。
两队列无相互等待依赖，不重跑Foundation或旧对照。启动器先做只读preflight，再nohup并打印PID/监控日志。
未完成热身的精确SHA和投影检查会明确推迟到热身完成之后、下游启动之前，不伪造完成标记或占位来源。
已有目录完整核验后才由--continue跳过；半成品拒绝覆盖，不删除，不从未保存状态自动resume。
VS Code断开不影响nohup，服务器关机仍会中断。

只看配置，不读权重、不查数据、不训练：

```bash
bash scripts/run_align_gradient_scope.sh check-configs
```

支持单独动作head/local/warmup/warm，及--dataset agiqa3k|aigciqa2023限制下游。
默认配对根为run_logs/semantic_train_pairs_ai_review_v1，模型对照清单为run_logs/semantic_capture_plan_v1/models.json。
配置模板中未完成来源的SHA保留null；不能直接用null模板训练，必须经runner核验填入。

## 状态与打包

```bash
bash scripts/run_align_gradient_scope.sh status
```

7项均complete and verified后：

```bash
bash scripts/run_align_gradient_scope.sh pack
```

输出`projection_only_v1_v2_align_gradient_scope_v1_results.tar.gz`，包含新CSV、配置、日志、元数据、
配对/划分及来源指纹、旧对照CSV、热身选模/冻结/预算记录和gradient_scope_protocol.json。
不包含模型权重或原始图片；私有复核文件仅在服务器/结果包保留，不提交GitHub。
现有包拒绝覆盖，--output可以另存新包名。
先在同一选模规则下评估MOS指标，再做配对诊断；不据此提前替换最好基线。
