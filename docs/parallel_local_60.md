# 同预算并行局部投影：隔离辅助梯度

版本：`projection_only_v1_v2_parallel_local_60_v1`。本组与完整60轮control比较；保留原主预训练MOS评分和全部既有关系目标，只新增一条独立优化的局部辅助支路。Cloud仅做CPU合成测试，不启动真实训练。

## 原路径与辅助路径

原主路径保持：g→PI→AG的全局一致性、原P₀/AP局部一致性、QA/QL/NSS质量、Component Anchors/Ordinal、四个全局SimSiam关系与RichHF已有局部关系。保持5个上下文、负样本/质量文本CE关闭等原设置。主训练的`loss`、PCGrad、优化器、梯度裁剪、AMP scaler和验证选模仍只处理原模型。

在同一次Clean View视觉编码时额外取CLIP区域token（不再做第二次视觉编码）；额外提取Prompt token特征时使用no_grad、关闭AMP权重缓存并隔离随机数。图像区域和文本token均detach后进入：

```
detached CLIP regions → 新图像Linear投影 ┐
                                      ├→ tau=.1区域—词元匹配 → token mean → 临时局部评分头 → 人工一致性监督
detached CLIP tokens  → 新文本Linear投影 ┘
```

两个投影为无偏置`1024→256`和`768→256`，与下游区域路径一致，使用lexical BPE mask。临时评分头是原局部评分头结构和初始值的**独立深拷贝**，没有与主头共享参数/BN缓冲；它也会训练，但绝不迁移。

辅助目标沿用原人工一致性目标的MSE、rank、soft-SROCC及其系数（0.2/0.1/0.02）、margin和tau，标签来自原Clean View align_score。不新增负样本、文本CE或人为编辑标签，不把辅助目标塞入主损失。

辅助Runtime是普通Python对象，内部模块不注册为主模型子模块。因此主`model.parameters()`、主优化器和PCGrad不包含辅助参数，主梯度裁剪也不会因辅助梯度范数变大而被缩放。先完成原主更新，再完成独立辅助更新；辅助有自己的AdamW、scaler、裁剪和60轮余弦调度。辅助更新过程使用torch RNG fork，避免Dropout额外消耗主随机数序列。

辅助投影初始LR=4e-5、临时头LR=1e-4，取自原预训练align_patch/iqa_head分组；weight decay=.001、grad_clip=1，其他主参数LR不变。主投影仍初始1e-5；下游PI/PT仍1e-4。

## 预算、选择和迁移

全新原始CLIP/ResNet初始化，主预训练完整60轮、每轮1976批，官方train/val/test不合并，无额外warmup、不加载项目旧权重或resume。辅助在相同训练批次内更新，不额外扫一轮数据。主、辅处理批数和实际AMP成功更新/跳过数分别记录。每轮记录辅助MSE/rank/SROCC/总损失、学习率及辅助优化步骤耗时；该耗时不包括额外文本token提取，完整运行时间可从CSV/日志查看。相同轮数不等于相同FLOPs或耗时，本组有额外计算开销。

仍按主路径`val_component_anchor_SROCC`最大选模。保存的紧凑检查点同时包含**同一选中轮次**的原表示和两个辅助投影，不能把早期主模型与第60轮或其他实验投影混在一起。完整训练结束后才允许下游。若最优主模型在较早轮，迁移的局部投影也来自该轮；不宣称其已学习满60轮。辅助验证/测试成绩不参与选择。

紧凑表示仅加入两个投影和新模式签名，临时头不保存为可迁移参数。完整last/best预训练断点另存辅助模块、优化器、scheduler、scaler及更新计数，供核查；本协议暂不提供恢复训练入口，不能直接套用旧resume命令。

下游AGIQA-3K与AIGCIQA2023各60轮，seed与split_seed均42。继承所选同轮的原表示及两个局部投影，下游头按原规则重置，明确标记`inherited_parallel_pretraining`并核对逐张量相等及SHA。错模式、缺投影、错shape/dtype、非有限参数或来源不完整均拒载。不混用旧joint-region/warmup/消融来源。

同输入、同已知权重的CPU合成测试验证：原主前向、梯度更新、BN缓冲和RNG均保持一致；单独辅助反传不改变原梯度或状态。真实GPU中的AMP/算子调度可能有数值非确定性，因此结果仍标为独立代码版本，不承诺训练逐位复现。

## GPU1服务器命令

```bash
git pull --ff-only origin work
bash scripts/launch_parallel_local_60_background.sh
```

一个GPU1后台队列依次执行：本组主预训练60轮→3K下游60轮→2023下游60轮。使用nohup/setsid，共用GPU1关系实验锁以拒绝重复启动；不操作GPU0或其他进程。新目录包含完整版本名，旧结果保留。

查看完成状态及全部完成后打包：

```bash
bash scripts/run_parallel_local_60.sh status
bash scripts/run_parallel_local_60.sh pack
```

完整通过应为3/3。包名为`projection_only_v1_v2_parallel_local_60_v1_results.tar.gz`，包含CSV、配置、主/辅预算和来源、初始化隔离记录、数据划分、日志、选中投影指纹；不包含大权重。目标存在时拒绝覆盖，可用`--output 新文件名.tar.gz`。

也可用`run --stage pretrain --continue`只预训练，随后`run --stage downstream --continue`只运行下游。`check-configs`不训练，`preflight --continue`只预检；`--continue`仅跳过完整且核验通过的实验。未完成目录会保留并报错，不自动删除、重训或覆盖。
