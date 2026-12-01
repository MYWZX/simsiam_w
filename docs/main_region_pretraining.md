# 原主预训练内训练区域—词元投影

版本：`projection_only_v1_v2_main_region_v1`。旧配置和旧检查点行为保持默认；这不是以前的额外20轮 warm 实验。

## 对照设计

| 组别 | 主预训练 | 下游区域/词元投影初始化 | 下游 |
| --- | --- | --- | --- |
| control | 原联合目标和原局部路径 | 显式随机初始化 | 3K、2023，各60轮 |
| region | 同一联合训练，Clean View 的局部一致性评分改为区域—词元路径 | 完整继承这次主预训练的两个投影 | 3K、2023，各60轮 |

两组都从原始 OpenAI CLIP ViT-L/14 和 ResNet50.a1_in1k 初始化，不加载项目旧预训练、旧下游或 warm 权重。两个新投影仍为无偏置 Linear：视觉 `1024→256`，文本 `768→256`。区域—词元匹配使用固定温度0.1、lexical BPE mask、token mean pooling，与下游完全同路；没有新增 attention 模块、negative 或排序标签。

新投影在原联合主预训练的 Clean View `s_align` 路径里，通过已有人工一致性回归、排序和 soft-SROCC 目标学习；各损失系数不增加。全局一致性支路和门控保留。为避免顺带更改自监督目标，原 P₀/AP/WI/WT 局部标签关系以及四个全局 SimSiam 关系独立保留；原局部模块只在预训练需要这些关系时执行，下游区域路径不执行它们。

保留 projection_only_v1、5个可训练上下文、g→PI、独立P₀、QA/QL、原六维legacy NSS、Component Anchors/Ordinal、原辅助目标与PCGrad。此实验不修改NSS、不使用warmup、不合并train/val。3K/2023的seed与split_seed均为42；1K没有一致性标签，本轮不重跑。

## 预算与公平比较

原始预训练CSV实际记录19轮、每轮1976批，共37544批；配置上限50轮，最优Component Anchor模型在第4轮，实际第19轮早停。两组新主预训练都固定19轮，禁用提前停止，继续使用原50轮余弦调度而非重设为19轮调度。预训练按`val_component_anchor_SROCC`最大选模，下游主要报告按`val_quality_SROCC`选出的质量及一致性结果；joint arithmetic mean结果为单独的次要诊断。

运行前核对原预算CSV SHA256、原配置快照SHA256、RichHF官方实际成员与标签CSV指纹。原CSV/快照只用于预算及划分证据，绝不作为模型初始化。新control和region都重新跑，不能把历史成绩改名为本版本成绩。相同批数不等于相同FLOPs/耗时；新增CLIP词元路径有计算开销，AMP跳过的更新数也可能不同，均保留记录。不可承诺训练逐位复现。

## 迁移和学习率

`model.region_projection_transfer: main_pretrain_region_v1`为显式开关。对应的主预训练表示检查点包含版本签名和两个投影。下游必须使用同一组已完成预训练按验证集选出的`best_component_anchor_pretrain.pth`，并核对来源、SHA256、签名、两个投影所有键/形状/dtype/有限性及逐张量相等。缺失、错版本、旧源或静默随机回退均拒绝。

原表示迁移规则继续完整加载CLIP/ResNet、全局/局部投影、PI/PT、QA/QL、NSS、上下文及相关表示参数。RichHF评分头和SimSiam Predictor不进入紧凑表示检查点，下游评分头仍按原规则重置。初始化元数据明确区分`new_random`和`inherited_main_pretraining`，保存投影指纹。

新投影主预训练归入`align_patch`，初始4e-5；下游归入`align`，初始1e-4。全局投影仍属于`fusion`组，两阶段均初始1e-5；下游PI/PT仍为1e-4。其他原参数分组、调度和系数保持原规则。预训练为保留旧局部关系而仍训练的AP/WI/WT，下游仍按原区域模式冻结未使用的部分。

## 服务器命令

在服务器仓库执行；脚本始终设为GPU0，CPU环境拒绝训练。Cloud只做合成测试。

```bash
git pull --ff-only origin work
bash scripts/launch_main_region_background.sh
```

一个后台队列依次完成control预训练→control 3K→control 2023→region预训练→region 3K→region 2023。使用nohup/setsid抵抗VS Code终端断开，flock拒绝本版本重复启动；不管理或停止其他实验/其他用户进程，GPU0应由你预先留空。预检会先核对缓存、预算、数据和已有输出。

也可以按阶段执行，不要同时启动多个命令：

```bash
# 只做两个主预训练
bash scripts/run_main_region_pretraining.sh run --stage pretrain --continue
# 两个主预训练完成后，依次运行四个下游
bash scripts/run_main_region_pretraining.sh run --stage downstream --continue
```

`--arm control`或`--arm region`可仅运行指定组。`--continue`只跳过已经完成且重新核验通过的结果。发现未完成目录时停止并保留，不自动重训、删除、伪造完成标记或覆盖检查点；目前未实现本协议的断点恢复入口，系统重启导致进程消失时需先检查并保留中断记录。单纯VS Code断开不应重复启动。

```bash
bash scripts/run_main_region_pretraining.sh status
bash scripts/run_main_region_pretraining.sh pack
```

全部通过应显示6/6，打包生成`projection_only_v1_v2_main_region_v1_results.tar.gz`。包含CSV、配置、运行/来源/初始化元数据、预算、划分证据、日志、投影和选模权重指纹；不包含`.pth`大权重。大权重必须留在服务器以备后续推理核查。目标包已存在时拒绝覆盖；可用`--output 新文件名.tar.gz`。

`check-configs`无需CUDA即可查看完整计划，`preflight --continue`核查准备情况而不训练。原CLIP离线缓存要求与历史同源SHA256 `9ce2e8a8...cd207e`，ResNet严格使用timm原tag离线缓存并记录其文件SHA；缺缓存会报错，不改用项目权重或随机backbone。
