# 两组独立语义修复对照

已完成rank模型的TRAIN/VAL只读拟合与迁移检查见[排序诊断说明](semantic_rank_fit.md)。

只删除最终分数配对项、保留局部系数0.01的新独立对照见[仅局部排序](align_local_rank.md)；本页旧实验协议不变。

版本：`projection_only_v1_v2_align_semantic_repair_v1`。只做3K、2023下游，不新增预训练、不跑1K、不覆盖历史结果。

两组均以已诊断的 **CLIP区域—BPE分支、固定温度0.1、mean coverage** 为结构对照，从原最好基线预训练`fa702194827ea2023375cef8dfec6014e9dd91fd80207a00ecebbb7ae6e34686`重新开始下游。不会从semantic_capture下游检查点继续训练。既有NSS六维legacy、QA/QL、五个上下文词元、PI/PT等配置不变；`shared_projection_mult=1`、PI/PT初始1e-4、全局投影沿原fusion组初始1e-5，seed/split_seed均42。

每组每数据集60轮，同一轨迹保留Quality SROCC最大及质量/一致性算术均值最大两套选模记录，主结果仍为Quality选模；train/val/test保持独立。完整保存两套所选下游推理快照及其SHA，打包不含权重。采用现有`run_logs/semantic_capture_plan_v1/models.json`里的确切region_tau01模型作已完成结构对照，核验来源、真实划分、初始化和参数组；这些新结果不冒充历史最好基线。

## stats：只改局部评分接口

对所有实际有效BPE的真实检索匹配量统计：均值、归一化log-sum-exp soft-min（温度0.1）、最小值、最大值、方差，以及实际汇总视觉/文本向量余弦。不是只处理人工标出的改动词，推理不需要focus/标签/候选文件。

这里的六个量是图文匹配统计，不是NSS描述子`n`；NSS原六维及其注入、加权路径不变。

原局部MLP保持，局部logit改为`old_logit + 0.5*tanh(MLP(statistics))`。新增MLP为6→16→1，仅129参数；最后一层权重和偏置为零，初始贡献严格为零。初始化隔离CPU RNG，不改变其他层初值及后续随机数。新增参数进入现有align组，初始LR仍1e-4。这里固定新设计常数，不附带超参数扫描。

stats不启用新排序损失。质量前向不接收残差信号，相同权重下质量输出相同；训练中共享编码器的梯度可能改变最终质量，不能承诺训练质量不变或历史成绩逐位复现。完整预训练表示迁移仍按原逻辑执行，新残差参数被单独报告，不冒充来自旧检查点。

## rank：只增加已复核训练配对监督

rank没有新增评分网络或统计残差，原区域模型结构不变。使用同一图像的两个描述，以人工/模型辅助**看图复核**后的“原描述相对更符合”作为排序关系。自动词法替换只生成candidate，不产生负标签；原描述不必全对，但该相对关系必须可信。等价、待确认、排除项不作为排序监督。

新增固定损失：`0.02 * 0.5 * (mean relu(0.02-A_pos+A_neg) + mean relu(0.02-L_pos+L_neg))`，分别约束最终一致性A及局部一致性L。只加入alignment任务损失，原回归、MOS排序/Soft-SROCC等系数保持。不是负Prompt MOS=0回归。

每批匹配实际图像路径和原Prompt；同图多个已确认案例按case_id排序、按epoch确定性轮换，每张图每批最多一个。沿用原训练采样，不新增采样器、视图或优化器步。复用主前向同一增强图像的CLIP全局及patch特征，额外只计算正/负描述的一致性路径；临时关闭这次额外计算的Dropout及BN更新，保留autograd并精确恢复各子模块模式。不会再次运行CLIP/ResNet视觉或质量分支，不额外消耗随机数。

60轮/优化器步相同，rank有额外文本及一致性计算，**不是同FLOPs比较**。新loss仍可通过共享视觉特征影响共享编码器，不能保证训练后质量不变。模型辅助复核需如实记录来源，不等同独立人工金标准。

## 训练配对：候选→看图复核→封存

```bash
git pull --ff-only origin work
bash scripts/run_align_semantic_repair.sh check-configs

# 只读取各自train划分；默认取随机划分原顺序前128张，不读取val/test图像做标签。
bash scripts/run_align_semantic_repair.sh prepare-pairs --limit 128

# 生成两个小型独立初审包，可下载上传协助看图。图片是320px JPEG预览。
bash scripts/run_align_semantic_repair.sh pack-pairs --dataset agiqa3k \
  --output semantic_train_pairs_3k_review_v1.tar.gz
bash scripts/run_align_semantic_repair.sh pack-pairs --dataset aigciqa2023 \
  --output semantic_train_pairs_2023_review_v1.tar.gz
```

查看`run_logs/semantic_train_pairs_v1/<dataset>/review.html`，在同目录`pairs.json`编辑`review_status`、`reviewer`、`review_note`及真实的`review_provenance`。只确认清楚的相对关系，细节不清、数量原本错误、颜色不确定、替换引入语法混淆等应保留candidate或rejected。小样本只能作探索，建议复核足够多且有类别覆盖的训练配对，不根据验证结果挑负例。

封存不会补造标签：没有`confirmed_original_better`就拒绝。所有条目都必须属于实际train索引、图像身份及原Prompt一致，并匹配真实split摘要与图像SHA；val/test旧诊断文件即使有confirmed标签也被拒绝。

```bash
# 两个数据集均完成复核后
bash scripts/run_align_semantic_repair.sh seal-pairs
```

产生`reviewed_pairs.json`与`review_manifest.json`，配置自动绑定SHA。封存不覆盖；要另做一套标签用独立`--pairs-root`，并在后续所有命令中一致传入。训练会保存实际使用的封存JSON副本、元数据和覆盖率，并核对标签/图像未变。仅知道seed、声称已review或将split改成train不够，必须与真实成员及原图对应。

## 两张卡分别运行

stats不需要等待配对复核，可先启动。rank必须等封存完成。后台脚本先完成全部所选数据集的来源/划分/输出/标签核查，失败不启动；成功后脱离VSCode终端运行，每组依次跑3K→2023。

```bash
# GPU0：两次stats下游，无新loss
CUDA_VISIBLE_DEVICES=0 bash scripts/launch_align_semantic_repair_background.sh stats

# GPU1：仅在训练配对封存完成后，两次rank下游
CUDA_VISIBLE_DEVICES=1 bash scripts/launch_align_semantic_repair_background.sh rank
```

默认使用服务器`/home/sll/anaconda3/envs/WZX-AI/bin/python`，可通过`ABLATION_PYTHON`明确替换。纯计划检查不需要GPU或权重。真实运行需要CUDA，云CPU会拒绝启动训练。

```bash
# 状态及完成核验，不启动训练
bash scripts/run_align_semantic_repair.sh status

# 仅重试队列调度：跳过已核验完成项，拒绝覆盖/恢复不完整项
bash scripts/run_align_semantic_repair.sh run --variant stats --continue

# 全部四个下游完成后，打包CSV、配置、日志、来源、初始化、实际划分、标签及所选权重SHA；没有pth/pt/bin
bash scripts/run_align_semantic_repair.sh pack
```

可用`--variant stats`或`--variant rank`分别核验/打包；`--dataset agiqa3k`/`aigciqa2023`限制单个数据集。输出新run_id与新目录，不删除失败目录或旧实验。梯度探针不可用记录单独报告，不把其nonfinite状态当作训练失败，也不据此声称梯度冲突；损失、完成状态、来源和预算会独立检查。

新结果需同时报告质量和一致性SROCC/PLCC、两套选模及训练配对覆盖率，再决定是否替代旧基线。当前12个验证诊断案例不进入训练，不用来直接拟合新评分头。

## 打包时找不到task_gradient_probe.jsonl

本组继承的固定温度配置默认没有`train.task_gradient_probe`，所以训练不应生成这个文件；CSV中的`evidence_*`前向统计是另一类诊断，仍按原要求核查。旧核验器无条件读取任务梯度文件是脚本错误，不代表该次训练失败，也不需要因此重训。

修复后的核验器按原launch配置判断：未启用则明确报告`not_enabled`，不新建文件、不填零、不重建梯度，也不修改原配置或完成清单；若确实启用则仍要求真实、完整、格式正确的记录，nonfinite观测单独保留。完成清单已经声明存在却丢失的文件仍属完整性错误，不会放行。打包增加派生`task_gradient_audit.json`，仅写入压缩包，不改实验目录。

若旧错误在3K结束后中断队列，先核验状态；已完成项会跳过，仅启动尚未开始的2023。运行中的/不完整目录仍拒绝覆盖，不要删除已有结果或重新跑已完成3K。

```bash
git pull --ff-only origin work
bash scripts/run_align_semantic_repair.sh status --pairs-root run_logs/semantic_train_pairs_ai_review_v1

# 仅在2023显示pending、原队列已退出时接续；后台脚本自带--continue
CUDA_VISIBLE_DEVICES=0 bash scripts/launch_align_semantic_repair_background.sh stats
CUDA_VISIBLE_DEVICES=1 bash scripts/launch_align_semantic_repair_background.sh rank \
  --pairs-root run_logs/semantic_train_pairs_ai_review_v1

# 四项均complete后
bash scripts/run_align_semantic_repair.sh pack --pairs-root run_logs/semantic_train_pairs_ai_review_v1
```

### 在服务器本地应用复核数据

复核JSON仅通过用户对话交付并保存在服务器本地，不随代码上传到GitHub。将对话中的复核数据保存为`run_logs/semantic_train_visual_review_v1.json`，再运行下面的通用导入命令。

应用器检查源候选JSON与实际看过的JPEG预览集合指纹，保持原Prompt、候选文本、图像身份及划分不变，写入独立新目录，不封存或训练。来源不符或目标已存在就停止。模型辅助复核必须保留`human_review_completed=false`，不能称为独立人工金标准；小规模配对仅用于探索性训练。

```bash
/home/sll/anaconda3/envs/WZX-AI/bin/python scripts/apply_semantic_train_review_v1.py \
  --review-bundle run_logs/semantic_train_visual_review_v1.json

bash scripts/run_align_semantic_repair.sh seal-pairs \
  --pairs-root run_logs/semantic_train_pairs_ai_review_v1

CUDA_VISIBLE_DEVICES=1 bash scripts/launch_align_semantic_repair_background.sh rank \
  --pairs-root run_logs/semantic_train_pairs_ai_review_v1
```

新目录每个数据集包含`pairs.json`、逐项依据`review_records.csv`和`review_audit.json`。封存时再次核验实际训练成员与原始图像SHA；封存后的SHA绑定到训练配置，不能覆盖或重新标注后继续冒充同一次实验。stats组不需要重跑。

之后核验/打包rank均传同一个pairs-root（stats配置不受该路径影响）：

```bash
bash scripts/run_align_semantic_repair.sh status --pairs-root run_logs/semantic_train_pairs_ai_review_v1
bash scripts/run_align_semantic_repair.sh pack --pairs-root run_logs/semantic_train_pairs_ai_review_v1
```

### 冻结文本编码器初始化下载失败

`build_iqa_model → FrozenCLIPTextEncoder → Failed to download weights for tag 'openai'`
表示尚在模型构建阶段，未进入第1轮。representation范围的本地预训练恢复不包含冻结CLIP文本主干，
因此它仍需原始OpenAI权重；不能将`clip_pretrained`改为None或换成其他项目权重绕过错误。
视觉模块的临时随机初始化提示不代表已经开始随机训练：完整模型构建成功后才执行严格本地表示迁移。

本组入口现在在Python导入前启用`HF_HUB_OFFLINE=1`，preflight在创建输出目录/启动训练前，
调用当前OpenCLIP版本的原始HF缓存解析器并记录实际缓存路径、SHA256。
它只读取当前用户缓存，不构建模型、不联网、不修改框架、激活函数、参数来源或RNG流程。
缓存内容的SHA是来源记录，不等于独立远端签名认证；权重张量有效性仍由真实加载核验。

专用恢复工具默认只读，仅处理2023 stats/rank，明确不处理3K。检查原launch配置/来源、
每组内部日志、仅含run_start/data_split的第0轮CSV、尚未载入模型且无优化器的元数据，
同时拒绝任何权重/完成清单/训练记录/未知文件/符号链接/活跃训练进程。
两组均核验且缓存可用后，`--execute`才将目录和CSV改名保留为`.failed_init_*`，写独立恢复记录，
不删除、不训练。另一组错误原因不同或已经训练时，两组都不会移动。

```bash
git pull --ff-only origin work
HF_HUB_OFFLINE=1 /home/sll/anaconda3/envs/WZX-AI/bin/python \
  scripts/recover_semantic_repair_init.py \
  --pairs-root run_logs/semantic_train_pairs_ai_review_v1 --execute
```

只有成功打印`Preserved:`和恢复记录后，接续原队列；已完成3K会严格核验并跳过：

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/launch_align_semantic_repair_background.sh stats \
  --pairs-root run_logs/semantic_train_pairs_ai_review_v1
CUDA_VISIBLE_DEVICES=1 bash scripts/launch_align_semantic_repair_background.sh rank \
  --pairs-root run_logs/semantic_train_pairs_ai_review_v1
```

如果报`Original CLIP cache unavailable offline`，尚未移动任何失败目录。
需在有网络时下载相同原始权重至同一用户HF缓存，再执行恢复命令；这是下载，不启动模型或训练：

```bash
HF_HUB_OFFLINE=0 /home/sll/anaconda3/envs/WZX-AI/bin/python - <<'PY'
from open_clip.pretrained import get_pretrained_cfg, download_pretrained
spec = get_pretrained_cfg('ViT-L-14', 'openai')
print(download_pretrained(spec))
PY
```

下载仍因网络断开失败时保留全部输出，先解决HF访问或在可联网机器下载同一来源后迁移缓存。
不得通过删除完成标记、伪造选模清单或重训已完成3K来解决初始化网络问题。
