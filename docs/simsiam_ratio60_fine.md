# SimSiam比例细调：验证优胜附近的小步扫描（GPU0）

上一轮以两个数据集所选轮次的Quality/Alignment共四个验证SROCC均值预先选比，answer225为0.8305213205314607，control为0.8242046726088321。继续沿这一验证结果细调，不以测试表现较突出的prompt275作为搜索中心。

|组别|I–I|I–Answer|I–Prompt|Prompt–Answer|处理|
|---|---:|---:|---:|---:|---|
|control|0.15|0.20|0.25|0.05|复用原60轮预训练及已完成3K/2023下游|
|answer225|0.15|0.225|0.225|0.05|复用上一轮验证优胜的全部三个阶段|
|answer2125|0.15|0.2125|0.2375|0.05|新增|
|answer2375|0.15|0.2375|0.2125|0.05|新增|
|answer250|0.15|0.25|0.20|0.05|新增|

这是沿I–Answer/I–Prompt分配轴的一维局部扫描：两项总和固定0.45，四项总和固定0.65。I–I和Prompt–Answer分别固定0.15/0.05。固定系数和不代表梯度范数相等，PCGrad任务划分不变。继续原projection_only_v1、ctx5、legacy六维NSS、P0绕过PI、原评分融合、其他目标、优化器/LR、seed42/split42、预训练Component Anchor选模及下游Quality SROCC选模。Quality文本五档CE和negative关闭。无额外热身，不追加结构或先前其他消融。

新增三组各从原始CLIP/ResNet初始化，固定60轮预训练、60轮cosine调度，无项目旧权重初始化、不resume。每组用自己的best_component_anchor_pretrain.pth进行3K和2023各60轮下游。使用configs/current_tuning_reference配置；新的run_id/output_dir/CSV独立，原历史最好基线不更新。train/val/test保持分离；不跑1K。

## 复用证据

docs/simsiam_ratio60_fine_references.json来自用户上传的上一轮完整结果包。脚本固定该文件SHA，逐项固定六个复用阶段的CSV和completion_manifest SHA及预训练来源SHA。启动前调用旧协议完整核验，再对固定指纹；原目录只读，不重新封存，不自动重跑。任一来源、权重、清单或CSV缺失/不符，停止并保留现场；日志、压缩包或其他实验权重不能替代所需的原始模型权重。

共5组×3阶段=15项状态，其中复用2次预训练和4次下游；**新增3次预训练+6次下游，共9次训练**。现有原control预训练来源为main_region_60的control，answer225为上一轮ratio60的answer225，不使用历史19轮最好基线冒充60轮控制。新下游沿用表示迁移/评分头重置规则。

仅搜索损失系数，不增加模型参数，不需要新的模型结构签名。新训练协议为projection_only_v1_v2_simsiam_ratio60_fine_v1。实际初始四系数、每轮有效系数和加权损失贡献进入元数据/CSV；新协议拒绝I–I覆盖项及固定项改变。原协议配置和默认行为保留，旧运行器的模块命名空间不被新细调修改。

## 服务器命令

```bash
git pull --ff-only origin work && bash scripts/launch_simsiam_ratio60_fine_background.sh
```

固定GPU0后台串行；自动跳过六项核验通过的复用阶段，依次answer2125预训练→3K→2023，再answer2375、answer250。nohup+setsid可继续运行于VSCode断开后，主机重启仍会中断。沿用GPU0队列锁；同锁任务运行时拒绝重复启动，不终止其他进程。部分目录不覆盖，不自动断点恢复。

```bash
bash scripts/run_simsiam_ratio60_fine.sh status
bash scripts/run_simsiam_ratio60_fine.sh summarize
bash scripts/run_simsiam_ratio60_fine.sh pack
```

全部完成为Verified: 15 / 15，包含六项复用。打包输出projection_only_v1_v2_simsiam_ratio60_fine_v1_results.tar.gz，包含全部15阶段CSV、配置、日志、元数据、来源/完成/实际划分指纹、固定复用证据、10行下游全精度比较及验证排名，不包含模型权重。同名包不覆盖。

```bash
bash scripts/run_simsiam_ratio60_fine.sh check-configs
bash scripts/run_simsiam_ratio60_fine.sh run --arm answer2375 --continue
```

check-configs只读15份配置，不加载模型/启动训练；真实run/preflight要求服务器GPU0，云端CPU拒绝训练。

## 比例选择与结论边界

仍按两个数据集Quality/Alignment四项验证SROCC均值排序。每个下游仍先以max val_quality_SROCC选检查点，再报告同一轮质量与一致性SROCC/PLCC。并列优先control，再保留answer225，再按名称。测试集只报告，不选比例、不按各测试列拼“最好模型”。这是复用同一验证集的探索性细调，不能称独立确认或全局最优；若候选胜出，仍应另训练seed复验。本轮不自动替换历史最好基线。

## 验证

云端CPU仅执行合成输入与伪训练产物测试，不启动真实数据训练。110项相关测试通过（包含7项新增专项测试）；专项覆盖真实四关系损失/参数梯度、协议隔离、15份配置、实际文件摘要固定复用、缺少旧来源拒绝启动、6次新下游预算与来源核验、10行验证排名、并列保留规则、部分目录保留及15阶段无权重打包。另通过15配置只读检查、Shell语法、Python编译及git diff --check。实际GPU稳定性和性能提升需服务器运行后确认。
