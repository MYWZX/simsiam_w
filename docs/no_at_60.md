# 仅删除AT：独立60轮对照

版本：`projection_only_v1_v2_no_at_60_v1`。以已有60轮完整control为参照，只将`align_text_adapter`替换为无参数Identity，预训练与下游一致。保留PI、PT、AG、AP、预测器、质量分支、原六维NSS和Component Anchors/Ordinal等其他目标。不把“删除AG＋AT”的结果当成单独删除AT的证据。

AT在所有调用中移除；其MLP、权重、Dropout和优化器状态都不存在。文本仍经过冻结CLIP（5个上下文继续可训练）、原维度投影和PT。归一化与其他计算保留。初始化先按原顺序构造再删除AT，使其余初始权重保持相同种子；训练中的随机序列可能因删除Dropout而变化，不承诺逐位复现。

从原始CLIP ViT-L/14与ResNet50.a1_in1k重新预训练60轮，60轮余弦调度，不早停、无warmup，不加载旧项目权重或resume。每轮1976批，共118560批；按`val_component_anchor_SROCC`最大选模，训练完整结束才允许迁移。

AGIQA-3K和AIGCIQA2023下游各60轮，seed与split_seed均42，保留train/val/test。与已有60轮control同样，下游使用现有CLIP区域—词元局部路径、两个局部投影随机初始化；本次主预训练不增加region路径。主结果按验证质量SROCC选模，joint mean另列诊断。全部损失系数、初始学习率及其余结构保持control。PI/PT、AG和其他原表示完整继承本组预训练，评分头按原规则重置。

新检查点签名为4，旧no_pi/no_ag/no_ag_at的签名1/2/3不变。仅接收本组完整60轮预训练选出的`best_component_anchor_pretrain.pth`；拒绝其他删除方式、旧源及不完整迁移。保存实际删除记录、配置、来源SHA、预算、划分与选模指纹。

旧三组脚本默认仍只运行原三组，不自动加入no_at。新组使用独立目录和包名，旧结果保留。当前只有一个新增预训练和两个下游，不重新跑完整control或其他消融。

## GPU1服务器命令

```bash
git pull --ff-only origin work
bash scripts/launch_no_at_60_background.sh
```

在GPU1后台串行完成：no_at预训练→3K下游→2023下游。使用nohup/setsid防终端断开，与其他关系消融共用GPU1锁，拒绝同时重复启动，不操作GPU0队列或其他进程。Cloud CPU拒绝真实训练。

查看状态和全部完成后打包：

```bash
bash scripts/run_no_at_60.sh status
bash scripts/run_no_at_60.sh pack
```

完成应为3/3。生成`projection_only_v1_v2_no_at_60_v1_results.tar.gz`，含CSV、配置、日志、预算、删除记录、来源/划分/选模指纹，不含大权重。目标包存在时拒绝覆盖，可使用`--output 新文件名.tar.gz`。

`check-configs`不训练，`preflight --continue`仅预检；`run --stage pretrain --continue`可只做预训练，随后`run --stage downstream --continue`只做下游。不要与后台全流程同时执行。`--continue`只跳过完成且核验通过的结果，未完成目录保留并报错；尚无本协议断点恢复入口。
