# 两组完整60轮主预训练

版本：`projection_only_v1_v2_main_region_60_v1`。这是用户指定的60轮预算版本，不续训、不覆盖19轮实验，也不使用其选出的项目权重。

两组都从原始CLIP ViT-L/14与ResNet50.a1_in1k重新初始化：

| 组别 | 主预训练 | 下游 |
| --- | --- | --- |
| control | 原联合评分路径，完整60轮 | 区域—词元投影随机初始化，各60轮 |
| region | 在主预训练Clean View一致性评分路径训练两个投影，完整60轮 | 继承本组主预训练投影，各60轮 |

主预训练`epochs=60`、`fixed_training_epochs=60`，不提前停止；余弦调度`T_max=60`，每轮1976批，总计118560批，两组一致。按最大`val_component_anchor_SROCC`选模，最优轮次可以早于60，但必须训练完成60轮才允许迁移。下游为AGIQA-3K和AIGCIQA2023，各60轮，主要按验证质量SROCC选模，joint结果单独报告。所有训练串行使用GPU0，无额外warmup。

projection_only_v1、5个上下文、原六维NSS、质量/OAS、四个全局SimSiam关系、原局部标签关系、种子、划分、损失系数和初始学习率均沿用19轮版本。仅主预训练预算/调度及运行身份改变。保留原19轮CSV和快照核查官方实际划分及标签指纹，但它们只是历史证据，不是本轮训练预算或权重来源。当前版本不实施独立局部辅助损失/梯度隔离的新结构，避免把训练时长和结构改动混在同一对照中。

公平比较对象为本次新跑的60轮control与60轮region。历史19轮、历史额外warmup和原最好基线成绩分别保留，不能改称60轮结果。同轮数/批数不表示同FLOPs、耗时或AMP成功更新数；记录实际更新及跳过数，不承诺训练逐位复现。

两个主预训练、四个下游使用全新目录。下游来源只能是对应组60轮完整训练按验证集选出的`best_component_anchor_pretrain.pth`；配置、来源SHA、完成状态和新投影继承指纹重新核验。不能把旧19轮结果当作完成，也不能跨组借用权重。评分头仍按原规则重置；迁移架构签名沿用`main_pretrain_region_v1`，训练预算由独立协议和配置严格核查。

## 运行

服务器仓库执行；云端CPU不运行真实训练：

```bash
git pull --ff-only origin work
bash scripts/launch_main_region_60_background.sh
```

后台依次执行control预训练→control 3K→control 2023→region预训练→region 3K→region 2023。nohup/setsid抵抗终端断开，与19轮脚本共用flock，拒绝两版本同时启动本队列；不停止其他进程。

仅跑两组主预训练（不要与后台全流程同时执行）：

```bash
bash scripts/run_main_region_60.sh run --stage pretrain --continue
```

预训练全部完成后独立启动四个下游：

```bash
bash scripts/run_main_region_60.sh run --stage downstream --continue
```

查看状态和全部完成后打包：

```bash
bash scripts/run_main_region_60.sh status
bash scripts/run_main_region_60.sh pack
```

全部通过为6/6。包名为`projection_only_v1_v2_main_region_60_v1_results.tar.gz`，包含CSV、配置、日志、预算、来源、划分与选模/投影指纹，不包含大权重。目标包存在时拒绝覆盖，可用`--output 新文件名.tar.gz`。

`--arm control`或`--arm region`只处理指定组。`check-configs`不训练，`preflight --continue`只预检。`--continue`仅跳过已完成且核验通过的结果，未完成目录仍拒绝覆盖；尚无本协议断点恢复入口。系统重启与单纯终端断开要区分，不能直接重复启动或把旧19轮断点接到本版本。
