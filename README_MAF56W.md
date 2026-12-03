# 56-W 粗细互补加权

基于 56-F。在最终上采样前的 56×56 特征上，解码特征经零初始化 1×1 卷积得到位置分数。细分支权重为 `0.5 + 0.25 * tanh(score)`，粗分支权重为 `1 - fine_weight`。初始两路各占 0.5，细分支权重范围为 0.25–0.75。按两路权重融合后，经与 56-F 相同的零初始化投影，再和解码特征相加。空间权重只分配两路占比。

## 在 AutoDL 安装与运行

激活原 vmunet 环境，从原 Synapse 工程根目录执行。把 ZIP 放到该目录。

```bash
unzip vmunet_MAF56W_balance.zip -d /tmp/vmunet_MAF56W_balance
python /tmp/vmunet_MAF56W_balance/install_maf56w.py --project-root "$PWD" --destination ../vm_maf56w
cd ../vm_maf56w
bash run_56W.sh
```

安装器复制必要代码并链接源工程的数据和预训练权重，目标目录需为新目录。使用与 E2/56-F 相同的 VMamba Small 预训练、Synapse 18/12 名单、Balance 在线增强、224×224 输入、种子 42、批量 32 和 300 轮。启动脚本要求原生 CUDA selective scan，自检覆盖权重范围、初始输出、分支配比、模块调用和梯度。

结果写入 `results/maf56w_balance/`。`final.pth` 是第 300 轮，`best.pth` 由最低主训练损失选择。两种选权方式分别评估。

## 复盘材料

- `audit/maf_epoch.csv` 记录两路权重均值、细路空间标准差与最小最大值，以及融合残差与解码特征的 RMS 比。
- `audit/maf_parameters.csv` 与 `audit/module_audit.csv` 记录模块调用、参数梯度与更新。零初始化投影使第一批的门控及粗细卷积梯度可为零，投影更新后再验证这些分支的非零梯度。
- `audit/metrics_summary.csv` 和 `audit/metrics_per_case.csv` 用于与 56-F、E2 按同口径配对。重点看总体 Dice/HD95、胰腺召回、有标注胆囊病例的 Dice/召回/精确率，以及 case0025 脾脏 HD95 与 case0035 胆囊假阳性。

基础模型来自 [VM-UNet](https://github.com/JCruan519/VM-UNet)，原许可见 LICENSE_VMUNET。
