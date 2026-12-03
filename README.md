# Synapse 双向边界细化

以 MAF56W Balance 的提交 `75f70b0` 为基线，从原训练入口加入边界细化。使用该基线的 VMamba Small 初始化、18 例训练和 12 例测试划分、224×224 二维切片、Balance 增强、种子 42、批量 32 和 300 轮。ARG、MAF、解码器和细化模块从第 1 轮一起训练。启用细化的实验目录为 `results/maf56w_synapse_boundary/`，按基线的最低主训练损失选权重。

细化模块读取末端解码特征和粗分割 logits。在置信度接近的两个类别间做正负配对修正，候选像素由粗分割分差决定，已有硬分割轮廓之外的低置信度位置也可以参与。特征分支在 112×112 上处理局部结构。输出投影零初始化，初始预测与 MAF56W 一致。训练同时监督粗分割、细化结果，并按器官分别计算补回漏分、删掉误分和保护正确预测的损失。推理接口返回单一分割输出。

## 在 AutoDL 运行

将 ZIP 上传到原 VM-UNet 的 Synapse 工程目录，并激活已有的 vmunet CUDA 环境。安装器需要源工程中的 `utils.py`、数据、配置及原 VMamba 预训练权重。

```bash
cd ~/autodl-tmp/vm
unzip vmunet_MAF56W_Synapse_Boundary.zip -d ../vmunet_boundary_package
python ../vmunet_boundary_package/install_maf56w.py --project-root "$PWD" --destination ../vm_synapse_boundary
cd ../vm_synapse_boundary
bash run_56W.sh --boundary-refinement
```

- `audit/boundary_training_by_organ.csv` 记录各器官粗分割的漏分、可修正的漏分、补回漏分、新增漏分和误分变化。
- `audit/boundary_metrics_paired_delta.csv` 记录同一最佳权重粗分割与细化结果在 12 例测试上的逐病例、逐器官差值。
- `outputs/` 保存最佳权重导出的粗分割、最终分割与标注体数据。沿用原评估口径和严格空掩膜统计。

本地合成数据检查使用 `python self_check_boundary_refinement.py`。

---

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
