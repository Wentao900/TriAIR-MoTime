# TriAIR-MoTime

本仓库只保留 **TriAIR-MoTime 多模态时间序列预测实验流程**。

## 1）环境准备

```bash
# 建议 Python >= 3.10
pip install -r requirements.txt
# 按本机 CUDA/CPU 安装对应 torch
```

## 2）数据目录

将数据放在 `data/raw/<DATASET>/`：

```text
data/raw/PixelRec/
├── ts.csv         # 列: item_id,date,value
├── meta.csv       # 列: item_id + 元数据列
└── (可选) text.csv / images/
```

可选离线特征放在 `features/`：

```text
features/
├── PixelRec_image.h5
└── PixelRec_text.h5
```

若特征文件缺失，代码会自动使用零向量占位，流程仍可运行。

## 3）分阶段运行（单数据集）

所有 stage 脚本都支持传数据集参数（默认 `PixelRec`）。

```bash
# Stage 1：TS 基线
bash scripts/motime/stage1_patchtst_pixelrec.sh PixelRec
bash scripts/motime/stage1_wpmixer_pixelrec.sh PixelRec

# Stage 2：多模态拼接基线
bash scripts/motime/stage2_multi_patchtst_pixelrec.sh PixelRec

# Stage 3：TriAIR（无 Router）
bash scripts/motime/stage3_triair_pixelrec.sh PixelRec

# Stage 4：TriAIR（含 Router）
bash scripts/motime/stage4_triair_pixelrec.sh PixelRec
```

## 4）消融实验

```bash
bash scripts/motime/ablation_all.sh PixelRec
```

## 5）全数据集批量运行

```bash
bash scripts/motime/run_all_datasets.sh
```

默认遍历数据集：
`PixelRec Tianchi TaobaoFashion AmazonReview MovieLens News WikiPeople VISUELLE`

## 6）结果汇总

```bash
python utils/results_aggregator.py --results_root results
```

输出：
- `results/motime_summary.csv`
- `results/motime_mse_table.tex`

## 7）关键代码位置

- 入口：`run.py`（`--task_name motime`）
- 数据：`data_provider/motime_loader.py`
- 训练：`exp/exp_motime.py`
- 模型：`models/MultiPatchTST.py`、`models/MultiWPMixer.py`、`models/TriAIR.py`
- 层模块：`layers/ModalityEncoders.py`、`layers/UncertaintyHead.py`、`layers/ReliabilityGate.py`、`layers/ResidualHead.py`、`layers/ExpertRouter.py`
- 脚本：`scripts/motime/*`
