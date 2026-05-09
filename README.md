# TriAIR-MoTime

This repository is focused on **Reliability-aware Adaptive Information Routing for Multimodal Time Series Forecasting** on MoTime-style datasets.

## 1) Environment

```bash
# Python >= 3.10 recommended
pip install -r requirements.txt
# install torch matching your CUDA/CPU environment
```

## 2) Data layout

Prepare dataset under `data/raw/<DATASET>/`:

```text
data/raw/PixelRec/
├── ts.csv         # columns: item_id,date,value
├── meta.csv       # columns: item_id + metadata columns
└── (optional) text.csv / images/
```

Optional offline features under `features/`:

```text
features/
├── PixelRec_image.h5
└── PixelRec_text.h5
```

If feature files are missing, training still runs with zero placeholders.

## 3) Run stages (single dataset)

All stage scripts accept a dataset arg (default `PixelRec`).

```bash
# Stage 1: TS baseline
bash scripts/motime/stage1_patchtst_pixelrec.sh PixelRec
bash scripts/motime/stage1_wpmixer_pixelrec.sh PixelRec

# Stage 2: multimodal concat baseline
bash scripts/motime/stage2_multi_patchtst_pixelrec.sh PixelRec

# Stage 3: TriAIR without router
bash scripts/motime/stage3_triair_pixelrec.sh PixelRec

# Stage 4: TriAIR with router
bash scripts/motime/stage4_triair_pixelrec.sh PixelRec
```

## 4) Ablation

```bash
bash scripts/motime/ablation_all.sh PixelRec
```

## 5) Run all datasets

```bash
bash scripts/motime/run_all_datasets.sh
```

Default dataset list:
`PixelRec Tianchi TaobaoFashion AmazonReview MovieLens News WikiPeople VISUELLE`

## 6) Aggregate results

```bash
python utils/results_aggregator.py --results_root results
```

Outputs:
- `results/motime_summary.csv`
- `results/motime_mse_table.tex`

## 7) Key files

- Entry: `run.py` (`--task_name motime`)
- Data: `data_provider/motime_loader.py`
- Experiment: `exp/exp_motime.py`
- Models: `models/MultiPatchTST.py`, `models/MultiWPMixer.py`, `models/TriAIR.py`
- Layers: `layers/ModalityEncoders.py`, `layers/UncertaintyHead.py`, `layers/ReliabilityGate.py`, `layers/ResidualHead.py`, `layers/ExpertRouter.py`
- Scripts: `scripts/motime/*`
