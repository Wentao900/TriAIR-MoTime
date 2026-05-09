#!/bin/bash
DS=${1:-PixelRec}
python run.py \
  --task_name motime --is_training 1 \
  --model_id motime_stage1_patchtst_${DS} --model PatchTST \
  --data motime --motime_subset "$DS" \
  --root_path data/raw --feat_root features --checkpoints checkpoints \
  --seq_len 112 --label_len 0 --pred_len 7 \
  --enc_in 7 --dec_in 7 --c_out 1 \
  --d_model 128 --d_ff 256 --n_heads 8 --e_layers 3 \
  --patch_len 16 --batch_size 64 --learning_rate 1e-4 \
  --train_epochs 30 --patience 5 --num_workers 4 \
  --des stage1_patchtst
