#!/bin/bash
set -e

DS=${1:-PixelRec}

bash scripts/motime/stage1_patchtst_pixelrec.sh "$DS"
bash scripts/motime/stage1_wpmixer_pixelrec.sh "$DS"
bash scripts/motime/stage2_multi_patchtst_pixelrec.sh "$DS"
bash scripts/motime/stage3_triair_pixelrec.sh "$DS"
bash scripts/motime/stage4_triair_pixelrec.sh "$DS"

COMMON="--task_name motime --is_training 1 --data motime --motime_subset $DS --root_path data/raw --feat_root features --checkpoints checkpoints --seq_len 112 --label_len 0 --pred_len 7 --enc_in 7 --dec_in 7 --c_out 1 --meta_dim 8 --d_model 128 --d_ff 256 --n_heads 8 --e_layers 3 --d_reliability 32 --patch_len 16 --batch_size 64 --learning_rate 1e-4 --train_epochs 30 --patience 5 --num_workers 4"

python run.py --model_id ${DS}_abl_no_img --model TriAIR --stage 4 --use_image 0 --use_text 1 --use_meta 1 --use_reliability 1 --use_router 1 --res_alpha 0.1 --route_beta 0.01 --gamma_lb 0.01 $COMMON
python run.py --model_id ${DS}_abl_no_text --model TriAIR --stage 4 --use_image 1 --use_text 0 --use_meta 0 --use_reliability 1 --use_router 1 --res_alpha 0.1 --route_beta 0.01 --gamma_lb 0.01 $COMMON
python run.py --model_id ${DS}_abl_no_rel --model TriAIR --stage 4 --use_reliability 0 --use_router 1 --res_alpha 0.1 --route_beta 0.01 --gamma_lb 0.01 $COMMON
python run.py --model_id ${DS}_abl_no_router --model TriAIR --stage 4 --use_reliability 1 --use_router 0 --res_alpha 0.1 --route_beta 0.0 --gamma_lb 0.0 $COMMON
python run.py --model_id ${DS}_abl_lam0 --model TriAIR --stage 4 --use_reliability 1 --use_router 1 --force_lambda 0.0 --res_alpha 0.1 --route_beta 0.01 --gamma_lb 0.01 $COMMON
python run.py --model_id ${DS}_abl_rnoise --model TriAIR --stage 4 --use_reliability 1 --use_router 1 --reliability_noise 0.5 --res_alpha 0.1 --route_beta 0.01 --gamma_lb 0.01 $COMMON
