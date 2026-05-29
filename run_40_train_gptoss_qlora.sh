#!/usr/bin/env bash
set -e
python scripts/40_train_gptoss_qlora.py \
  --data_dir data/splits \
  --output_dir outputs/gptoss_qlora \
  --model_name openai/gpt-oss-20b \
  --max_length 256 \
  --batch_size 1 \
  --grad_accum 16 \
  --epochs 5 \
  --lr 1e-4 \
  --warmup_ratio 0.05 \
  --weight_decay 0.01 \
  --patience 2 \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --target_modules all-linear \
  --balance_train
