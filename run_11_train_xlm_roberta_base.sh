#!/usr/bin/env bash
set -e
python scripts/10_train_transformer_baseline.py \
  --data_dir data/splits \
  --output_dir outputs/xlm_roberta_base \
  --model_name xlm-roberta-base \
  --tag xlm_roberta_base \
  --max_length 256 \
  --batch_size 16 \
  --grad_accum 1 \
  --epochs 8 \
  --lr 2e-5 \
  --weight_decay 0.02 \
  --warmup_ratio 0.06 \
  --label_smoothing 0.1 \
  --patience 3
