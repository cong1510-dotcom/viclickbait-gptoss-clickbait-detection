#!/usr/bin/env bash
set -e
python scripts/10_train_transformer_baseline.py \
  --data_dir data/splits \
  --output_dir outputs/phobert_base_v2 \
  --model_name vinai/phobert-base-v2 \
  --tag phobert_base_v2 \
  --max_length 256 \
  --batch_size 16 \
  --grad_accum 1 \
  --epochs 8 \
  --lr 3e-5 \
  --weight_decay 0.02 \
  --warmup_ratio 0.06 \
  --label_smoothing 0.1 \
  --patience 3
