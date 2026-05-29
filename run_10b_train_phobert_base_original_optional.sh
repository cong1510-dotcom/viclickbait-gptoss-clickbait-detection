#!/usr/bin/env bash
set -e
python scripts/10_train_transformer_baseline.py \
  --data_dir data/splits \
  --output_dir outputs/phobert_base_original \
  --model_name vinai/phobert-base \
  --tag phobert_base_original \
  --max_length 256 \
  --batch_size 8 \
  --grad_accum 2 \
  --epochs 5 \
  --lr 2e-5 \
  --weight_decay 0.01 \
  --warmup_ratio 0.10 \
  --label_smoothing 0.05 \
  --patience 2
