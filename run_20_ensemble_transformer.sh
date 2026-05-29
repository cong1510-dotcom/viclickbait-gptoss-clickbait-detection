#!/usr/bin/env bash
set -e
python scripts/20_ensemble_transformer.py \
  --data_dir data/splits \
  --model_dirs outputs/phobert_base_v2 outputs/xlm_roberta_base \
  --model_names phobert_base_v2 xlm_roberta_base \
  --output_dir outputs/transformer_ensemble
