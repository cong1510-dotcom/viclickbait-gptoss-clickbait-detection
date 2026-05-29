#!/usr/bin/env bash
set -e
python scripts/30_eval_gptoss_prompt.py \
  --data_dir data/splits \
  --output_dir outputs/gptoss_fewshot \
  --model_name openai/gpt-oss-20b \
  --max_length 384 \
  --fewshot
