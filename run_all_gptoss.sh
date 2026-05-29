#!/usr/bin/env bash
set -e
bash run_30_eval_gptoss_zeroshot.sh
bash run_31_eval_gptoss_fewshot.sh
bash run_40_train_gptoss_qlora.sh
bash run_50_compare_all.sh
