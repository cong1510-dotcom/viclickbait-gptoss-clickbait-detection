#!/usr/bin/env bash
set -e
bash run_01_data_info.sh
bash run_10_train_phobert_base_v2.sh
bash run_11_train_xlm_roberta_base.sh
bash run_20_ensemble_transformer.sh
bash run_50_compare_all.sh
