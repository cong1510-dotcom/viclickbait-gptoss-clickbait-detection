#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ensemble soft voting từ các file test_predictions.csv của Transformer baselines."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from data_utils import read_splits, save_json
from metrics_utils import compute_binary_metrics, save_confusion_matrix

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='data/splits')
    ap.add_argument('--model_dirs', nargs='+', required=True, help='Ví dụ outputs/phobert_base_v2 outputs/xlm_roberta_base')
    ap.add_argument('--model_names', nargs='*', default=None)
    ap.add_argument('--output_dir', default='outputs/transformer_ensemble')
    args=ap.parse_args()
    out=Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    _,_,test=read_splits(args.data_dir)
    y_true=test.label_id.astype(int).tolist()
    all_probs=[]; names=[]
    for i,d in enumerate(args.model_dirs):
        d=Path(d)
        p=d/'test_predictions.csv'
        if not p.exists(): raise FileNotFoundError(f'Không thấy {p}. Hãy train model trước.')
        df=pd.read_csv(p)
        probs=df[['prob_non_clickbait','prob_clickbait']].values
        all_probs.append(probs)
        names.append(args.model_names[i] if args.model_names and i < len(args.model_names) else d.name)
    avg=np.mean(all_probs, axis=0)
    y_pred=avg.argmax(axis=1).tolist()
    metrics=compute_binary_metrics(y_true, y_pred)
    print(metrics['classification_report'])
    print('Accuracy:', metrics['accuracy'], 'F1 Macro:', metrics['f1_macro'])
    pred_df=test.copy(); pred_df['pred_label_id']=y_pred; pred_df['prob_non_clickbait']=avg[:,0]; pred_df['prob_clickbait']=avg[:,1]
    for name,prob in zip(names, all_probs):
        pred_df[f'{name}_p0']=prob[:,0]; pred_df[f'{name}_p1']=prob[:,1]
    pred_df.to_csv(out/'test_predictions.csv', index=False, encoding='utf-8-sig')
    save_confusion_matrix(y_true, y_pred, out/'confusion_matrix.png', title='Confusion Matrix - Transformer Ensemble')
    save_json({'model':'transformer_ensemble','method':'Soft voting from '+', '.join(names),'members':names,'metrics':metrics}, out/'test_results.json')
    print('Saved:', out)
if __name__=='__main__': main()
