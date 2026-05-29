#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Đánh giá GPT-OSS zero-shot hoặc few-shot bằng log-probability scoring, không fine-tune."""
import argparse, json, time
from pathlib import Path
import pandas as pd
from tqdm.auto import tqdm
from data_utils import read_splits, save_json
from metrics_utils import compute_binary_metrics, save_confusion_matrix
from gptoss_utils import load_base_model, load_tokenizer, predict_logprob

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='data/splits')
    ap.add_argument('--output_dir', default='outputs/gptoss_zeroshot')
    ap.add_argument('--model_name', default='openai/gpt-oss-20b')
    ap.add_argument('--max_length', type=int, default=384)
    ap.add_argument('--fewshot', action='store_true')
    ap.add_argument('--load_in_4bit', action='store_true', default=True)
    ap.add_argument('--no_4bit', dest='load_in_4bit', action='store_false')
    ap.add_argument('--limit', type=int, default=0, help='0 = chạy toàn bộ test; dùng số nhỏ để test nhanh')
    args=ap.parse_args()
    out=Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    _,_,test=read_splits(args.data_dir)
    if args.limit and args.limit>0: test=test.head(args.limit).copy()
    print('Loading GPT-OSS:', args.model_name)
    tok=load_tokenizer(args.model_name)
    model, tok = load_base_model(args.model_name, load_in_4bit=args.load_in_4bit)
    y_true=test.label_id.astype(int).tolist()
    preds=[]; p0=[]; p1=[]; s0=[]; s1=[]
    start=time.time()
    for text in tqdm(test.text.tolist(), desc='GPT-OSS few-shot' if args.fewshot else 'GPT-OSS zero-shot'):
        pred, probs, scores = predict_logprob(model, tok, text, max_length=args.max_length, fewshot=args.fewshot)
        preds.append(pred); p0.append(probs[0]); p1.append(probs[1]); s0.append(scores[0]); s1.append(scores[1])
    secs=time.time()-start
    metrics=compute_binary_metrics(y_true, preds)
    print(metrics['classification_report'])
    print('Accuracy:', metrics['accuracy'], 'F1 Macro:', metrics['f1_macro'])
    pred_df=test.copy(); pred_df['pred_label_id']=preds; pred_df['prob_non_clickbait']=p0; pred_df['prob_clickbait']=p1; pred_df['score_non_clickbait']=s0; pred_df['score_clickbait']=s1
    pred_df.to_csv(out/'test_predictions.csv', index=False, encoding='utf-8-sig')
    save_confusion_matrix(y_true, preds, out/'confusion_matrix.png', title='Confusion Matrix - GPT-OSS ' + ('Few-shot' if args.fewshot else 'Zero-shot'))
    save_json({'model':'gptoss_fewshot' if args.fewshot else 'gptoss_zeroshot', 'model_name': args.model_name, 'method':'GPT-OSS log-probability scoring without fine-tuning', 'inference_seconds': secs, 'config': vars(args), 'metrics': metrics}, out/'test_results.json')
    print('Saved:', out)
if __name__=='__main__': main()
