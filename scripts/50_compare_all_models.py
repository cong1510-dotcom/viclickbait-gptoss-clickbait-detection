#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tổng hợp kết quả tất cả mô hình thành bảng so sánh và biểu đồ."""
import argparse, json
from pathlib import Path
import pandas as pd
from metrics_utils import save_metric_bar

def get_metric(d, key):
    m=d.get('metrics', {})
    return m.get(key, None)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--outputs_dir', default='outputs')
    ap.add_argument('--output_dir', default='outputs/comparison')
    args=ap.parse_args()
    outputs=Path(args.outputs_dir)
    out=Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    rows=[]
    for res in sorted(outputs.glob('*/test_results.json')):
        try:
            data=json.loads(res.read_text(encoding='utf-8'))
        except Exception as e:
            print('Skip', res, e); continue
        model=data.get('model') or res.parent.name
        row={
            'model': model,
            'folder': str(res.parent),
            'method': data.get('method',''),
            'accuracy': get_metric(data,'accuracy'),
            'precision_macro': get_metric(data,'precision_macro'),
            'recall_macro': get_metric(data,'recall_macro'),
            'f1_macro': get_metric(data,'f1_macro'),
            'precision_clickbait': get_metric(data,'precision_clickbait') or get_metric(data,'precision'),
            'recall_clickbait': get_metric(data,'recall_clickbait') or get_metric(data,'recall'),
            'f1_clickbait': get_metric(data,'f1_clickbait') or get_metric(data,'f1_binary'),
            'train_minutes': data.get('train_minutes', None),
            'inference_seconds': data.get('inference_seconds', None),
        }
        rows.append(row)
    if not rows:
        raise RuntimeError('Không tìm thấy test_results.json nào trong outputs/. Hãy train/eval trước.')
    df=pd.DataFrame(rows)
    # order ưu tiên
    order=['phobert_base_v2','phobert_base_original','xlm_roberta_base','transformer_ensemble','gptoss_zeroshot','gptoss_fewshot','gptoss_qlora']
    df['order']=df['model'].apply(lambda x: order.index(x) if x in order else 999)
    df=df.sort_values(['order','model']).drop(columns=['order'])
    df.to_csv(out/'all_model_results.csv', index=False, encoding='utf-8-sig')
    df.to_json(out/'all_model_results.json', orient='records', force_ascii=False, indent=2)
    md=df.to_markdown(index=False)
    (out/'final_summary_table.md').write_text(md, encoding='utf-8')
    save_metric_bar(df.dropna(subset=['accuracy','f1_macro']), out/'model_comparison_accuracy_f1.png', title='So sánh Accuracy và F1 Macro')
    print(df)
    print('Saved:', out)
if __name__=='__main__': main()
