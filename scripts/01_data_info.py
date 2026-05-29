#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from data_utils import read_splits

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='data/splits')
    ap.add_argument('--output_dir', default='outputs/data_info')
    args=ap.parse_args()
    out=Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    train,val,test=read_splits(args.data_dir)
    print('Train:', train.shape, train.label_id.value_counts().sort_index().to_dict())
    print('Val  :', val.shape, val.label_id.value_counts().sort_index().to_dict())
    print('Test :', test.shape, test.label_id.value_counts().sort_index().to_dict())
    # label distribution
    counts=[train.label_id.value_counts().sort_index(), val.label_id.value_counts().sort_index(), test.label_id.value_counts().sort_index()]
    labels=['Train','Val','Test']
    x=[0,1,2]
    width=0.35
    plt.figure(figsize=(8,5))
    plt.bar([i-width/2 for i in x], [c.get(0,0) for c in counts], width, label='Không clickbait')
    plt.bar([i+width/2 for i in x], [c.get(1,0) for c in counts], width, label='Clickbait')
    plt.xticks(x, labels)
    plt.title('Phân phối nhãn theo tập dữ liệu')
    plt.ylabel('Số mẫu')
    plt.legend(); plt.grid(axis='y', alpha=0.25); plt.tight_layout()
    plt.savefig(out/'label_distribution.png', dpi=200); plt.close()
    # length distribution
    all_df=train.assign(split='train')._append(val.assign(split='val'))._append(test.assign(split='test'))
    all_df['word_len']=all_df.text.astype(str).str.split().str.len()
    plt.figure(figsize=(8,5))
    plt.hist(all_df['word_len'], bins=30)
    plt.title('Phân phối độ dài tiêu đề')
    plt.xlabel('Số từ'); plt.ylabel('Số mẫu'); plt.grid(alpha=0.25); plt.tight_layout()
    plt.savefig(out/'title_length_distribution.png', dpi=200); plt.close()
    print('Saved:', out)
if __name__=='__main__': main()
