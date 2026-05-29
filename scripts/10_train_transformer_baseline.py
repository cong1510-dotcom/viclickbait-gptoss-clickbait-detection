#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fine-tune Transformer encoder baseline: PhoBERT / XLM-RoBERTa."""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, EarlyStoppingCallback, set_seed
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from data_utils import read_splits, balance_binary_train, save_json
from metrics_utils import compute_binary_metrics, save_confusion_matrix

class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, label_smoothing=0.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.label_smoothing = label_smoothing
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop('labels')
        outputs = model(**inputs)
        logits = outputs.logits
        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=self.label_smoothing)
        loss = loss_fn(logits.view(-1, model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

def tokenize_df(df, tokenizer, max_length):
    def tok(batch):
        return tokenizer(batch['text'], truncation=True, padding='max_length', max_length=max_length)
    ds = Dataset.from_pandas(df[['text','label_id']].rename(columns={'label_id':'labels'}), preserve_index=False)
    return ds.map(tok, batched=True, remove_columns=['text'])

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='data/splits')
    ap.add_argument('--output_dir', default='outputs/phobert_base_v2')
    ap.add_argument('--model_name', default='vinai/phobert-base-v2')
    ap.add_argument('--tag', default='phobert_base_v2')
    ap.add_argument('--max_length', type=int, default=256)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--grad_accum', type=int, default=1)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--lr', type=float, default=3e-5)
    ap.add_argument('--weight_decay', type=float, default=0.02)
    ap.add_argument('--warmup_ratio', type=float, default=0.06)
    ap.add_argument('--label_smoothing', type=float, default=0.1)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--balance_train', action='store_true')
    args=ap.parse_args()

    set_seed(args.seed)
    out=Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    print('='*80); print('TRAIN TRANSFORMER BASELINE:', args.tag); print(json.dumps(vars(args), ensure_ascii=False, indent=2)); print('='*80)
    train,val,test=read_splits(args.data_dir)
    orig_train_len=len(train)
    if args.balance_train:
        train=balance_binary_train(train, seed=args.seed)
    print('Train:', train.shape, train.label_id.value_counts().sort_index().to_dict())
    print('Val:', val.shape, val.label_id.value_counts().sort_index().to_dict())
    print('Test:', test.shape, test.label_id.value_counts().sort_index().to_dict())

    tokenizer=AutoTokenizer.from_pretrained(args.model_name, use_fast=False)
    train_ds=tokenize_df(train, tokenizer, args.max_length)
    val_ds=tokenize_df(val, tokenizer, args.max_length)
    test_ds=tokenize_df(test, tokenizer, args.max_length)
    model=AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2, id2label={0:'non-clickbait',1:'clickbait'}, label2id={'non-clickbait':0,'clickbait':1})

    counts=train.label_id.value_counts().sort_index()
    total=len(train)
    class_weights=torch.tensor([total/(2*counts.get(0,1)), total/(2*counts.get(1,1))], dtype=torch.float)
    print('Class weights:', class_weights.tolist())

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds=np.argmax(logits, axis=1)
        return {
            'accuracy': accuracy_score(labels, preds),
            'precision_macro': precision_score(labels, preds, average='macro', zero_division=0),
            'recall_macro': recall_score(labels, preds, average='macro', zero_division=0),
            'f1_macro': f1_score(labels, preds, average='macro', zero_division=0),
        }

    targs=TrainingArguments(
        output_dir=str(out/'checkpoints'),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size*2,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type='cosine',
        max_grad_norm=1.0,
        eval_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='f1_macro',
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=20,
        report_to='none',
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        seed=args.seed,
        remove_unused_columns=True,
        dataloader_num_workers=0,
    )
    trainer=WeightedTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds, processing_class=tokenizer, compute_metrics=compute_metrics, class_weights=class_weights, label_smoothing=args.label_smoothing, callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)])
    save_json(vars(args), out/'run_config.json')
    start=time.time(); trainer.train(); train_seconds=time.time()-start
    final_dir=out/'final_model'; trainer.save_model(str(final_dir)); tokenizer.save_pretrained(str(final_dir))

    # predictions on test
    pred=trainer.predict(test_ds)
    probs=torch.softmax(torch.tensor(pred.predictions), dim=1).numpy()
    y_pred=probs.argmax(axis=1).tolist()
    y_true=test.label_id.astype(int).tolist()
    metrics=compute_binary_metrics(y_true, y_pred)
    print(metrics['classification_report'])
    print('Accuracy:', metrics['accuracy'], 'F1 Macro:', metrics['f1_macro'])
    save_confusion_matrix(y_true, y_pred, out/'confusion_matrix.png', title=f'Confusion Matrix - {args.tag}')
    pred_df=test.copy(); pred_df['pred_label_id']=y_pred; pred_df['prob_non_clickbait']=probs[:,0]; pred_df['prob_clickbait']=probs[:,1]
    pred_df.to_csv(out/'test_predictions.csv', index=False, encoding='utf-8-sig')
    result={
        'model': args.tag,
        'model_name': args.model_name,
        'method': 'Transformer sequence classification fine-tuning',
        'train_seconds': train_seconds,
        'train_minutes': train_seconds/60,
        'split_sizes': {'train_original': orig_train_len, 'train_used': len(train), 'val': len(val), 'test': len(test)},
        'config': vars(args),
        'metrics': metrics,
    }
    save_json(result, out/'test_results.json')
    print('Saved:', out)
if __name__=='__main__': main()
