#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_gptoss_qlora_advanced.py
Fine-tuning GPT-OSS-20B bằng QLoRA cho ViClickbait2025.

Điểm cải tiến so với bản cơ bản:
- Dùng GPT-OSS dạng CausalLM + SFT sinh nhãn "0" hoặc "1" thay vì classification head random.
- QLoRA 4-bit NF4 + LoRA adapter, phù hợp GPU 48GB trên Vast.ai.
- Prompt ngắn, đầu ra nhãn số ổn định: 0 = không clickbait, 1 = clickbait.
- Có cân bằng train set bằng oversampling lớp thiểu số.
- Lưu adapter cuối, tokenizer, kết quả test, predictions.csv, confusion matrix và training curves.
- Dự đoán bằng log-probability scoring cho 2 nhãn, tránh lỗi model sinh văn bản dài.

Ví dụ chạy trên Vast.ai RTX 5880 Ada 48GB:

python scripts/train_gptoss_qlora_advanced.py \
  --data_dir data/splits \
  --output_dir outputs/gptoss_vast_advanced \
  --model_name openai/gpt-oss-20b \
  --max_length 384 \
  --batch_size 2 \
  --grad_accum 8 \
  --epochs 8 \
  --lr 1e-4 \
  --lora_r 32 \
  --lora_alpha 64 \
  --lora_dropout 0.05 \
  --balance_train
"""

import argparse
import json
import os
import random
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tqdm.auto import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

# Prompt cố định để train và inference nhất quán.
PROMPT_TEMPLATE = (
    "Bạn là hệ thống phát hiện clickbait tiếng Việt.\n"
    "Quy ước nhãn:\n"
    "0 = Không clickbait\n"
    "1 = Clickbait\n\n"
    "Văn bản: {text}\n\n"
    "Chỉ trả về đúng một nhãn 0 hoặc 1.\n"
    "Nhãn:"
)

# Có khoảng trắng trước nhãn để tokenizer tách ổn định hơn.
LABEL_TEXT = {0: " 0", 1: " 1"}
ID2LABEL = {0: "non-clickbait", 1: "clickbait"}


@dataclass
class PromptResponseCollator:
    """Pad batch cho CausalLM. Labels = -100 ở phần padding."""

    pad_token_id: int

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_ids, batch_mask, batch_labels = [], [], []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            # Left padding phù hợp với decoder-only LM
            batch_ids.append([self.pad_token_id] * pad_len + f["input_ids"])
            batch_mask.append([0] * pad_len + f["attention_mask"])
            batch_labels.append([-100] * pad_len + f["labels"])

        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def read_split_csv(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        if "text" not in df.columns or "label_id" not in df.columns:
            raise ValueError(f"{name}.csv phải có 2 cột: text, label_id. Cột hiện có: {list(df.columns)}")
        df["text"] = df["text"].fillna("").astype(str).str.strip()
        df["label_id"] = df["label_id"].astype(int)
        bad = set(df["label_id"].unique()) - {0, 1}
        if bad:
            raise ValueError(f"{name}.csv có nhãn ngoài 0/1: {bad}")

    return train_df, val_df, test_df


def balance_binary_train(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Oversampling lớp ít mẫu để giảm thiên lệch nhãn."""
    counts = df["label_id"].value_counts().sort_index()
    if len(counts) < 2:
        return df.sample(frac=1, random_state=seed).reset_index(drop=True)

    max_count = counts.max()
    parts = []
    for label in [0, 1]:
        sub = df[df["label_id"] == label]
        if len(sub) < max_count:
            sub = sub.sample(n=max_count, replace=True, random_state=seed)
        parts.append(sub)

    balanced = pd.concat(parts, axis=0)
    return balanced.sample(frac=1, random_state=seed).reset_index(drop=True)


def format_and_tokenize(df: pd.DataFrame, tokenizer, max_length: int) -> List[Dict]:
    """Tạo prompt + response, mask loss trên phần prompt, chỉ train model sinh nhãn."""
    records = []

    for _, row in df.iterrows():
        prompt_text = PROMPT_TEMPLATE.format(text=row["text"])
        response_text = LABEL_TEXT[int(row["label_id"])]
        full_text = prompt_text + response_text

        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        full_ids = tokenizer.encode(full_text, add_special_tokens=False)

        # Nếu quá dài, cắt phần prompt nhưng giữ nguyên response.
        if len(full_ids) > max_length:
            resp_ids = tokenizer.encode(response_text, add_special_tokens=False)
            keep_prompt_len = max_length - len(resp_ids)
            if keep_prompt_len <= 0:
                raise ValueError("max_length quá nhỏ, không chứa được response label.")
            prompt_ids = prompt_ids[:keep_prompt_len]
            full_ids = prompt_ids + resp_ids

        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]

        records.append({
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
        })

    return records


def load_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    tokenizer.padding_side = "left"
    return tokenizer


def load_gptoss_model(args):
    import torch
    from transformers import AutoModelForCausalLM, Mxfp4Config

    print()
    print('Nạp model:', args.model_name)

    quantization_config = Mxfp4Config(dequantize=True)

    kwargs = {
        'attn_implementation': 'eager',
        'torch_dtype': torch.bfloat16,
        'quantization_config': quantization_config,
        'use_cache': False,
        'device_map': 'auto',
        'trust_remote_code': True,
    }

    model = AutoModelForCausalLM.from_pretrained(args.model_name, **kwargs)
    model.config.use_cache = False

    if hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()

    return model

def build_lora_model(model, args):
    target_modules = args.target_modules
    if target_modules != "all-linear":
        target_modules = [x.strip() for x in target_modules.split(",") if x.strip()]

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=target_modules,
    )

    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model


def score_one_text(model, tokenizer, text: str, max_length: int) -> Tuple[int, Dict[int, float], Dict[int, float]]:
    """So sánh log-prob normalized của nhãn 0 và 1."""
    model.eval()
    prompt_text = PROMPT_TEMPLATE.format(text=text)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

    scores = {}

    for label_id, label_text in LABEL_TEXT.items():
        full_text = prompt_text + label_text
        full_ids = tokenizer.encode(full_text, add_special_tokens=False)

        if len(full_ids) > max_length:
            resp_ids = tokenizer.encode(label_text, add_special_tokens=False)
            keep_prompt_len = max_length - len(resp_ids)
            p_ids = prompt_ids[:keep_prompt_len]
            full_ids = p_ids + resp_ids
            resp_start = len(p_ids)
        else:
            resp_start = len(prompt_ids)

        device = model.device if hasattr(model, "device") else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)

        with torch.no_grad():
            logits = model(input_ids=input_ids).logits

        log_probs = torch.nn.functional.log_softmax(logits[0], dim=-1)
        total_lp = 0.0
        n_tokens = max(1, len(full_ids) - resp_start)

        for i in range(resp_start, len(full_ids)):
            total_lp += log_probs[i - 1, full_ids[i]].item()

        scores[label_id] = total_lp / n_tokens

    pred = max(scores, key=scores.get)
    score_vec = torch.tensor([scores[0], scores[1]], dtype=torch.float32)
    prob_vec = torch.softmax(score_vec, dim=0).tolist()
    probs = {0: float(prob_vec[0]), 1: float(prob_vec[1])}
    return pred, scores, probs


def evaluate_by_scoring(model, tokenizer, df: pd.DataFrame, max_length: int, desc: str = "Evaluate") -> Dict:
    preds, p0, p1, s0, s1 = [], [], [], [], []

    for text in tqdm(df["text"].tolist(), desc=desc):
        pred, scores, probs = score_one_text(model, tokenizer, text, max_length)
        preds.append(pred)
        s0.append(scores[0])
        s1.append(scores[1])
        p0.append(probs[0])
        p1.append(probs[1])

    labels = df["label_id"].astype(int).tolist()

    return {
        "labels": labels,
        "preds": preds,
        "prob_non_clickbait": p0,
        "prob_clickbait": p1,
        "score_non_clickbait": s0,
        "score_clickbait": s1,
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_binary": float(f1_score(labels, preds, average="binary", zero_division=0)),
        "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "precision": float(precision_score(labels, preds, average="binary", zero_division=0)),
        "recall": float(recall_score(labels, preds, average="binary", zero_division=0)),
        "classification_report": classification_report(
            labels, preds,
            target_names=[ID2LABEL[0], ID2LABEL[1]],
            digits=4,
        ),
        "confusion_matrix": confusion_matrix(labels, preds).tolist(),
    }


def save_plots(output_dir: Path, trainer: Trainer, y_true: List[int], y_pred: List[int]):
    output_dir.mkdir(parents=True, exist_ok=True)

    # Training curves
    history = trainer.state.log_history
    train_steps, train_losses = [], []
    eval_epochs, eval_losses = [], []

    for item in history:
        if "loss" in item and "step" in item:
            train_steps.append(item["step"])
            train_losses.append(item["loss"])
        if "eval_loss" in item:
            eval_epochs.append(item.get("epoch", len(eval_epochs) + 1))
            eval_losses.append(item["eval_loss"])

    if train_losses or eval_losses:
        plt.figure(figsize=(9, 5))
        if train_losses:
            plt.plot(train_steps, train_losses, label="Train loss")
        if eval_losses:
            plt.plot(eval_epochs, eval_losses, marker="o", label="Validation loss")
        plt.title("Training / Validation Loss")
        plt.xlabel("Step hoặc Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / "training_curves.png", dpi=200)
        plt.close()

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm)
    plt.title("Confusion Matrix - GPT-OSS QLoRA")
    plt.xticks([0, 1], ["Không CB", "Clickbait"])
    plt.yticks([0, 1], ["Không CB", "Clickbait"])
    plt.xlabel("Dự đoán")
    plt.ylabel("Thực tế")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser("Advanced GPT-OSS QLoRA fine-tuning for ViClickbait2025")
    parser.add_argument("--data_dir", default="data/splits")
    parser.add_argument("--output_dir", default="outputs/gptoss_qlora")
    parser.add_argument("--model_name", default="openai/gpt-oss-20b")

    # Data / prompt
    parser.add_argument("--max_length", type=int, default=384)
    parser.add_argument("--balance_train", action="store_true", help="Oversample lớp thiểu số trong train set")

    # Training
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)

    # LoRA / QLoRA
    parser.add_argument("--load_in_4bit", action="store_true", default=True)
    parser.add_argument("--no_4bit", dest="load_in_4bit", action="store_false")
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--target_modules", default="all-linear",
                        help='Dùng "all-linear" hoặc danh sách cách nhau bởi dấu phẩy')

    # Performance
    parser.add_argument("--attn_implementation", default="auto",
                        help='auto | eager | sdpa | flash_attention_2')
    parser.add_argument("--logging_steps", type=int, default=10)
    args = parser.parse_args()

    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("GPT-OSS QLoRA ADVANCED - ViClickbait2025")
    print("=" * 80)
    print(json.dumps(vars(args), ensure_ascii=False, indent=2))

    if torch.cuda.is_available():
        print("\nGPU:", torch.cuda.get_device_name(0))
        print("BF16 supported:", torch.cuda.is_bf16_supported())
    else:
        print("\n[WARN] Không có GPU. GPT-OSS-20B gần như không khả thi trên CPU.")

    # 1. Data
    train_df, val_df, test_df = read_split_csv(args.data_dir)
    print(f"\nSplit gốc: Train={len(train_df)} Val={len(val_df)} Test={len(test_df)}")
    print("Train label counts:", train_df["label_id"].value_counts().sort_index().to_dict())

    if args.balance_train:
        train_df = balance_binary_train(train_df, seed=args.seed)
        print("Train sau oversampling:", len(train_df))
        print("Balanced label counts:", train_df["label_id"].value_counts().sort_index().to_dict())

    # 2. Tokenizer and tokenized dataset
    print(f"\nNạp tokenizer: {args.model_name}")
    tokenizer = load_tokenizer(args.model_name)

    print("Tokenizing...")
    train_records = format_and_tokenize(train_df, tokenizer, args.max_length)
    val_records = format_and_tokenize(val_df, tokenizer, args.max_length)

    train_ds = Dataset.from_list(train_records)
    val_ds = Dataset.from_list(val_records)
    collator = PromptResponseCollator(pad_token_id=tokenizer.pad_token_id)

    # 3. Model + LoRA
    print(f"\nNạp model: {args.model_name}")
    model = load_gptoss_model(args)
    model = build_lora_model(model, args)

    # Sync special tokens
    for cfg in filter(None, [model.config, getattr(model, "generation_config", None)]):
        cfg.pad_token_id = tokenizer.pad_token_id
        cfg.eos_token_id = tokenizer.eos_token_id
        if tokenizer.bos_token_id is not None:
            cfg.bos_token_id = tokenizer.bos_token_id

    # 4. TrainingArguments
    steps_per_epoch = max(1, len(train_ds) // max(1, args.batch_size * args.grad_accum))
    warmup_steps = int(args.warmup_ratio * steps_per_epoch * args.epochs)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        warmup_steps=warmup_steps,
        weight_decay=args.weight_decay,
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        logging_steps=args.logging_steps,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=0,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        optim="paged_adamw_8bit",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        processing_class=tokenizer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
    )

    # Save config trước khi train
    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    # 5. Train
    print("\n" + "=" * 80)
    print("BẮT ĐẦU FINE-TUNING GPT-OSS-20B BẰNG QLoRA")
    print(f"Effective batch size = {args.batch_size * args.grad_accum}")
    print(f"LoRA r={args.lora_r}, alpha={args.lora_alpha}, dropout={args.lora_dropout}")
    print(f"LR={args.lr}, epochs={args.epochs}, max_length={args.max_length}")
    print("=" * 80)

    start = time.time()
    trainer.train()
    train_seconds = time.time() - start

    # 6. Save final adapter + tokenizer
    final_adapter_dir = output_dir / "final_adapter"
    trainer.save_model(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))

    adapter_config = {
        "base_model_id": args.model_name,
        "adapter_path": str(final_adapter_dir),
        "label_map": ID2LABEL,
        "prompt_template": PROMPT_TEMPLATE,
        "label_text": LABEL_TEXT,
        "max_length": args.max_length,
        "method": "gptoss_qlora_generative_sft_logprob_scoring",
    }
    with open(final_adapter_dir / "viclickbait_adapter_config.json", "w", encoding="utf-8") as f:
        json.dump(adapter_config, f, ensure_ascii=False, indent=2)

    # 7. Evaluate test
    print("\n" + "=" * 80)
    print("ĐÁNH GIÁ TRÊN TEST SET")
    print("=" * 80)
    test_eval = evaluate_by_scoring(model, tokenizer, test_df, args.max_length, desc="Test scoring")
    print(test_eval["classification_report"])
    print("Accuracy :", f"{test_eval['accuracy']:.4f}")
    print("F1 Macro :", f"{test_eval['f1_macro']:.4f}")
    print("Precision:", f"{test_eval['precision']:.4f}")
    print("Recall   :", f"{test_eval['recall']:.4f}")

    results = {
        "model": args.model_name,
        "method": "GPT-OSS QLoRA Generative SFT + log-probability scoring",
        "train_seconds": train_seconds,
        "train_minutes": train_seconds / 60,
        "split_sizes": {"train_original": int(len(read_split_csv(args.data_dir)[0])), "train_used": int(len(train_df)), "val": int(len(val_df)), "test": int(len(test_df))},
        "config": vars(args),
        "metrics": {k: v for k, v in test_eval.items() if k not in ["labels", "preds", "prob_non_clickbait", "prob_clickbait", "score_non_clickbait", "score_clickbait"]},
    }

    with open(output_dir / "test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    pred_df = test_df.copy()
    pred_df["pred_label_id"] = test_eval["preds"]
    pred_df["pred_label"] = [ID2LABEL[int(x)] for x in test_eval["preds"]]
    pred_df["prob_non_clickbait"] = test_eval["prob_non_clickbait"]
    pred_df["prob_clickbait"] = test_eval["prob_clickbait"]
    pred_df["score_non_clickbait"] = test_eval["score_non_clickbait"]
    pred_df["score_clickbait"] = test_eval["score_clickbait"]
    pred_df.to_csv(output_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    save_plots(output_dir, trainer, test_eval["labels"], test_eval["preds"])

    print("\nĐã lưu:")
    print(" - Adapter:", final_adapter_dir)
    print(" - Results:", output_dir / "test_results.json")
    print(" - Predictions:", output_dir / "test_predictions.csv")
    print(" - Confusion matrix:", output_dir / "confusion_matrix.png")
    print(" - Training curves:", output_dir / "training_curves.png")


if __name__ == "__main__":
    main()
