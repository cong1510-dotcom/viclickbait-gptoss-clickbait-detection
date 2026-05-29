#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tiện ích đọc và chuẩn hóa dữ liệu ViClickbait2025."""
from pathlib import Path
import json
import random
from typing import Tuple
import numpy as np
import pandas as pd

TEXT_CANDIDATES = ["text", "title", "headline", "content", "sentence", "clean_text", "news_title"]
LABEL_CANDIDATES = ["label_id", "label", "target", "clickbait", "is_clickbait", "class"]
ID2LABEL = {0: "Không clickbait", 1: "Clickbait"}
LABEL2ID = {v:k for k,v in ID2LABEL.items()}


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def normalize_columns(df: pd.DataFrame, name: str = "df") -> pd.DataFrame:
    df = df.copy()
    if "text" not in df.columns:
        found = next((c for c in TEXT_CANDIDATES if c in df.columns), None)
        if not found:
            raise ValueError(f"{name} không có cột text. Cột hiện có: {list(df.columns)}")
        df = df.rename(columns={found: "text"})
    if "label_id" not in df.columns:
        found = next((c for c in LABEL_CANDIDATES if c in df.columns), None)
        if not found:
            raise ValueError(f"{name} không có cột label_id. Cột hiện có: {list(df.columns)}")
        df = df.rename(columns={found: "label_id"})

    df["text"] = df["text"].fillna("").astype(str).str.strip()
    if df["label_id"].dtype == "object":
        mapping = {
            "0":0,"non-clickbait":0,"non_clickbait":0,"not clickbait":0,"không clickbait":0,"khong clickbait":0,"normal":0,"false":0,
            "1":1,"clickbait":1,"cb":1,"true":1
        }
        df["label_id"] = df["label_id"].astype(str).str.lower().str.strip().map(lambda x: mapping.get(x, x))
    df["label_id"] = df["label_id"].astype(int)
    df = df[df["text"].str.len() > 0].copy()
    df = df[df["label_id"].isin([0,1])].copy()
    return df[["text","label_id"]].reset_index(drop=True)


def read_splits(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = Path(data_dir)
    train = normalize_columns(pd.read_csv(d / "train.csv"), "train")
    val = normalize_columns(pd.read_csv(d / "val.csv"), "val")
    test = normalize_columns(pd.read_csv(d / "test.csv"), "test")
    return train, val, test


def balance_binary_train(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    counts = df["label_id"].value_counts().sort_index()
    if len(counts) < 2:
        return df.sample(frac=1, random_state=seed).reset_index(drop=True)
    max_count = int(counts.max())
    parts = []
    for label in [0,1]:
        sub = df[df["label_id"] == label]
        if len(sub) < max_count:
            sub = sub.sample(n=max_count, replace=True, random_state=seed)
        parts.append(sub)
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
