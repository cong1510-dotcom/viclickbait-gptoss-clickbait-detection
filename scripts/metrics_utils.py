#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

ID2LABEL = {0: "Không clickbait", 1: "Clickbait"}


def compute_binary_metrics(y_true, y_pred, y_prob_clickbait=None):
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_clickbait": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_clickbait": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_clickbait": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "classification_report": classification_report(y_true, y_pred, target_names=[ID2LABEL[0], ID2LABEL[1]], digits=4, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    return metrics


def save_confusion_matrix(y_true, y_pred, out_path, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,5))
    plt.imshow(cm)
    plt.title(title)
    plt.xticks([0,1], ["Không CB", "Clickbait"])
    plt.yticks([0,1], ["Không CB", "Clickbait"])
    plt.xlabel("Dự đoán")
    plt.ylabel("Thực tế")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i,j]), ha="center", va="center")
    plt.colorbar()
    plt.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_metric_bar(df, out_path, title="So sánh mô hình"):
    d = df.copy()
    labels = d["model"].tolist()
    acc = d["accuracy"].astype(float).tolist()
    f1 = d["f1_macro"].astype(float).tolist()
    x = np.arange(len(labels))
    width = 0.36
    plt.figure(figsize=(max(10, len(labels)*1.4), 5))
    plt.bar(x - width/2, acc, width, label="Accuracy")
    plt.bar(x + width/2, f1, width, label="F1 Macro")
    plt.xticks(x, labels, rotation=20, ha="right")
    plt.ylim(0, 1)
    plt.ylabel("Score")
    plt.title(title)
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()
