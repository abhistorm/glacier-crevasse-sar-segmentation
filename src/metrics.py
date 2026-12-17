"""Segmentation metrics implemented from scratch (NumPy only)."""
from __future__ import annotations

import numpy as np


def confusion(pred: np.ndarray, truth: np.ndarray):
    pred = pred.astype(bool)
    truth = truth.astype(bool)
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth))
    tn = int(np.sum(~pred & ~truth))
    return tp, fp, fn, tn


def dice_iou_precision_recall(pred: np.ndarray, truth: np.ndarray) -> dict:
    tp, fp, fn, tn = confusion(pred, truth)
    dice = 2 * tp / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {"dice": float(dice), "iou": float(iou),
            "precision": float(precision), "recall": float(recall),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC-AUC via the Mann-Whitney rank statistic (ties averaged)."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1).astype(bool)
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0   # average 1-based rank
        i = j + 1
    rank_sum_pos = ranks[labels].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """PR-AUC as average precision (step interpolation)."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1).astype(bool)
    n_pos = int(labels.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    tp = np.cumsum(sorted_labels)
    precision = tp / np.arange(1, len(labels) + 1)
    return float(np.sum(precision[sorted_labels]) / n_pos)


def roc_curve(scores: np.ndarray, labels: np.ndarray, n_points: int = 200):
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1).astype(bool)
    thresholds = np.quantile(scores, np.linspace(0, 1, n_points))
    thresholds = np.unique(thresholds)[::-1]
    n_pos = max(int(labels.sum()), 1)
    n_neg = max(len(labels) - int(labels.sum()), 1)
    tpr, fpr = [0.0], [0.0]
    for t in thresholds:
        pred = scores >= t
        tpr.append(float(np.sum(pred & labels)) / n_pos)
        fpr.append(float(np.sum(pred & ~labels)) / n_neg)
    tpr.append(1.0)
    fpr.append(1.0)
    return np.array(fpr), np.array(tpr)


def pr_curve(scores: np.ndarray, labels: np.ndarray, n_points: int = 200):
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1).astype(bool)
    thresholds = np.quantile(scores, np.linspace(0, 1, n_points))
    thresholds = np.unique(thresholds)[::-1]
    n_pos = max(int(labels.sum()), 1)
    recall, precision = [0.0], [1.0]
    for t in thresholds:
        pred = scores >= t
        tp = int(np.sum(pred & labels))
        fp = int(np.sum(pred & ~labels))
        recall.append(tp / n_pos)
        precision.append(tp / max(tp + fp, 1))
    return np.array(recall), np.array(precision)


def best_threshold_dice(prob_maps, masks, grid=None):
    """Pick the probability threshold maximising pooled Dice."""
    if grid is None:
        grid = np.linspace(0.1, 0.9, 33)
    best_t, best_dice = 0.5, -1.0
    for t in grid:
        tp = fp = fn = 0
        for prob, mask in zip(prob_maps, masks):
            c = dice_iou_precision_recall(prob >= t, mask)
            tp += c["tp"]; fp += c["fp"]; fn += c["fn"]
        dice = 2 * tp / max(2 * tp + fp + fn, 1)
        if dice > best_dice:
            best_t, best_dice = float(t), float(dice)
    return best_t, best_dice
