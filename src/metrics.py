"""评估指标与数据集划分工具（纯标准库实现）。"""
from __future__ import annotations

import random


def accuracy(y_true, y_pred):
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    return correct / len(y_true)


def confusion_matrix(y_true, y_pred, labels):
    index = {label: i for i, label in enumerate(labels)}
    cm = [[0] * len(labels) for _ in labels]
    for t, p in zip(y_true, y_pred):
        cm[index[t]][index[p]] += 1
    return cm


def per_class_metrics(y_true, y_pred, labels):
    """每个类别的 precision / recall / f1 / support。"""
    rows = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        support = tp + fn
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"label": label, "precision": precision, "recall": recall,
                     "f1": f1, "support": support})
    return rows


def macro_f1(rows):
    return sum(r["f1"] for r in rows) / len(rows)


def format_report(y_true, y_pred, labels):
    """输出类似 sklearn classification_report 的文本表格。"""
    rows = per_class_metrics(y_true, y_pred, labels)
    acc = accuracy(y_true, y_pred)

    def fmt3(v):
        return f"{v:.3f}"

    name_width = max([len("类别")] + [len(str(l)) for l in labels])
    lines = [
        f"{'类别':<{name_width}}  {'precision':>9}  {'recall':>7}  {'f1':>7}  {'support':>8}",
        "=" * (name_width + 40),
    ]
    for r in rows:
        lines.append(
            f"{str(r['label']):<{name_width}}  {fmt3(r['precision']):>9}  {fmt3(r['recall']):>7}  "
            f"{fmt3(r['f1']):>7}  {r['support']:>8d}"
        )
    lines.append("-" * (name_width + 40))
    lines.append(f"{'accuracy':<{name_width}}  {'':>9}  {'':>7}  {fmt3(acc):>7}  {len(y_true):>8d}")
    lines.append(f"{'macro avg':<{name_width}}  {'':>9}  {'':>7}  {fmt3(macro_f1(rows)):>7}  {len(y_true):>8d}")
    return "\n".join(lines)


def stratified_split(X, y, test_ratio=0.3, seed=42):
    """按类别分层地随机划出测试集，保证每类在训练/测试中比例接近。"""
    rng = random.Random(seed)
    by_class = {}
    for i, label in enumerate(y):
        by_class.setdefault(label, []).append(i)
    train_idx, test_idx = [], []
    for label in sorted(by_class, key=str):
        idxs = by_class[label][:]
        rng.shuffle(idxs)
        n_test = max(1, int(round(len(idxs) * test_ratio)))
        test_idx.extend(idxs[:n_test])
        train_idx.extend(idxs[n_test:])
    train_idx.sort()
    test_idx.sort()
    return ([X[i] for i in train_idx], [y[i] for i in train_idx],
            [X[i] for i in test_idx], [y[i] for i in test_idx])


def stratified_kfold_indices(y, k=5, seed=42):
    """分层 k 折：返回每一折的测试集下标列表。"""
    rng = random.Random(seed)
    by_class = {}
    for i, label in enumerate(y):
        by_class.setdefault(label, []).append(i)
    folds = [[] for _ in range(k)]
    for label in sorted(by_class, key=str):
        idxs = by_class[label][:]
        rng.shuffle(idxs)
        for t, i in enumerate(idxs):
            folds[t % k].append(i)
    return folds
