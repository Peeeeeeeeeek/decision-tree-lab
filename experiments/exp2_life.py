"""实验二：生活场景——「今晚去不去操场跑步？」（自己整理的模拟小数据集）。"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decision_tree import DecisionTree, entropy  # noqa: E402
from src.metrics import (  # noqa: E402
    accuracy, confusion_matrix, format_report, stratified_kfold_indices, stratified_split,
)
from src.plotting import plot_confusion, plot_gain_bars, plot_tree  # noqa: E402

RESULT_DIR = ROOT / "results"
FEATURES = ["天气", "气温", "空气质量AQI"]
TARGET = "是否跑步"


def load_data():
    path = ROOT / "data" / "run_weather.csv"
    X, y = [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            X.append([row["天气"].strip(), float(row["气温"]), float(row["空气质量AQI"])])
            y.append(row[TARGET].strip())
    return X, y


def main(max_depth=3, min_samples_leaf=4):
    RESULT_DIR.mkdir(exist_ok=True)
    X, y = load_data()
    labels = ["是", "否"]
    X_tr, y_tr, X_te, y_te = stratified_split(X, y, test_ratio=0.3, seed=42)

    yes, no = y.count("是"), y.count("否")
    print("=" * 62)
    print("实验二：生活场景——今晚去不去操场跑步？")
    print("=" * 62)
    print(f"数据集：{len(X)} 条记录 × {len(FEATURES)} 个特征（天气 / 气温 / 空气质量AQI）")
    print(f"标签  ：是否跑步 → 是 {yes} 条，否 {no} 条")
    print(f"划分  ：分层抽样，训练集 {len(X_tr)} 条 / 测试集 {len(X_te)} 条（seed=42）")
    print("数据来源：tools/make_life_data.py 按生活规则模拟生成，含约 2% 反常记录（噪声）")
    print()

    # ---- 1. 根节点信息增益 ----------------------------------------------
    probe = DecisionTree(criterion="entropy").fit(X_tr, y_tr, FEATURES)
    gains = probe.feature_gains(X_tr, y_tr)
    print(f"[1] 根节点信息熵 H(D) = {entropy(y_tr):.4f} bit，各特征的最大信息增益：")
    for g in gains:
        if g["threshold"] is not None:
            print(f"    · {g['feature']}：Gain = {g['gain']:.4f}（阈值 {g['threshold']:g}）")
        else:
            print(f"    · {g['feature']}：Gain = {g['gain']:.4f}（类别特征，多路划分）")
    top = max(gains, key=lambda d: d["gain"])
    print(f"    => 根节点选择「{top['feature']}」")
    print()
    plot_gain_bars(gains, "跑步决策数据：根节点各特征的信息增益", str(RESULT_DIR / "life_gain_bar.png"))

    # ---- 2. 训练树 -------------------------------------------------------
    tree = DecisionTree(criterion="entropy", max_depth=max_depth,
                        min_samples_leaf=min_samples_leaf).fit(X_tr, y_tr, FEATURES)
    st = tree.stats()
    print(f"[2] 训练 ID3 决策树（信息增益，max_depth={max_depth}，min_samples_leaf={min_samples_leaf}）："
          f"节点 {st['nodes']} 个，叶子 {st['leaves']} 个，深度 {st['depth']}")
    print(tree.export_text())
    print()

    # ---- 3. 评估 ---------------------------------------------------------
    pred_tr = tree.predict(X_tr)
    pred_te = tree.predict(X_te)
    acc_tr, acc_te = accuracy(y_tr, pred_tr), accuracy(y_te, pred_te)
    cm = confusion_matrix(y_te, pred_te, labels)
    print(f"[3] 评估：训练集准确率 = {acc_tr:.4f}，测试集准确率 = {acc_te:.4f}")
    print(format_report(y_te, pred_te, labels))
    print()

    # ---- 4. 新场景预测 ---------------------------------------------------
    print("[4] 用训练好的树预测几个新场景：")
    cases = [
        ("周日傍晚", ["晴", 22, 68], "晴，22℃，AQI 68"),
        ("周日上午", ["多云", 16, 135], "多云，16℃，AQI 135"),
        ("雨天午后", ["小雨", 20, 40], "小雨，20℃，AQI 40"),
    ]
    predictions = []
    for name, row, desc in cases:
        pred = tree.predict([row])[0]
        proba = tree.predict_proba(row)
        conf = proba.get(pred, 0.0)
        action = "去跑步" if pred == "是" else "不去跑步"
        print(f"    · {name}（{desc}）→ 预测：{action}（置信度 {conf:.0%}）")
        predictions.append({"name": name, "desc": desc, "pred": pred, "conf": conf})
    print()

    # ---- 5. 五折交叉验证 --------------------------------------------------
    folds = stratified_kfold_indices(y, k=5, seed=42)
    cv_scores = []
    for test_idx in folds:
        test_set = set(test_idx)
        train_idx = [i for i in range(len(y)) if i not in test_set]
        m = DecisionTree(criterion="entropy", max_depth=max_depth,
                         min_samples_leaf=min_samples_leaf).fit(
            [X[i] for i in train_idx], [y[i] for i in train_idx], FEATURES)
        cv_scores.append(accuracy([y[i] for i in test_idx], m.predict([X[i] for i in test_idx])))
    cv_mean = statistics.mean(cv_scores)
    cv_std = statistics.pstdev(cv_scores)
    print("[5] 五折交叉验证：" + "  ".join(f"{s:.3f}" for s in cv_scores))
    print(f"    平均准确率 = {cv_mean:.4f} ± {cv_std:.4f}")
    print()

    # ---- 绘图 ------------------------------------------------------------
    plot_tree(tree, f"实验二 · 生活场景：去不去操场跑步（max_depth={max_depth}）", str(RESULT_DIR / "life_tree.png"),
              feature_cn={"空气质量AQI": "AQI"},
              subtitle="特征：天气（类别）/ 气温（℃）/ AQI；叶子颜色按预测类别区分")

    plot_confusion(cm, labels, f"跑步决策测试集混淆矩阵（准确率 {acc_te:.1%}）",
                   str(RESULT_DIR / "life_confusion.png"), {"是": "去跑步", "否": "不去跑步"},
                   subtitle=None, size=4.4)

    summary = {
        "n_train": len(X_tr), "n_test": len(X_te), "yes": yes, "no": no,
        "max_depth": max_depth, "min_samples_leaf": min_samples_leaf,
        "entropy_train": round(entropy(y_tr), 4),
        "root_feature": top["feature"], "root_gain": round(top["gain"], 4),
        "acc_train": round(acc_tr, 4), "acc_test": round(acc_te, 4),
        "cv_mean": round(cv_mean, 4), "cv_std": round(cv_std, 4),
        "tree_stats": st, "confusion": cm, "labels": labels,
        "gain_items": [{"feature": g["feature"], "feature_cn": g["feature"],
                        "gain": round(g["gain"], 4), "threshold": g["threshold"]} for g in gains],
        "predictions": predictions,
    }
    (RESULT_DIR / "life_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()
