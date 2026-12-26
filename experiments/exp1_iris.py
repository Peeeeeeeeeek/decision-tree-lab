"""实验一：手写决策树（ID3 / 信息增益）做鸢尾花 Iris 分类。"""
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
from src.plotting import (  # noqa: E402
    plot_confusion, plot_depth_curves, plot_gain_bars, plot_tree,
)

RESULT_DIR = ROOT / "results"

FEATURE_CN = {
    "sepal_length": "花萼长度",
    "sepal_width": "花萼宽度",
    "petal_length": "花瓣长度",
    "petal_width": "花瓣宽度",
}
CLASS_CN = {"setosa": "山鸢尾", "versicolor": "变色鸢尾", "virginica": "维吉尼亚鸢尾"}


def load_iris():
    path = ROOT / "data" / "iris.csv"
    X, y = [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            if not row:
                continue
            X.append([float(v) for v in row[:4]])
            y.append(row[4].strip())
    return X, y, header[:4]


def main():
    RESULT_DIR.mkdir(exist_ok=True)
    X, y, feature_names = load_iris()
    labels = sorted(set(y))
    X_tr, y_tr, X_te, y_te = stratified_split(X, y, test_ratio=0.3, seed=42)

    print("=" * 62)
    print("实验一：手写决策树 ID3 分类鸢尾花（Iris）")
    print("=" * 62)
    print(f"数据集：{len(X)} 条样本，{len(feature_names)} 个数值特征，{len(labels)} 个类别")
    print(f"划分  ：分层抽样，训练集 {len(X_tr)} 条 / 测试集 {len(X_te)} 条（seed=42）")
    print()

    # ---- 1. 根节点各特征的信息增益 --------------------------------------
    probe = DecisionTree(criterion="entropy").fit(X_tr, y_tr, feature_names)
    gains = probe.feature_gains(X_tr, y_tr)
    print(f"[1] 根节点信息熵 H(D) = {entropy(y_tr):.4f} bit，各特征的最大信息增益：")
    for g in gains:
        print(f"    · {FEATURE_CN[g['feature']]}：Gain = {g['gain']:.4f}（阈值 {g['threshold']:g} cm）")
    top = max(gains, key=lambda d: d["gain"])
    print(f"    => 根节点选择「{FEATURE_CN[top['feature']]}」")
    print()
    plot_gain_bars(gains, "鸢尾花数据：根节点各特征的信息增益", str(RESULT_DIR / "iris_gain_bar.png"), FEATURE_CN)

    # ---- 2. 训练 ID3 树 --------------------------------------------------
    tree = DecisionTree(criterion="entropy", max_depth=3).fit(X_tr, y_tr, feature_names)
    st = tree.stats()
    print(f"[2] 训练 ID3 决策树（信息增益，max_depth=3）：节点 {st['nodes']} 个，叶子 {st['leaves']} 个，深度 {st['depth']}")
    print(tree.export_text())
    print()

    # ---- 3. 训练/测试评估 -------------------------------------------------
    pred_tr = tree.predict(X_tr)
    pred_te = tree.predict(X_te)
    acc_tr = accuracy(y_tr, pred_tr)
    acc_te = accuracy(y_te, pred_te)
    cm = confusion_matrix(y_te, pred_te, labels)
    print(f"[3] 评估：训练集准确率 = {acc_tr:.4f}，测试集准确率 = {acc_te:.4f}")
    print(format_report(y_te, pred_te, labels))
    print()

    # ---- 4. 五折交叉验证 --------------------------------------------------
    folds = stratified_kfold_indices(y, k=5, seed=42)
    cv_scores = []
    for test_idx in folds:
        test_set = set(test_idx)
        train_idx = [i for i in range(len(y)) if i not in test_set]
        m = DecisionTree(criterion="entropy", max_depth=3).fit(
            [X[i] for i in train_idx], [y[i] for i in train_idx], feature_names)
        cv_scores.append(accuracy([y[i] for i in test_idx], m.predict([X[i] for i in test_idx])))
    cv_mean = statistics.mean(cv_scores)
    cv_std = statistics.pstdev(cv_scores)
    print("[4] 五折交叉验证（max_depth=3）：" + "  ".join(f"{s:.3f}" for s in cv_scores))
    print(f"    平均准确率 = {cv_mean:.4f} ± {cv_std:.4f}")
    print()

    # ---- 5. 三种准则 / 不同深度的对比 --------------------------------------
    print("[5] 不同划分准则与树深的对比（同一训练/测试划分）：")
    comparisons = []
    configs = [
        ("ID3（信息增益）", dict(criterion="entropy", gain_ratio=False)),
        ("C4.5（信息增益率）", dict(criterion="entropy", gain_ratio=True)),
        ("CART（Gini 指数）", dict(criterion="gini", gain_ratio=False)),
    ]
    for label, kw in configs:
        for depth in (2, 3, None):
            m = DecisionTree(max_depth=depth, **kw).fit(X_tr, y_tr, feature_names)
            a_tr = accuracy(y_tr, m.predict(X_tr))
            a_te = accuracy(y_te, m.predict(X_te))
            st_m = m.stats()
            dstr = "不限" if depth is None else str(depth)
            print(f"    · {label}  max_depth={dstr}  叶子 {st_m['leaves']} 个  训练 {a_tr:.4f}  测试 {a_te:.4f}")
            comparisons.append({"criterion": label, "max_depth": depth, "leaves": st_m["leaves"],
                                "train_acc": round(a_tr, 4), "test_acc": round(a_te, 4)})
    print()

    # ---- 6. 与 sklearn 对比 ----------------------------------------------
    sk_acc = None
    sk_agree = None
    try:
        from sklearn.tree import DecisionTreeClassifier

        sk = DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=42).fit(X_tr, y_tr)
        sk_pred = list(sk.predict(X_te))
        sk_acc = accuracy(y_te, sk_pred)
        sk_agree = sum(1 for a, b in zip(pred_te, sk_pred) if a == b) / len(y_te)
        print("[6] 与 sklearn 对比（DecisionTreeClassifier, criterion='entropy', max_depth=3）：")
        print(f"    手写树测试准确率 = {acc_te:.4f}，sklearn = {sk_acc:.4f}，测试集预测一致率 = {sk_agree:.0%}")
        print()
    except ImportError:
        print("[6] 当前环境未安装 scikit-learn，跳过库对比\n")

    # ---- 7. 深度与准确率曲线 ----------------------------------------------
    rows = []
    for d in range(1, 7):
        m = DecisionTree(criterion="entropy", max_depth=d).fit(X_tr, y_tr, feature_names)
        rows.append({"depth": d, "train_acc": round(accuracy(y_tr, m.predict(X_tr)), 4),
                     "test_acc": round(accuracy(y_te, m.predict(X_te)), 4)})
    print("[7] 树的深度与准确率：")
    for r in rows:
        print(f"    max_depth={r['depth']}  训练 {r['train_acc']:.4f}  测试 {r['test_acc']:.4f}")
    print()

    # ---- 绘图 ------------------------------------------------------------
    plot_tree(tree, "实验一 · 鸢尾花：手写 ID3 决策树（max_depth=3）", str(RESULT_DIR / "iris_tree.png"),
              feature_cn=FEATURE_CN,
              subtitle="框内：划分条件 / 节点信息熵 / 样本数；叶子：预测类别、样本数（纯度）")
    plot_confusion(cm, labels, f"鸢尾花测试集混淆矩阵（准确率 {acc_te:.1%}）",
                   str(RESULT_DIR / "iris_confusion.png"), CLASS_CN)
    plot_depth_curves(rows, str(RESULT_DIR / "iris_depth_curve.png"))

    summary = {
        "n_train": len(X_tr), "n_test": len(X_te),
        "entropy_train": round(entropy(y_tr), 4),
        "root_feature": top["feature"], "root_gain": round(top["gain"], 4),
        "acc_train": round(acc_tr, 4), "acc_test": round(acc_te, 4),
        "cv_mean": round(cv_mean, 4), "cv_std": round(cv_std, 4),
        "tree_stats": st, "confusion": cm, "labels": labels,
        "sklearn_acc": sk_acc, "sklearn_agree": sk_agree,
        "gain_items": [{"feature": g["feature"], "feature_cn": FEATURE_CN[g["feature"]],
                        "gain": round(g["gain"], 4), "threshold": g["threshold"]} for g in gains],
        "depth_rows": rows, "comparisons": comparisons,
    }
    (RESULT_DIR / "iris_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()
