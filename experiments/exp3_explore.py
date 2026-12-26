"""实验三（探索）：树深越深，分类效果与训练开销如何变化。

对鸢尾花与生活场景两个数据集，扫描 max_depth = 1..8，记录：
  - 叶子数、节点数（模型复杂度）
  - 训练集 / 测试集准确率
  - 五折交叉验证准确率
  - 单次拟合耗时（重复多次取平均，毫秒）
结果写入 results/explore_summary.json，并绘制 explore_*.png。
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decision_tree import DecisionTree  # noqa: E402
from src.metrics import accuracy, stratified_kfold_indices, stratified_split  # noqa: E402
from src.plotting import plot_explore_iris, plot_explore_life  # noqa: E402

RESULT_DIR = ROOT / "results"
FEATURES_LIFE = ["天气", "气温", "空气质量AQI"]


def load_iris():
    import csv
    X, y = [], []
    with open(ROOT / "data" / "iris.csv", newline="", encoding="utf-8-sig") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            if row:
                X.append([float(v) for v in row[:4]])
                y.append(row[4].strip())
    return X, y, ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def load_life():
    import csv
    X, y = [], []
    with open(ROOT / "data" / "run_weather.csv", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            X.append([row["天气"].strip(), float(row["气温"]), float(row["空气质量AQI"])])
            y.append(row["是否跑步"].strip())
    return X, y, FEATURES_LIFE


def time_fit(make_tree, X, y, features, batches=11, per_batch=40):
    """先预热，再重复拟合多批，每批取平均单次耗时，最后取中位数（毫秒）。"""
    model = None
    for _ in range(20):
        model = make_tree().fit(X, y, features)
    batch_times = []
    for _ in range(batches):
        t0 = time.perf_counter()
        for _ in range(per_batch):
            model = make_tree().fit(X, y, features)
        batch_times.append((time.perf_counter() - t0) / per_batch * 1000)
    return round(statistics.median(batch_times), 3), model


def sweep(name, X, y, features, depths, split_seed=42, min_leaf=1, max_leaf=None):
    X_tr, y_tr, X_te, y_te = stratified_split(X, y, test_ratio=0.3, seed=split_seed)
    folds = stratified_kfold_indices(y, k=5, seed=42)
    rows = []
    for d in depths:
        make = lambda: DecisionTree(criterion="entropy", max_depth=d, min_samples_leaf=min_leaf)
        ms, m = time_fit(make, X_tr, y_tr, features)
        st = m.stats()
        train_acc = accuracy(y_tr, m.predict(X_tr))
        test_acc = accuracy(y_te, m.predict(X_te))
        cv = []
        for test_idx in folds:
            ts = set(test_idx)
            tri = [i for i in range(len(y)) if i not in ts]
            mm = make().fit([X[i] for i in tri], [y[i] for i in tri], features)
            cv.append(accuracy([y[i] for i in test_idx], mm.predict([X[i] for i in test_idx])))
        rows.append({
            "depth": d, "nodes": st["nodes"], "leaves": st["leaves"],
            "train_acc": round(train_acc, 4), "test_acc": round(test_acc, 4),
            "cv_mean": round(statistics.mean(cv), 4), "cv_std": round(statistics.pstdev(cv), 4),
            "time_ms": ms, "n_train": len(X_tr),
        })
    return rows


def main(max_depth_cap=8):
    RESULT_DIR.mkdir(exist_ok=True)
    print("=" * 62)
    print("实验三（探索）：树深越深，效果与开销如何变化？")
    print("=" * 62)

    X, y, f_iris = load_iris()
    life_X, life_y, f_life = load_life()

    iris_rows = sweep("iris", X, y, f_iris, depths=range(1, max_depth_cap + 1), min_leaf=1)
    life_rows = sweep("life", life_X, life_y, f_life, depths=range(1, max_depth_cap + 1), min_leaf=4)

    print("\n[鸢尾花] max_depth 1..%d（训练 105 / 测试 45）" % max_depth_cap)
    print("深度 | 节点 | 叶子 | 训练准确率 | 测试准确率 | 五折CV | 拟合耗时(ms)")
    for r in iris_rows:
        print(f"  {r['depth']}  |  {r['nodes']:>2}  |  {r['leaves']:>2}  |   {r['train_acc']:.4f}   |   {r['test_acc']:.4f}   | {r['cv_mean']:.4f} |  {r['time_ms']:.3f}")

    print("\n[跑步生活场景] max_depth 1..%d（训练 84 / 测试 36，min_samples_leaf=4）" % max_depth_cap)
    print("深度 | 节点 | 叶子 | 训练准确率 | 测试准确率 | 五折CV | 拟合耗时(ms)")
    for r in life_rows:
        print(f"  {r['depth']}  |  {r['nodes']:>2}  |  {r['leaves']:>2}  |   {r['train_acc']:.4f}   |   {r['test_acc']:.4f}   | {r['cv_mean']:.4f} |  {r['time_ms']:.3f}")
    print("\n注：拟合耗时为单次 fit 的耗时（预热后 11 批 × 40 次，取批次均值的中位数），只反映同一台机器上的相对变化。")

    plot_explore_iris(iris_rows, str(RESULT_DIR / "explore_iris.png"))
    plot_explore_life(life_rows, str(RESULT_DIR / "explore_life.png"))

    summary = {"iris": iris_rows, "life": life_rows}
    (RESULT_DIR / "explore_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                     encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()
