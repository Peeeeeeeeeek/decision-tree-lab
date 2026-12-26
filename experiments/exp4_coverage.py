"""实验四（探索）：训练集覆盖不足时，决策树会不会「看不见」关键信息。

现象来自课程网站的「影评情感分类」playground：词袋特征只含训练集里出现过的词。
如果训练集很小，没出现过的词根本不会成为特征列——测试时遇到这些词，
模型不是判错，而是压根看不见。

本实验做两件事：
  1) 影评词袋（data/reviews.csv）：每类训练样本数 k 从小到大，
     观察「训练词表对情感词的覆盖率」「测试样本含未见情感词的比例」
     与「整体 / 证据完整 / 证据缺失 三档准确率」的关系。
  2) 生活场景（data/run_weather.csv）：训练集里剔除「小雨」这一类别取值，
     看测试时遇到没见过的天气值会发生什么（_descend 会回退到该节点多数类）；
     顺带试一下数值特征的范围外推（AQI 上限）。

结果写入 results/coverage_summary.json，图表为 results/coverage_*.png。
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decision_tree import DecisionTree  # noqa: E402
from src.metrics import accuracy, stratified_split  # noqa: E402
from src.plotting import plot_coverage_reviews, plot_unseen_life  # noqa: E402

RESULT_DIR = ROOT / "results"

POS = ["精彩", "动人", "深刻", "流畅", "幽默", "新颖"]
NEG = ["拖沓", "单调", "混乱", "尴尬", "俗套", "冗长"]
NEUTRAL = ["剧情", "演员", "画面", "配乐", "节奏", "故事", "导演", "结尾"]
EMO_WORDS = set(POS) | set(NEG)

K_LIST = [4, 6, 8, 10, 12, 16, 20, 30, 40, 60]   # 每类训练样本数
SEEDS = [42, 7, 2026, 1, 2, 3, 11, 23, 101, 202, 88, 777]
FEATS_LIFE = ["天气", "气温", "空气质量AQI"]


# ----------------------------------------------------------------------------
# 影评词袋
# ----------------------------------------------------------------------------
def load_reviews():
    import csv
    texts, labels = [], []
    with open(ROOT / "data" / "reviews.csv", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            texts.append(row["words"].split())
            labels.append(row["label"].strip())
    return texts, labels


def build_features(train_texts, eval_texts):
    """词表只由训练集决定；没在训练集出现过的词不会成为特征列。"""
    vocab = sorted({w for t in train_texts for w in t})
    def vec(t):
        s = set(t)
        return [1 if w in s else 0 for w in vocab]
    return vocab, [vec(t) for t in train_texts], [vec(t) for t in eval_texts]


def sample_train(texts, labels, k, seed):
    """从训练池中按类各抽 k 条。"""
    import random
    rng = random.Random(seed)
    picked = []
    for cls in ("正面", "负面"):
        idx = [i for i, v in enumerate(labels) if v == cls]
        picked += idx if k >= len(idx) else rng.sample(idx, k)
    picked.sort()
    return [texts[i] for i in picked], [labels[i] for i in picked]


def evaluate_reviews(train_texts, train_labels, test_texts, test_labels, max_depth=4):
    vocab, Xtr, Xte = build_features(train_texts, test_texts)
    model = DecisionTree(criterion="entropy", max_depth=max_depth).fit(Xtr, train_labels, vocab)
    pred = model.predict(Xte)
    vocab_set = set(vocab)

    covered_emo = vocab_set & EMO_WORDS
    coverage = len(covered_emo) / len(EMO_WORDS)

    missing = [bool((set(t) & EMO_WORDS) - vocab_set) for t in test_texts]
    idx_missing = [i for i, m in enumerate(missing) if m]
    idx_complete = [i for i, m in enumerate(missing) if not m]

    def sub_acc(idx):
        if not idx:
            return None
        return accuracy([test_labels[i] for i in idx], [pred[i] for i in idx])

    used = set()
    stack = [model.root]
    while stack:
        node = stack.pop()
        if node.is_leaf:
            continue
        used.add(node.feature_name)
        stack.extend(node.children.values())

    return {
        "acc": accuracy(test_labels, pred),
        "coverage": round(coverage, 4),
        "missing_ratio": round(len(idx_missing) / len(test_texts), 4),
        "acc_complete": sub_acc(idx_complete),
        "acc_missing": sub_acc(idx_missing),
        "n_missing": len(idx_missing),
        "vocab_size": len(vocab),
        "leaves": model.stats()["leaves"],
        "used_words": sorted(used),
        "model": model,
        "vocab": vocab,
        "pred": pred,
        "missing": missing,
    }


def mean_or_none(vals):
    vals = [v for v in vals if v is not None]
    return round(statistics.mean(vals), 4) if vals else None


def std_or_none(vals):
    vals = [v for v in vals if v is not None]
    return round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0


def run_reviews():
    texts, labels = load_reviews()
    tr_pool_t, tr_pool_y, te_t, te_y = stratified_split(texts, labels, 0.5, seed=42)
    print(f"[影评词袋] 训练池 {len(tr_pool_t)} 条（每类 {len(tr_pool_t)//2}） / 测试集 {len(te_t)} 条")
    print("每类k | 训练词数 | 情感词覆盖 | 证据缺失比例 | 整体准确率 | 证据完整 | 证据缺失 | 叶子")
    rows = []
    for k in K_LIST:
        runs = []
        for seed in SEEDS:
            tr_t, tr_y = sample_train(tr_pool_t, tr_pool_y, k, seed)
            runs.append(evaluate_reviews(tr_t, tr_y, te_t, te_y))
        # 把多个种子下的预测池化后再算分档准确率，避免小样本子集波动过大
        pool_y = te_y * len(runs)
        pool_pred = [p for r in runs for p in r["pred"]]
        pool_missing = [m for r in runs for m in r["missing"]]
        acc_all = accuracy(pool_y, pool_pred)
        idx_c = [i for i, m in enumerate(pool_missing) if not m]
        idx_m = [i for i, m in enumerate(pool_missing) if m]
        acc_c = accuracy([pool_y[i] for i in idx_c], [pool_pred[i] for i in idx_c]) if idx_c else None
        acc_m = (accuracy([pool_y[i] for i in idx_m], [pool_pred[i] for i in idx_m])
                 if len(idx_m) >= 50 else None)   # 缺失样本少于 50 条时该档不再单独统计
        row = {
            "k": k,
            "coverage": round(mean_or_none([r["coverage"] for r in runs]), 4),
            "missing_ratio": round(mean_or_none([r["missing_ratio"] for r in runs]), 4),
            "acc_mean": round(acc_all, 4),
            "acc_std": std_or_none([r["acc"] for r in runs]),
            "acc_complete_mean": round(acc_c, 4) if acc_c is not None else None,
            "acc_missing_mean": round(acc_m, 4) if acc_m is not None else None,
            "n_missing_pool": len(idx_m),
            "vocab_size": round(statistics.mean([r["vocab_size"] for r in runs]), 1),
            "leaves": round(statistics.mean([r["leaves"] for r in runs]), 1),
        }
        rows.append(row)
        def f(v):
            return "  --  " if v is None else f"{v:.4f}"
        print(f"  {k:>2}  |   {row['vocab_size']:>5}   |   {row['coverage']:.2f}    |    {row['missing_ratio']:.2f}     |"
              f"  {f(row['acc_mean'])}   | {f(row['acc_complete_mean'])} | {f(row['acc_missing_mean'])} | {row['leaves']:.1f}")

    # ---- 典型样例：每类 8 条时，树只学会了哪几个词、哪些样本因缺词被判错 ----
    tr_t, tr_y = sample_train(tr_pool_t, tr_pool_y, 8, 42)
    case = evaluate_reviews(tr_t, tr_y, te_t, te_y)
    model, vocab = case["model"], case["vocab"]
    print("\n[典型样例] 每类 8 条（seed=42）")
    print("训练词表共 %d 个词，树实际用到的词：%s" % (len(vocab), "、".join(case["used_words"])))
    print(model.export_text())
    unseen_emo = sorted(EMO_WORDS - set(vocab))
    print("训练词表里没有的情感词：%s" % ("、".join(unseen_emo) if unseen_emo else "无"))
    wrong_missing = [i for i, m in enumerate(case["missing"])
                     if m and case["pred"][i] != te_y[i]]
    examples = []
    for i in wrong_missing[:3]:
        ex = {
            "words": " ".join(te_t[i]),
            "true": te_y[i],
            "pred": case["pred"][i],
            "unseen_in_sample": sorted((set(te_t[i]) & EMO_WORDS) - set(vocab)),
        }
        examples.append(ex)
        print(f"  · 「{ex['words']}」 真实 {ex['true']} → 预测 {ex['pred']}（未见情感词：{'、'.join(ex['unseen_in_sample'])}）")
    print(f"  该配置整体准确率 {case['acc']:.4f}，证据缺失样本 {case['n_missing']}/{len(te_t)} 条，其中被判错 {len(wrong_missing)} 条")
    case_info = {
        "k": 8, "seed": 42,
        "vocab_size": len(vocab),
        "used_words": case["used_words"],
        "unseen_emo": unseen_emo,
        "acc": round(case["acc"], 4),
        "missing_ratio": case["missing_ratio"],
        "wrong_missing": len(wrong_missing),
        "n_missing": case["n_missing"],
        "examples": examples,
    }
    return rows, case_info


# ----------------------------------------------------------------------------
# 生活场景：未知类别取值 / 数值外推
# ----------------------------------------------------------------------------
def load_life():
    import csv
    X, y = [], []
    with open(ROOT / "data" / "run_weather.csv", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            X.append([row["天气"].strip(), float(row["气温"]), float(row["空气质量AQI"])])
            y.append(row["是否跑步"].strip())
    return X, y


def run_life():
    X, y = load_life()
    Xtr, ytr, Xte, yte = stratified_split(X, y, 0.3, seed=42)
    params = dict(criterion="entropy", max_depth=3, min_samples_leaf=4)

    base = DecisionTree(**params).fit(Xtr, ytr, FEATS_LIFE)
    base_pred = base.predict(Xte)
    base_acc = accuracy(yte, base_pred)

    n_rain_test = sum(1 for r in Xte if r[0] == "小雨")
    print(f"\n[生活场景] 训练 {len(Xtr)} / 测试 {len(Xte)}（其中小雨 {n_rain_test} 条）")
    print(f"完整训练集：整体准确率 {base_acc:.4f}")

    # (1) 训练集里从来没有「小雨」这一类
    Xtr2, ytr2 = zip(*[(x, t) for x, t in zip(Xtr, ytr) if x[0] != "小雨"])
    Xtr2, ytr2 = list(Xtr2), list(ytr2)
    m2 = DecisionTree(**params).fit(Xtr2, ytr2, FEATS_LIFE)
    p2 = m2.predict(Xte)
    rain_idx = [i for i, r in enumerate(Xte) if r[0] == "小雨"]
    other_idx = [i for i, r in enumerate(Xte) if r[0] != "小雨"]
    rain_acc = accuracy([yte[i] for i in rain_idx], [p2[i] for i in rain_idx])
    other_acc = accuracy([yte[i] for i in other_idx], [p2[i] for i in other_idx])
    all_acc = accuracy(yte, p2)
    from collections import Counter
    rain_pred_dist = Counter(p2[i] for i in rain_idx)
    root2 = m2.root.feature_name
    gains2 = {g["feature"]: round(g["gain"], 4) for g in m2.feature_gains(Xtr2, ytr2)}
    print(f"  剔除小雨后根节点变为「{root2}」，根节点各特征增益 {gains2}")
    print(f"训练集剔除「小雨」（剩 {len(Xtr2)} 条）：整体 {all_acc:.4f}；"
          f"小雨子集 {rain_acc:.4f}（预测分布 {dict(rain_pred_dist)}）；无雨子集 {other_acc:.4f}")

    # (2) 数值外推：训练集只见过 AQI <= 110
    keep = [i for i, r in enumerate(Xtr) if r[2] <= 110]
    Xtr3 = [Xtr[i] for i in keep]
    ytr3 = [ytr[i] for i in keep]
    m3 = DecisionTree(**params).fit(Xtr3, ytr3, FEATS_LIFE)
    p3 = m3.predict(Xte)
    hi_idx = [i for i, r in enumerate(Xte) if r[2] > 110]
    lo_idx = [i for i, r in enumerate(Xte) if r[2] <= 110]
    hi_acc = accuracy([yte[i] for i in hi_idx], [p3[i] for i in hi_idx]) if hi_idx else None
    lo_acc = accuracy([yte[i] for i in lo_idx], [p3[i] for i in lo_idx]) if lo_idx else None
    base_hi_acc = accuracy([yte[i] for i in hi_idx], [base_pred[i] for i in hi_idx]) if hi_idx else None
    print(f"  对照：完整训练集在 AQI>110 子集上的准确率为 {base_hi_acc}")
    print(f"训练集只保留 AQI≤110（剩 {len(Xtr3)} 条）：整体 {accuracy(yte, p3):.4f}；"
          f"AQI>110 子集 {hi_acc}（{len(hi_idx)} 条）；其余 {lo_acc}")

    entries = [
        {"name": "完整训练集", "n_train": len(Xtr), "overall": round(base_acc, 4),
         "subset_label": f"含「小雨」的测试样本（{n_rain_test} 条）",
         "subset": round(accuracy([yte[i] for i in rain_idx], [base_pred[i] for i in rain_idx]), 4),
         "other": round(accuracy([yte[i] for i in other_idx], [base_pred[i] for i in other_idx]), 4)},
        {"name": "训练集剔除「小雨」", "n_train": len(Xtr2), "overall": round(all_acc, 4),
         "subset_label": f"含「小雨」的测试样本（{n_rain_test} 条）",
         "subset": round(rain_acc, 4), "other": round(other_acc, 4)},
    ]
    aqi = {
        "n_train": len(Xtr3), "overall": round(accuracy(yte, p3), 4),
        "subset_label": f"AQI>110 的测试样本（{len(hi_idx)} 条）",
        "subset": round(hi_acc, 4) if hi_acc is not None else None,
        "other": round(lo_acc, 4) if lo_acc is not None else None,
        "base_subset": round(base_hi_acc, 4) if base_hi_acc is not None else None,
        "n_subset": len(hi_idx),
    }
    return entries, aqi, {"rain_pred_dist": dict(rain_pred_dist), "n_rain_test": n_rain_test,
                          "base_acc": round(base_acc, 4), "root_no_rain": root2,
                          "gains_no_rain": gains2}


def main():
    RESULT_DIR.mkdir(exist_ok=True)
    rows, case = run_reviews()
    entries, aqi, meta = run_life()

    summary = {"reviews": rows, "case": case, "life": entries, "life_aqi": aqi, "life_meta": meta}
    (RESULT_DIR / "coverage_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_coverage_reviews(rows, str(RESULT_DIR / "coverage_reviews.png"))
    plot_unseen_life(entries, aqi, str(RESULT_DIR / "coverage_life.png"))
    print("\n已生成 results/coverage_reviews.png、coverage_life.png 与 coverage_summary.json")
    return summary


if __name__ == "__main__":
    main()
