"""生成实验四用的中文短评词袋数据 data/reviews.csv。

仿照课程网站「影评情感分类」playground 的思路：每条评论由 1~2 个情感词
（决定正面 / 负面）和 2~3 个中性词（不决定标签）组成，词序随机打乱，
模型只看「包含哪些词」而不看词序。

词频刻意做成「高频词 + 长尾低频词」：精彩、拖沓等常见，幽默、新颖、冗长等
只在训练集足够大时才会出现。这样当训练集很小时，训练词表覆盖不到某些情感词——
测试里遇到这些词，模型根本看不到它们，也就无从判断。
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "reviews.csv"

# (词, 抽样权重)：高频在前，长尾在后
POS_WEIGHTS = [("精彩", 0.32), ("动人", 0.26), ("深刻", 0.17),
               ("流畅", 0.12), ("幽默", 0.08), ("新颖", 0.05)]
NEG_WEIGHTS = [("拖沓", 0.32), ("单调", 0.26), ("混乱", 0.17),
               ("尴尬", 0.12), ("俗套", 0.08), ("冗长", 0.05)]
NEUTRAL = ["剧情", "演员", "画面", "配乐", "节奏", "故事", "导演", "结尾"]


def weighted_sample(rng, pool, k):
    """按权重无放回抽样（k 很小，直接轮盘赌即可）。"""
    remaining = list(pool)
    picked = []
    for _ in range(k):
        if not remaining:
            break
        total = sum(w for _, w in remaining)
        r = rng.random() * total
        acc = 0.0
        for i, (word, w) in enumerate(remaining):
            acc += w
            if r <= acc:
                picked.append(word)
                remaining.pop(i)
                break
    return picked


def make():
    rng = random.Random(2026)
    rows = []
    for label, pool in (("正面", POS_WEIGHTS), ("负面", NEG_WEIGHTS)):
        for _ in range(120):
            k_emo = 1 if rng.random() < 0.55 else 2
            emo = weighted_sample(rng, pool, k_emo)
            neu = rng.sample(NEUTRAL, rng.choice([2, 2, 3]))
            words = emo + neu
            rng.shuffle(words)
            rows.append((label, " ".join(words)))
    rng.shuffle(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "label", "words"])
        for i, (label, words) in enumerate(rows, 1):
            w.writerow([f"R{i:03d}", label, words])
    print(f"已生成 {OUT.relative_to(ROOT)}，共 {len(rows)} 条评论")


if __name__ == "__main__":
    make()
