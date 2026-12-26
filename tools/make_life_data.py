"""生成实验二使用的「今晚去不去操场跑步」模拟数据集（固定随机种子，可复现）。

生活规则（按生活常识设定）：
  1. 下雨（小雨）→ 不去跑步；
  2. 不下雨时，只要 气温 <= 34℃ 且 空气质量AQI <= 120 → 去跑步，否则不去。
再以 2% 的概率翻转标签，模拟生活中少数"反常"的记录（噪声）。

生成结果写入 data/run_weather.csv：
   天气, 气温(℃), 空气质量AQI, 是否跑步
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "run_weather.csv"

N = 120
SEED = 2026
NOISE = 0.02


def make_rows(n=N, seed=SEED, noise=NOISE):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        r = rng.random()
        weather = "晴" if r < 0.40 else ("多云" if r < 0.70 else "小雨")
        temp = rng.randint(6, 38)                     # 杭州常见气温区间
        aqi = int(round(rng.gauss(75, 40)))           # 以 75 为中心波动
        aqi = max(15, min(185, aqi))
        if weather == "小雨":
            go = False
        else:
            go = (temp <= 34) and (aqi <= 120)
        if rng.random() < noise:                      # 偶然的"反常"记录
            go = not go
        rows.append([weather, temp, aqi, "是" if go else "否"])
    return rows


def main():
    rows = make_rows()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["天气", "气温", "空气质量AQI", "是否跑步"])
        writer.writerows(rows)
    yes = sum(1 for r in rows if r[3] == "是")
    print(f"已写入 {OUT_PATH}：{len(rows)} 条，去跑步 {yes} 条，不去 {len(rows) - yes} 条")


if __name__ == "__main__":
    main()
