"""所有实验图表绘制（matplotlib），输出为 results/ 下的 png。"""
from __future__ import annotations

import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

INK = "#0f172a"
MUTED = "#475569"
BORDER = "#94a3b8"
SOFT_BG = "#f8fafc"
ACCENT = "#2563eb"


def setup_style():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"
    plt.rcParams["text.color"] = INK
    plt.rcParams["axes.labelcolor"] = "#334155"
    plt.rcParams["axes.edgecolor"] = BORDER
    plt.rcParams["xtick.color"] = "#334155"
    plt.rcParams["ytick.color"] = "#334155"


# ----------------------------------------------------------------------------
# 1) 根节点各特征的信息增益柱状图
# ----------------------------------------------------------------------------
def plot_gain_bars(items, title, out_path, feature_cn=None, score_label="信息增益"):
    setup_style()
    feature_cn = feature_cn or {}
    ordered = sorted(items, key=lambda d: d["score"])
    labels, values = [], []
    for d in ordered:
        name = feature_cn.get(d["feature"], d["feature"])
        if d.get("threshold") is not None:
            name += f"（阈值 {d['threshold']:g}）"
        labels.append(name)
        values.append(d["score"])

    fig, ax = plt.subplots(figsize=(7.6, max(2.6, 0.55 * len(labels) + 1.4)))
    hi = max(values) if values else 1.0
    colors = [ACCENT if v >= hi - 1e-9 else "#cbd5e1" for v in values]  # 并列最大值都标蓝
    bars = ax.barh(labels, values, color=colors, height=0.58, edgecolor="none", zorder=3)
    ax.set_xlim(0, max(values) * 1.24 if values else 1)
    ax.grid(axis="x", color="#e2e8f0", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for bar, v in zip(bars, values):
        ax.text(v + max(values) * 0.015, bar.get_y() + bar.get_height() / 2,
                f"{v:.4f}", va="center", ha="left", fontsize=10, color="#1e293b")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=10.5)
    ax.set_xlabel(f"根节点上的最大{score_label}", fontsize=10.5)
    ax.set_title(title, fontsize=13, pad=12, loc="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 2) 决策树结构图
# ----------------------------------------------------------------------------
def plot_tree(model, title, out_path, feature_cn=None, leaf_palette=None,
              box_fontsize=10.5, subtitle=None):
    setup_style()
    feature_cn = feature_cn or {}
    palette = leaf_palette or ["#fde68a", "#bfdbfe", "#bbf7d0", "#fbcfe8", "#ddd6fe", "#fed7aa"]

    root = model.root
    pos = {}
    counter = [0]

    def layout(node, depth):
        if node.is_leaf:
            x = counter[0]
            counter[0] += 1
        else:
            xs = [layout(c, depth + 1) for c in node.children.values()]
            x = (min(xs) + max(xs)) / 2.0
        pos[id(node)] = (x, depth)
        return x

    layout(root, 0)
    n_leaves = counter[0]
    stats = model.stats()
    max_depth = stats["depth"]

    fig_w = max(7.2, 1.74 * n_leaves + 0.7)
    fig_h = max(3.8, 1.46 * (max_depth + 1) + 0.95)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # 叶子按预测类别上色
    class_order = []
    for leaf_pred in _leaf_predictions(root):
        if leaf_pred not in class_order:
            class_order.append(leaf_pred)
    leaf_color = {c: palette[i % len(palette)] for i, c in enumerate(class_order)}

    # 盒子（数据坐标下的相对宽度）
    # 画边：从父节点中心连到子节点中心，线条压在盒子下方（zorder 更小），由盒子填充盖住线段端点
    def draw_edges(node):
        if node.is_leaf:
            return
        px, py = pos[id(node)]
        for value, child in node.children.items():
            cx, cy = pos[id(child)]
            ax.plot([px, cx], [py, cy], color=BORDER, linewidth=1.4, zorder=1)
            if not node.is_numeric:
                ax.text((px + cx) / 2, (py + cy) / 2, str(value), fontsize=box_fontsize - 0.5,
                        ha="center", va="center", color=MUTED, zorder=4,
                        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="none"))
            draw_edges(child)

    draw_edges(root)

    # 画节点
    def draw_nodes(node):
        x, y = pos[id(node)]
        if node.is_leaf:
            prob = node.proba.get(node.prediction, 1.0)
            txt = f"→ {node.prediction}\nn={node.samples}（{prob:.0%}）"
            face, edge = leaf_color[node.prediction], "#64748b"
        else:
            fname = feature_cn.get(node.feature_name, node.feature_name)
            cond = f"{fname} ≤ {node.threshold:g}" if node.is_numeric else f"{fname} = ?"
            imp_name = "熵" if model.criterion == "entropy" else "Gini"
            txt = f"{cond}\n{imp_name} {node.impurity:.3f}·n={node.samples}"
            face, edge = SOFT_BG, "#64748b"
        ax.text(x, y, txt, ha="center", va="center", fontsize=box_fontsize, color=INK, zorder=5,
                linespacing=1.4,
                bbox=dict(boxstyle="round,pad=0.42", facecolor=face, edgecolor=edge, linewidth=1.25))
        if not node.is_leaf:
            for child in node.children.values():
                draw_nodes(child)

    draw_nodes(root)

    ax.set_xlim(-0.62, n_leaves - 0.38)
    ax.set_ylim(max_depth + 0.55, -0.60)
    ax.axis("off")
    ax.set_title(title, fontsize=12.5, pad=26, loc="left")
    if subtitle:
        ax.text(0.0, 1.012, subtitle, transform=ax.transAxes, fontsize=9.2, color=MUTED, ha="left", va="bottom")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)


def _leaf_predictions(node):
    if node.is_leaf:
        yield node.prediction
    else:
        for c in node.children.values():
            yield from _leaf_predictions(c)


# ----------------------------------------------------------------------------
# 3) 混淆矩阵
# ----------------------------------------------------------------------------
def plot_confusion(cm, labels, title, out_path, class_cn=None, subtitle=None, size=4.8):
    setup_style()
    class_cn = class_cn or {}
    n = len(labels)
    fig, ax = plt.subplots(figsize=(size + 0.35 * n, size + 0.1))
    vmax = max(max(row) for row in cm)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([class_cn.get(l, str(l)) for l in labels], fontsize=9.5)
    ax.set_yticklabels([class_cn.get(l, str(l)) for l in labels], fontsize=9.5)
    ax.set_xlabel("预测类别", fontsize=10.5, labelpad=8)
    ax.set_ylabel("真实类别", fontsize=10.5, labelpad=14)
    ax.set_title(title, fontsize=12.5, pad=10, loc="left")
    if subtitle:
        ax.text(0.0, 1.035, subtitle, transform=ax.transAxes, fontsize=9.5, color=MUTED, ha="left")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(n):
        for j in range(n):
            v = cm[i][j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=12,
                    color="white" if v > vmax * 0.55 else INK,
                    fontweight="bold" if i == j else "normal")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 4) max_depth 与准确率曲线
# ----------------------------------------------------------------------------
def plot_depth_curves(rows, out_path, title="树越深，训练集越准，但不一定泛化更好"):
    setup_style()
    depths = [r["depth"] for r in rows]
    train_acc = [r["train_acc"] for r in rows]
    test_acc = [r["test_acc"] for r in rows]

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.plot(depths, train_acc, marker="o", markersize=6, linewidth=2,
            color="#2563eb", label="训练集准确率")
    ax.plot(depths, test_acc, marker="s", markersize=6, linewidth=2,
            color="#dc2626", label="测试集准确率")
    for x, y in zip(depths, train_acc):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8.5, color="#1d4ed8")
    for x, y in zip(depths, test_acc):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, -15),
                    ha="center", fontsize=8.5, color="#b91c1c")
    ax.set_xticks(depths)
    ax.set_ylim(min(train_acc + test_acc) - 0.06, 1.04)
    ax.set_xlabel("最大深度 max_depth", fontsize=10.5)
    ax.set_ylabel("准确率", fontsize=10.5)
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, fontsize=12.5, pad=12, loc="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 5) 把真实控制台输出渲染成"运行截图"
# ----------------------------------------------------------------------------
def terminal_shot(text, out_path, window_title="python run_all.py  —  decision-tree-lab",
                  cols=108, fontsize=10.0, width_in=11.4):
    setup_style()
    lines = []
    for raw in text.rstrip("\n").split("\n"):
        wrapped = textwrap.wrap(raw, width=cols, replace_whitespace=False,
                                drop_whitespace=False, break_long_words=True) or [""]
        lines.extend(wrapped)

    line_h = fontsize * 1.46 / 72.0
    title_h = 0.34
    pad_x, pad_top, pad_bottom = 0.022, 0.16, 0.16
    height_in = title_h + pad_top + pad_bottom + len(lines) * line_h

    fig = plt.figure(figsize=(width_in, height_in), dpi=150)
    fig.patch.set_facecolor("#1e1e1e")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 标题栏
    th = title_h / height_in
    ax.add_patch(Rectangle((0, 1 - th), 1, th, transform=ax.transAxes,
                           facecolor="#2d2d30", edgecolor="none", zorder=0))
    dot_colors = ["#ff5f56", "#ffbd2e", "#27c93f"]
    for i, c in enumerate(dot_colors):
        ax.add_patch(plt.Circle((0.018 + i * 0.016, 1 - th / 2), 0.0042,
                                transform=ax.transAxes, facecolor=c, edgecolor="none", zorder=2))
    ax.text(0.5, 1 - th / 2, window_title, transform=ax.transAxes, ha="center", va="center",
            fontsize=fontsize - 1.3, color="#c9c9c9", zorder=2)

    y_top = 1 - (title_h + pad_top) / height_in
    step = line_h / height_in
    for i, line in enumerate(lines):
        color = "#d4d4d4"
        stripped = line.strip()
        if stripped.startswith("$ ") or stripped.startswith("PS "):
            color = "#4ec9b0"
        elif stripped.startswith("实验") or stripped.startswith("【"):
            color = "#dcdcaa"
        elif "准确率" in line or "accuracy" in line:
            color = "#9cdcfe"
        ax.text(pad_x, y_top - i * step, line, ha="left", va="top", fontsize=fontsize,
                color=color, family=["Consolas", "Microsoft YaHei"], zorder=2)

    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


# ----------------------------------------------------------------------------
# 6) 探索过程：树深 vs 准确率 / 复杂度 / 耗时
# ----------------------------------------------------------------------------
def plot_explore(rows, out_path, title, acc_title="准确率：越深越准，但会封顶",
                 cost_title="开销：节点更多，训练更慢"):
    setup_style()
    depths = [r["depth"] for r in rows]
    train = [r["train_acc"] for r in rows]
    test = [r["test_acc"] for r in rows]
    cv = [r["cv_mean"] for r in rows]
    std = [r["cv_std"] for r in rows]
    leaves = [r["leaves"] for r in rows]
    time_ms = [r["time_ms"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.0),
                                   gridspec_kw={"width_ratios": [1.18, 1.0]})
    ax1.errorbar(depths, cv, yerr=std, color="#64748b", marker="D", markersize=4,
                 linewidth=1.4, capsize=3, label="五折 CV 均值 ± 标准差", zorder=2)
    ax1.plot(depths, train, color="#2563eb", marker="o", markersize=5, linewidth=1.8,
             label="训练集准确率")
    ax1.plot(depths, test, color="#dc2626", marker="s", markersize=5, linewidth=1.8,
             label="测试集准确率")
    for x, y in zip(depths, test):
        ax1.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, -13),
                     ha="center", fontsize=7.5, color="#b91c1c")
    ax1.set_xticks(depths)
    lo = min(min(train), min(test), min(cv))
    ax1.set_ylim(max(0.0, lo - 0.06), 1.05)
    ax1.set_xlabel("最大深度 max_depth", fontsize=9.5)
    ax1.set_ylabel("准确率", fontsize=9.5)
    ax1.set_title(acc_title, fontsize=10.5, loc="left")
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.set_axisbelow(True)
    ax1.legend(fontsize=7.4, frameon=False, loc="lower right")
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)
    ax1.tick_params(labelsize=8.5)

    ax2.bar(depths, leaves, width=0.5, color="#cbd5e1", label="叶子数", zorder=2)
    ax2.set_ylim(0, max(leaves) * 1.4)
    ax2.set_xticks(depths)
    ax2.set_xlabel("最大深度 max_depth", fontsize=9.5)
    ax2.set_ylabel("叶子数", fontsize=9.5)
    ax2.tick_params(labelsize=8.5)
    ax2.spines["top"].set_visible(False)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.set_axisbelow(True)
    ax3 = ax2.twinx()
    ax3.plot(depths, time_ms, color="#b45309", marker="^", markersize=5, linewidth=1.8,
             label="单次拟合耗时（ms）")
    ax3.set_ylabel("单次拟合耗时（ms）", fontsize=9.5, color="#b45309")
    ax3.tick_params(labelsize=8.5, colors="#b45309")
    ax3.spines["top"].set_visible(False)
    ax2.set_title(cost_title, fontsize=10.5, loc="left")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=7.4, frameon=False, loc="upper left")

    fig.suptitle(title, fontsize=12.5, x=0.012, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_explore_iris(rows, out_path):
    plot_explore(rows, out_path, "鸢尾花：加深树深的收益与代价（105 条训练 / 45 条测试）")


def plot_explore_life(rows, out_path):
    plot_explore(rows, out_path, "生活场景：加深树深的收益与代价（84 条训练 / 36 条测试）",
                 acc_title="准确率：深度 3 起，训练 / 测试 / CV 不再变化",
                 cost_title="开销：节点更多，训练更慢")


# ----------------------------------------------------------------------------
# 7) 训练集覆盖度：词表覆盖率 vs 准确率（影评词袋）
# ----------------------------------------------------------------------------
def plot_coverage_reviews(rows, out_path,
                          title="训练集越小，能看见的情感词越少，含未见词的样本越容易误判"):
    setup_style()
    x = list(range(len(rows)))
    ks = [r["k"] for r in rows]
    overall = [r["acc_mean"] for r in rows]
    overall_s = [r["acc_std"] or 0.0 for r in rows]
    complete = [r["acc_complete_mean"] for r in rows]
    missing = [r["acc_missing_mean"] for r in rows]
    coverage = [r["coverage"] for r in rows]
    missing_ratio = [r["missing_ratio"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.9, 4.05),
                                   gridspec_kw={"width_ratios": [1.3, 1.0]})

    ax1.errorbar(x, overall, yerr=overall_s, color="#2563eb", marker="s", markersize=5,
                 linewidth=1.8, capsize=3, label="整体测试准确率", zorder=3)
    ax1.plot(x, complete, color="#059669", marker="o", markersize=4.5, linewidth=1.7,
             label="证据完整样本的准确率", zorder=3)
    xm = [xi for xi, v in zip(x, missing) if v is not None]
    ym = [v for v in missing if v is not None]
    ax1.plot(xm, ym, color="#dc2626", marker="D", markersize=4.5, linewidth=1.7,
             linestyle="--", label="证据缺失样本的准确率", zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(k) for k in ks], fontsize=8.3)
    ax1.set_ylim(0.30, 1.05)
    ax1.set_xlabel("每类训练样本数 k（总训练 2k 条）", fontsize=9.5)
    ax1.set_ylabel("准确率", fontsize=9.5)
    ax1.set_title("准确率：缺证样本明显吃亏", fontsize=10.5, loc="left")
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.tick_params(labelsize=8.5)

    ax1b = ax1.twinx()
    ax1b.plot(x, coverage, color="#64748b", linewidth=1.5, linestyle=":", marker="^",
              markersize=3.6, label="训练词表对情感词的覆盖率")
    ax1b.set_ylim(0.35, 1.07)
    ax1b.set_ylabel("情感词覆盖率", fontsize=9.5, color="#64748b")
    ax1b.tick_params(labelsize=8.5, colors="#64748b")
    ax1b.spines["top"].set_visible(False)
    ax1.text(0.015, 0.035, "注：k≥30 时缺失样本不足 50 条，红色虚线不再单独统计",
             transform=ax1.transAxes, fontsize=7.0, color=MUTED, ha="left", va="bottom")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=7.0, frameon=False, loc="lower right")

    ax2.bar(x, [v * 100 for v in missing_ratio], width=0.62, color="#fca5a5", edgecolor="none", zorder=2)
    for xi, v in zip(x, missing_ratio):
        ax2.text(xi, v * 100 + 1.8, f"{v * 100:.0f}", ha="center", fontsize=7.2, color="#b91c1c")
    ax2.set_ylim(0, 100)
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(k) for k in ks], fontsize=8.3)
    ax2.set_xlabel("每类训练样本数 k", fontsize=9.5)
    ax2.set_ylabel("含未见情感词样本占比（%）", fontsize=9)
    ax2.set_title("证据缺失：训练集越小，漏掉的词越多", fontsize=10.5, loc="left")
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.tick_params(labelsize=8.5)

    fig.suptitle(title, fontsize=12.0, x=0.012, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 8) 未见类别取值：整体 vs 受影响子集（生活场景剔除「小雨」）
# ----------------------------------------------------------------------------
def plot_unseen_life(entries, aqi, out_path,
                     title="训练集没见过雨天：模型不再看「天气」，小雨样本判对率 100% → 33.3%"):
    setup_style()
    cats = ["整体测试集（36 条）", "含「小雨」的测试样本（15 条）"]
    colors = ["#2563eb", "#dc2626"]
    h = 0.34

    fig, ax = plt.subplots(figsize=(8.8, 3.6))
    for j, e in enumerate(entries):
        vals = [e["overall"], e["subset"]]
        ys = [i + (j - 0.5) * h for i in range(len(cats))]
        ax.barh(ys, vals, height=h, color=colors[j], edgecolor="none", zorder=3,
                label=f"{e['name']}（训练 {e['n_train']} 条）")
        for yy, v in zip(ys, vals):
            ax.text(v + 0.012, yy, f"{v:.1%}", va="center", fontsize=9, color="#1e293b", zorder=4)

    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(cats, fontsize=10)
    ax.set_xlim(0, 1.16)
    ax.set_xlabel("准确率", fontsize=9.5)
    ax.grid(axis="x", color="#e2e8f0", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8.4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    ax.set_title(title, fontsize=11.6, loc="left", pad=14)

    fig.subplots_adjust(left=0.215, right=0.985, top=0.86, bottom=0.30)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
