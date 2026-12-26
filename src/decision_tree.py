"""手写决策树核心实现（不依赖 sklearn，只用标准库）。

设计对应课堂上的三条线索：
  * ID3     ：信息熵 + 信息增益（criterion="entropy", gain_ratio=False）
  * C4.5    ：用信息增益率代替信息增益（gain_ratio=True）
  * CART    ：用基尼指数代替信息熵（criterion="gini"）

连续特征不枚举所有取值，而是把"排序后相邻两个不同取值的中点"作为候选阈值做二分，
这是 C4.5 处理连续属性的标准做法。类别特征则按取值做多路划分。
"""
from __future__ import annotations

import math


# ----------------------------------------------------------------------------
# 不纯度度量
# ----------------------------------------------------------------------------
def entropy(labels):
    """信息熵 H(D) = -sum p_k * log2(p_k)，p_k 为第 k 类样本占比。"""
    n = len(labels)
    if n == 0:
        return 0.0
    counts = {}
    for y in labels:
        counts[y] = counts.get(y, 0) + 1
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def gini(labels):
    """基尼指数 Gini(D) = 1 - sum p_k^2。"""
    n = len(labels)
    if n == 0:
        return 0.0
    counts = {}
    for y in labels:
        counts[y] = counts.get(y, 0) + 1
    return 1.0 - sum((c / n) ** 2 for c in counts.values())


def _impurity(labels, criterion):
    if criterion == "entropy":
        return entropy(labels)
    if criterion == "gini":
        return gini(labels)
    raise ValueError(f"未知的划分准则: {criterion}")


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _class_proba(labels):
    """返回按多数类降序排列的类别分布，用于树节点展示。"""
    n = len(labels)
    counts = {}
    for y in labels:
        counts[y] = counts.get(y, 0) + 1
    return {k: v / n for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))}


# ----------------------------------------------------------------------------
# 树节点
# ----------------------------------------------------------------------------
class Node:
    __slots__ = (
        "feature", "feature_name", "threshold", "is_numeric", "children",
        "prediction", "proba", "samples", "impurity", "gain", "score", "depth",
    )

    def __init__(self):
        self.feature = None          # 分裂特征下标；None 表示叶子
        self.feature_name = None
        self.threshold = None        # 数值特征的分裂阈值
        self.is_numeric = False
        self.children = {}
        self.prediction = None       # 该节点样本的多数类（叶子的预测值）
        self.proba = {}
        self.samples = 0
        self.impurity = 0.0
        self.gain = 0.0              # 实际使用的信息增益
        self.score = 0.0             # 用于选特征的得分（增益或增益率）
        self.depth = 0

    @property
    def is_leaf(self):
        return self.feature is None

    def __repr__(self):
        if self.is_leaf:
            return f"Leaf(pred={self.prediction}, n={self.samples})"
        return f"Node({self.feature_name}, n={self.samples}, gain={self.gain:.3f})"


# ----------------------------------------------------------------------------
# 决策树
# ----------------------------------------------------------------------------
class DecisionTree:
    """ID3 / C4.5 / CART 风格的手写决策树分类器。"""

    def __init__(self, criterion="entropy", gain_ratio=False,
                 max_depth=None, min_samples_split=2, min_samples_leaf=1, min_gain=1e-9):
        self.criterion = criterion
        self.gain_ratio = gain_ratio
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf   # 预剪枝：每个叶子至少保留多少样本
        self.min_gain = min_gain
        self.root = None
        self.feature_names_ = None
        self.numeric_ = None

    # ---- 对外接口 --------------------------------------------------------
    def fit(self, X, y, feature_names=None):
        X = [list(row) for row in X]
        y = list(y)
        self.feature_names_ = (list(feature_names) if feature_names is not None
                               else [f"x{i}" for i in range(len(X[0]))])
        # 根据训练集自动判断每列是数值特征还是类别特征
        self.numeric_ = [all(_is_number(row[j]) for row in X)
                         for j in range(len(self.feature_names_))]
        self.root = self._build(X, y, list(range(len(self.feature_names_))), 0)
        return self

    def predict(self, X):
        return [self._predict_one(row) for row in X]

    def predict_proba(self, row):
        """返回该样本落入叶子的类别分布。"""
        node = self.root
        node = self._descend(node, row)
        return node.proba

    def feature_gains(self, X, y):
        """根节点视角下，每个特征能取得的最大增益（用于画柱状图和讲解选特征）。"""
        out = []
        for j, name in enumerate(self.feature_names_):
            info = self._feature_info(list(X), list(y), j)
            if info is None:
                out.append({"feature": name, "gain": 0.0, "score": 0.0,
                            "is_numeric": self.numeric_[j], "threshold": None})
            else:
                out.append({"feature": name, "gain": info["gain"], "score": info["score"],
                            "is_numeric": info["is_numeric"], "threshold": info["threshold"]})
        return out

    # ---- 训练主体 --------------------------------------------------------
    def _build(self, X, y, feat_idx, depth):
        node = Node()
        node.samples = len(y)
        node.depth = depth
        node.proba = _class_proba(y)
        node.impurity = _impurity(y, self.criterion)
        node.prediction = next(iter(node.proba))

        # 停止条件：已经纯了 / 没有特征可用 / 到达深度上限 / 样本太少
        if (node.impurity <= 1e-12 or not feat_idx
                or (self.max_depth is not None and depth >= self.max_depth)
                or len(y) < self.min_samples_split):
            return node

        # 选最优划分特征（及阈值）
        best_j, best_info = None, None
        for j in feat_idx:
            info = self._feature_info(X, y, j)
            if info is None or info["gain"] <= self.min_gain:
                continue
            if best_info is None or info["score"] > best_info["score"] + 1e-12:
                best_j, best_info = j, info
        if best_j is None:
            return node

        node.feature = best_j
        node.feature_name = self.feature_names_[best_j]
        node.is_numeric = best_info["is_numeric"]
        node.threshold = best_info["threshold"]
        node.gain = best_info["gain"]
        node.score = best_info["score"]

        if node.is_numeric:
            t = node.threshold
            left = [i for i, row in enumerate(X) if row[best_j] <= t]
            right = [i for i, row in enumerate(X) if row[best_j] > t]
            remain = list(feat_idx)  # 连续特征在下层仍可继续用不同阈值切分
            node.children = {
                "<=": self._build([X[i] for i in left], [y[i] for i in left], remain, depth + 1),
                ">": self._build([X[i] for i in right], [y[i] for i in right], remain, depth + 1),
            }
        else:
            groups = {}
            for i, row in enumerate(X):
                groups.setdefault(row[best_j], []).append(i)
            remain = [f for f in feat_idx if f != best_j]  # 类别特征用过即不再用
            node.children = {
                value: self._build([X[i] for i in idxs], [y[i] for i in idxs], remain, depth + 1)
                for value, idxs in sorted(groups.items(), key=lambda kv: str(kv[0]))
            }
        return node

    def _feature_info(self, X, y, j):
        """评估单个特征在根节点上的最优划分，返回 gain / score 等。"""
        n = len(y)
        base = _impurity(y, self.criterion)

        col = [row[j] for row in X]
        if self.numeric_[j]:                 # 数值特征：找最优阈值二分
            return self._numeric_info(col, y, base)

        # 类别特征：按取值分组
        groups = {}
        for row, label in zip(X, y):
            groups.setdefault(row[j], []).append(label)
        if len(groups) < 2:
            return None
        if min(len(g) for g in groups.values()) < self.min_samples_leaf:
            return None                      # 预剪枝：某个分支样本太少就不划分
        weighted = sum(len(g) * _impurity(g, self.criterion) for g in groups.values()) / n
        gain = base - weighted
        score = gain
        if self.gain_ratio and self.criterion == "entropy":
            split_info = -sum((len(g) / n) * math.log2(len(g) / n) for g in groups.values())
            score = gain / split_info if split_info > 1e-12 else 0.0
        return {"gain": gain, "score": score, "is_numeric": False, "threshold": None}

    def _numeric_info(self, col, y, base):
        n = len(y)
        order = sorted(range(n), key=lambda i: col[i])
        left_counts, right_counts = {}, {}
        for label in y:
            right_counts[label] = right_counts.get(label, 0) + 1
        best = None
        # 移动阈值：左集合逐渐吸收入，右集合逐渐吐出——每次只在相邻不同取值处评估
        for k in range(n - 1):
            i = order[k]
            lab = y[i]
            left_counts[lab] = left_counts.get(lab, 0) + 1
            right_counts[lab] -= 1
            if col[order[k]] == col[order[k + 1]]:
                continue
            nl, nr = k + 1, n - 1 - k
            if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                continue                     # 预剪枝：左右两边都要有足够样本
            threshold = (col[order[k]] + col[order[k + 1]]) / 2.0

            def imp(counts, size):
                if self.criterion == "entropy":
                    return -sum((c / size) * math.log2(c / size) for c in counts.values() if c > 0)
                return 1.0 - sum((c / size) ** 2 for c in counts.values() if c > 0)

            weighted = (nl * imp(left_counts, nl) + nr * imp(right_counts, nr)) / n
            gain = base - weighted
            score = gain
            if self.gain_ratio and self.criterion == "entropy":
                pl, pr = nl / n, nr / n
                split_info = -(pl * math.log2(pl) + pr * math.log2(pr))
                score = gain / split_info if split_info > 1e-12 else 0.0
            if best is None or score > best["score"] + 1e-12:
                best = {"gain": gain, "score": score, "is_numeric": True, "threshold": threshold}
        return best

    # ---- 预测 ------------------------------------------------------------
    def _descend(self, node, row):
        while not node.is_leaf:
            value = row[node.feature]
            if node.is_numeric:
                node = node.children["<="] if value <= node.threshold else node.children[">"]
            else:
                if value not in node.children:      # 测试时出现训练未见过的类别值
                    return node
                node = node.children[value]
        return node

    def _predict_one(self, row):
        return self._descend(self.root, row).prediction

    # ---- 结构化输出 ------------------------------------------------------
    def export_text(self):
        lines = []

        def node_text(node):
            if node.is_leaf:
                dist = ", ".join(f"{k}:{int(round(p * node.samples))}" for k, p in node.proba.items())
                return f"★ 叶子 → {node.prediction}  (n={node.samples}; [{dist}])"
            cond = f"{node.feature_name} <= {node.threshold:g}" if node.is_numeric else f"{node.feature_name} = ?"
            return f"[{cond}]  gain={node.gain:.4f}  {self.criterion}={node.impurity:.4f}  n={node.samples}"

        def walk(node, prefix, connector, edge_label):
            lines.append(prefix + connector + edge_label + node_text(node))
            if node.is_leaf:
                return
            if connector.startswith("├"):
                base = prefix + "│  "
            elif connector.startswith("└"):
                base = prefix + "   "
            else:
                base = prefix
            items = list(node.children.items())
            for i, (value, child) in enumerate(items):
                last = i == len(items) - 1
                conn = "└─ " if last else "├─ "
                label = f"{value}: " if node.is_numeric else f"{value} → "
                walk(child, base, conn, label)

        walk(self.root, "", "", "根节点 ")
        return "\n".join(lines)

    def stats(self):
        n_nodes = n_leaves = 0
        max_depth = 0

        def walk(node, d):
            nonlocal n_nodes, n_leaves, max_depth
            n_nodes += 1
            max_depth = max(max_depth, d)
            if node.is_leaf:
                n_leaves += 1
            else:
                for c in node.children.values():
                    walk(c, d + 1)

        walk(self.root, 0)
        return {"nodes": n_nodes, "leaves": n_leaves, "depth": max_depth}
