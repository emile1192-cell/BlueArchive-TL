"""固定位置の文字を、明暗変化にロバストな符号化テンプレートと照合。"""
import numpy as np

def luminance(rgb):
    # 白い文字を色付き背景から分離するためRGB最小値を使用（np.minimumでSIMD高速化・完全一致）。
    return np.minimum(np.minimum(rgb[:, :, 0], rgb[:, :, 1]), rgb[:, :, 2]).astype(np.float32)

def _fast_two_percentiles(flat: np.ndarray, p1: float, p2: float) -> tuple[float, float]:
    """np.percentile(flat, [p1, p2]) と線形補間まで一致する高速版（np.partition使用）。"""
    n = flat.size
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        v = float(flat[0])
        return v, v
    idx1 = (p1 / 100.0) * (n - 1)
    idx2 = (p2 / 100.0) * (n - 1)
    i1_lo = int(idx1)
    i1_hi = min(n - 1, i1_lo + 1)
    i2_lo = int(idx2)
    i2_hi = min(n - 1, i2_lo + 1)
    kth = sorted({i1_lo, i1_hi, i2_lo, i2_hi})
    part = np.partition(flat, kth)
    f1 = idx1 - i1_lo
    f2 = idx2 - i2_lo
    v1 = float(part[i1_lo]) * (1.0 - f1) + float(part[i1_hi]) * f1
    v2 = float(part[i2_lo]) * (1.0 - f2) + float(part[i2_hi]) * f2
    return v1, v2


def feature(gray, invert=False):
    g = np.asarray(gray, dtype=np.float32)
    if invert:
        g = -g
    lo, hi = _fast_two_percentiles(g.ravel(), 20.0, 92.0)
    if hi - lo < 15:
        return None
    return np.clip((g - lo) / (hi - lo), 0, 1)

class Matcher:
    def __init__(self, templates):
        self.labels = []
        self._unique_labels = []
        group_starts = []
        arr = []
        for label, patterns in templates.items():
            if not patterns:
                continue
            group_starts.append(len(arr))
            self._unique_labels.append(label)
            for p in patterns:
                self.labels.append(label)
                q = p.ravel().astype(np.float32)
                q -= q.mean()
                norm = np.linalg.norm(q)
                if norm <= 0:
                    raise ValueError("空のテンプレート")
                arr.append(q / norm)
        self.matrix = np.stack(arr)
        self._group_starts = np.asarray(group_starts, dtype=np.intp)
        self._one_to_one = len(self._unique_labels) == len(self.labels)

    def _per_label_scores(self, values):
        if self._one_to_one:
            return values
        return np.maximum.reduceat(values, self._group_starts, axis=0)

    def _pick_from_label_scores(self, per_label, threshold, margin=0):
        n = len(self._unique_labels)
        if n == 0:
            return None, 0.0, 0.0
        best_idx = int(np.argmax(per_label))
        score = float(per_label[best_idx])
        if n == 1:
            gap = score
        else:
            second = -np.inf
            if best_idx > 0:
                second = float(np.max(per_label[:best_idx]))
            if best_idx + 1 < n:
                r = float(np.max(per_label[best_idx + 1 :]))
                if r > second:
                    second = r
            gap = score - second
        label = self._unique_labels[best_idx]
        return (label if score >= threshold and gap >= margin else None), score, gap

    def scores(self, f):
        if f is None:
            return {}
        q = f.ravel().astype(np.float32)
        q -= q.mean()
        norm = float(np.linalg.norm(q))
        if norm < 1e-6:
            return {}
        values = self.matrix @ (q / norm)
        per_label = self._per_label_scores(values)
        return {label: float(v) for label, v in zip(self._unique_labels, per_label)}

    def match(self, f, threshold, margin=0):
        if f is None:
            return None, 0.0, 0.0
        q = f.ravel().astype(np.float32)
        q -= q.mean()
        norm = float(np.linalg.norm(q))
        if norm < 1e-6:
            return None, 0.0, 0.0
        values = self.matrix @ (q / norm)
        per_label = self._per_label_scores(values)
        return self._pick_from_label_scores(per_label, threshold, margin)

    def match_batch(self, features, threshold, margin=0):
        """複数特徴量を1回のBLAS行列積で一括照合（[match(f, ...) for f in features]と完全一致）。"""
        results = [(None, 0.0, 0.0)] * len(features)
        valid_idx = []
        valid_vecs = []
        for idx, f in enumerate(features):
            if f is None:
                continue
            q = f.ravel().astype(np.float32)
            q -= q.mean()
            norm = float(np.linalg.norm(q))
            if norm < 1e-6:
                continue
            valid_idx.append(idx)
            valid_vecs.append(q / norm)
        if not valid_vecs:
            return results
        q_mat = np.stack(valid_vecs, axis=1)
        values = self.matrix @ q_mat
        per_label = self._per_label_scores(values)
        for col, idx in enumerate(valid_idx):
            results[idx] = self._pick_from_label_scores(per_label[:, col], threshold, margin)
        return results
