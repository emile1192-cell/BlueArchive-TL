"""Apply only the global shift known at a given frame, without wrapping edges."""
from bisect import bisect_right
import json
import numpy as np


class Alignment:
    def __init__(self, summary=None):
        self.frames = []
        self.offsets = [(0, 0)]
        if summary and summary.exists():
            data = json.loads(summary.read_text(encoding="utf-8-sig"))
            for item in sorted(data.get("relock_history", []), key=lambda e: e["frame"]):
                if item["target"] == "timer":
                    dx, dy = item["dx"], item["dy"]
                    # iPad下部セーフエリア等で下部HUD（コスト・カード）が上下に10px以上ズレる場合は下部基準を採用
                    if "cost_dy" in item and abs(item["cost_dy"] - dy) >= 10:
                        dx = item.get("cost_dx", dx)
                        dy = item["cost_dy"]
                    self.frames.append(item["frame"])
                    self.offsets.append((dx, dy))

    def apply(self, frame, rgb, *, y_start: int = 0):
        dx, dy = self.offsets[bisect_right(self.frames, frame)]
        if not (dx or dy):
            return rgb
        h, w = rgb.shape[:2]
        if abs(dx) >= w or abs(dy) >= h:
            raise ValueError("Invalid shift")
        out = np.zeros_like(rgb)
        dst_y0 = max(y_start, -dy)
        dst_y1 = min(h, h - dy)
        src_y0 = dst_y0 + dy
        src_y1 = dst_y1 + dy
        if dst_y0 < dst_y1 and src_y0 >= 0 and src_y1 <= h:
            out[dst_y0:dst_y1, max(0, -dx):min(w, w - dx)] = rgb[
                src_y0:src_y1, max(0, dx):min(w, w + dx)
            ]
        return out
