"""画面解像度・UI座標・認識閾値を独立して管理する。"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np

@dataclass(frozen=True)
class Profile:
    name: str
    size: tuple
    boxes: dict
    cells: tuple
    timer_y: tuple
    cell_width: int
    thresholds: dict
    templates: dict
    files: tuple

    def crop(self, rgb):
        if (rgb.shape[1], rgb.shape[0]) != self.size:
            raise ValueError(f"解像度不一致: {rgb.shape[1]}x{rgb.shape[0]} / {self.size}")
        return {k: rgb[y:Y, x:X] for k, (x,y,X,Y) in self.boxes.items()}

    def crop_shifted(self, rgb, dx: int = 0, dy: int = 0, box_shifts: dict | None = None):
        """全体オフセット (dx, dy) と部位別オフセットを適用してROIを切り出す。範囲外はクランプ。"""
        if dx == 0 and dy == 0 and not box_shifts:
            return self.crop(rgb)
        if (rgb.shape[1], rgb.shape[0]) != self.size:
            raise ValueError(f"解像度不一致: {rgb.shape[1]}x{rgb.shape[0]} / {self.size}")
        w, h = self.size
        out = {}
        for k, (x, y, X, Y) in self.boxes.items():
            sdx, sdy = box_shifts[k] if (box_shifts and k in box_shifts) else (dx, dy)
            bw, bh = X - x, Y - y
            nx = max(0, min(w - bw, x + sdx))
            ny = max(0, min(h - bh, y + sdy))
            out[k] = rgb[ny : ny + bh, nx : nx + bw]
        return out

def load_profile(path: Path):
    path = path.resolve()
    d = json.loads(path.read_text(encoding="utf-8-sig"))
    template_path = path.parent / d["templates"]
    raw = json.loads(template_path.read_text(encoding="utf-8-sig"))
    templates = {k:{label:[np.array([[int(c) for c in row] for row in pattern],dtype=np.float32) for pattern in patterns]
                    for label, patterns in group.items()} for k,group in raw.items()}
    size = tuple(d["size"])
    if len(size)!=2 or min(size)<=0:
        raise ValueError("不正なプロファイル解像度")
    for k,(x,y,X,Y) in d["boxes"].items():
        if not (0<=x<X<=size[0] and 0<=y<Y<=size[1]):
            raise ValueError(f"不正なROI: {k}")
    return Profile(d["name"], size, d["boxes"], tuple(d["timer_cells"]),
                   tuple(d["timer_y"]), d["timer_cell_width"], d["thresholds"],
                   templates, (path,template_path))
