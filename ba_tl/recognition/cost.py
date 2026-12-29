"""整数コスト（負値も含む）とバー見た目を別々に観測。"""
import numpy as np
from .glyphs import Matcher, feature, luminance

class CostReader:
    def __init__(self,p):
        self.p=p
        self.match=Matcher(p.templates["cost"])
    def read(self,crops):
        v,score,gap=self.match.match(feature(luminance(crops["cost"])),self.p.thresholds["cost"],self.p.thresholds["cost_margin"])
        return int(v) if v is not None else None,score

def gauge_visual(crop):
    # コスト整数を補完しない。青色画素の面積比という純粋な補助観測。
    a=crop.astype(np.int16)
    blue=(a[:,:,2]-a[:,:,0]>32)&(a[:,:,1]-a[:,:,0]>15)&(a[:,:,2]>65)
    return float(blue.mean())
