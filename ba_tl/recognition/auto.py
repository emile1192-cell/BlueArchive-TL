"""AUTOボタンの文字形状と色を照合。黄色=ON、白系=OFF。"""
import numpy as np
from .glyphs import Matcher, feature, luminance

class AutoReader:
    def __init__(self,p):
        self.p=p
        self.match=Matcher(p.templates["auto"])
    def read(self,crops):
        a=crops["auto"]
        # 黄色ONも黒字なので赤チャンネルで文字を比較。
        label,score,_=self.match.match(feature(a[:,:,0],invert=True),self.p.thresholds["auto"])
        if label is None:
            return "unknown",score
        r,g,b=np.median(a[3:9,20:120].reshape(-1,3),axis=0)
        if r<38:
            return "unknown",score
        if b<r*0.65 and g>r*0.60:
            return "on",score
        if b>r*0.80 and g>r*0.80:
            return "off",score
        return "unknown",score
