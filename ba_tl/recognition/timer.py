"""戦闘残り時間の画面表示を7桁すべて読めた場合のみ整数msへ変換。"""
import numpy as np
from .glyphs import Matcher, feature, luminance

class TimerReader:
    def __init__(self, p):
        self.p=p
        self.match=Matcher(p.templates["timer"])
        self.punctuation=Matcher(p.templates["punctuation"])
        self.icon=Matcher(p.templates["icon"])
    def read(self, crops):
        p=self.p
        a=luminance(crops["timer"])
        y,Y=p.timer_y
        cells=[feature(a[y:Y,x:x+p.cell_width]) for x in p.cells]
        ds=self.match.match_batch(cells,p.thresholds["timer"],p.thresholds["timer_margin"])
        # コロン・小数点と時計アイコンも確認し、画面外誤読を防ぐ。
        whole=feature(a[y:Y,:])
        full=np.concatenate([whole[:,47:54],whole[:,94:99]],axis=1) if whole is not None else None
        _,punct_score,_=self.punctuation.match(full,0)
        _,icon_score,_=self.icon.match(feature(crops["icon"][:,:,2]),0)
        conf=min([v[1] for v in ds]+[punct_score,icon_score])
        candidate="".join(v[0] or "?" for v in ds)
        if "?" in candidate or punct_score<0.52 or icon_score<0.55:
            return None,conf,candidate
        mins,secs,ms=int(candidate[:2]),int(candidate[2:4]),int(candidate[4:])
        if secs>=60 or mins>9:
            return None,conf,candidate
        return (mins*60+secs)*1000+ms,conf,candidate

def clock_text(ms):
    if ms is None:
        return ""
    m,r=divmod(ms,60000);s,f=divmod(r,1000)
    return f"{m:02d}:{s:02d}.{f:03d}"
