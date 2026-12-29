"""明示的なPAUSE見出しのみからポーズ状態を検出。時計停止だけでは代用しない。"""
from .glyphs import Matcher, feature, luminance

class PauseReader:
    def __init__(self,p):
        self.p=p
        self.match=Matcher(p.templates["pause"])
    def read(self,crops):
        label,score,_=self.match.match(feature(luminance(crops["pause"]),invert=True),self.p.thresholds["pause"])
        return label=="pause",score
