"""フレーム単位の観測の集約。各分類器は交換可能。"""
from dataclasses import dataclass
from .timer import TimerReader
from .cost import CostReader,gauge_visual
from .pause import PauseReader
from .auto import AutoReader

@dataclass
class Observation:
    frame: int
    elapsed: str
    elapsed_num: int
    elapsed_den: int
    timer_ms: int | None
    timer_score: float
    timer_candidate: str
    cost: int | None
    cost_score: float
    pause: str
    pause_score: float
    auto: str
    auto_score: float
    gauge_blue_fraction: float
    battle: int | None = None
    timer_consistency: str = "unchecked"

class Reader:
    def __init__(self,p):
        self.p=p
        self.timer=TimerReader(p)
        self.cost=CostReader(p)
        self.pause=PauseReader(p)
        self.auto=AutoReader(p)
    def read(self,crops,frame,elapsed,elapsed_num,elapsed_den):
        timer,ts,tc=self.timer.read(crops)
        cost,cs=self.cost.read(crops)
        paused,ps=self.pause.read(crops)
        auto,aus=self.auto.read(crops)
        # PAUSEが見えないだけでは通常戦闘とは断定しない。
        pause="visible" if paused else "not_visible" if timer is not None and auto!="unknown" else "unknown"
        return Observation(frame,elapsed,elapsed_num,elapsed_den,timer,ts,tc,cost,cs,pause,ps,auto,aus,gauge_visual(crops["gauge"]))
