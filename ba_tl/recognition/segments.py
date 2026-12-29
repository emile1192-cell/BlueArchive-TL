"""連続フレームによる時計整合性、凸候補、ポーズ/AUTOイベント。"""
from dataclasses import dataclass,asdict
from fractions import Fraction

@dataclass
class Segment:
    battle: int
    start_frame: int
    end_frame: int
    start_elapsed: str
    end_elapsed: str
    first_timer_ms: int
    last_timer_ms: int
    status: str

def _time(r):
    return Fraction(r.elapsed_num,r.elapsed_den)

def annotate(rows):
    """前後で支持される観測を識別。未知値は決して補間しない。"""
    valid=[i for i,r in enumerate(rows) if r.timer_ms is not None]
    def compatible(a,b):
        dt=float(_time(b)-_time(a))
        delta=a.timer_ms-b.timer_ms
        # pause/等速/倍速を許容する。時計の逆向き変化は不支持。
        return 0<=dt<=.25 and -2<=delta<=dt*3200+100
    for j,i in enumerate(valid):
        r=rows[i]
        supported=(j>0 and compatible(rows[valid[j-1]],r)) or (j+1<len(valid) and compatible(r,rows[valid[j+1]]))
        r.timer_consistency="supported" if supported else "isolated"
    for r in rows:
        if r.timer_ms is None:
            r.timer_consistency="unread"
    # 2秒以上の時計消失、あるいは大幅な残り時間増加で凸候補を分割。
    # スキル演出中の時計消失もあり、断定はしない。
    segments=[]; group=[]
    for i in valid:
        r=rows[i]
        if r.timer_consistency!="supported":
            continue
        if group:
            prev=rows[group[-1]]
            if (r.timer_ms-prev.timer_ms>30000 or
                (_time(r)-_time(prev)>2 and r.timer_ms-prev.timer_ms>3500)):
                segments.append(group); group=[]
        group.append(i)
    if group:segments.append(group)
    result=[]
    for number,g in enumerate(segments,1):
        first,last=rows[g[0]],rows[g[-1]]
        # 1秒以上の時計観測を含むものだけ候補にする。単発誤読は未割当。
        if _time(last)-_time(first)<1:
            continue
        battle=len(result)+1
        for i in range(g[0],g[-1]+1):
            rows[i].battle=battle
        result.append(Segment(battle,first.frame,last.frame,first.elapsed,last.elapsed,
                              first.timer_ms,last.timer_ms,"candidate"))
    return result

def events(rows):
    """観測した状態の変化をその先頭フレームで記録（クリック時刻ではない）。"""
    out=[]
    for field in ("pause","auto"):
        previous=None
        for r in rows:
            current=getattr(r,field)
            if current!=previous:
                out.append({"type":field,"state":current,"frame":r.frame,"elapsed":r.elapsed,
                            "battle":r.battle,"timer_ms":r.timer_ms,"timer_consistency":r.timer_consistency})
                previous=current
    return sorted(out,key=lambda e:(e["frame"],e["type"]))

def review_ranges(rows):
    out=[]; current=None
    for r in rows:
        reasons=[]
        if r.battle is not None:
            if r.timer_consistency!="supported": reasons.append("timer")
            if r.cost is None: reasons.append("cost")
            if r.pause=="unknown": reasons.append("pause")
            if r.auto=="unknown": reasons.append("auto")
        reason="|".join(reasons)
        if current is not None and (reason!=current["reason"] or r.frame!=current["end_frame"]+1):
            out.append(current); current=None
        if reason:
            if current is None:
                current={"start_frame":r.frame,"end_frame":r.frame,"start_elapsed":r.elapsed,
                         "end_elapsed":r.elapsed,"reason":reason}
            else:
                current["end_frame"]=r.frame;current["end_elapsed"]=r.elapsed
    if current is not None:out.append(current)
    return out
