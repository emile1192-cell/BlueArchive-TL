from pathlib import Path
from fractions import Fraction
import numpy as np
import pytest
from ba_tl.recognition.glyphs import Matcher,feature
from ba_tl.recognition.profile import load_profile
from ba_tl.recognition.run import DEFAULT_PROFILE
from ba_tl.recognition.reader import Observation,Reader
from ba_tl.recognition.timer import clock_text
from ba_tl.recognition.segments import annotate,events,review_ranges

def obs(i,ms,cost=3,pause="not_visible",auto="off"):
    t=Fraction(i,60)
    return Observation(i,str(float(t)),t.numerator,t.denominator,ms,0.95,"",cost,.9,pause,.9,auto,.9,0.)

def test_profile_and_crops():
    p=load_profile(DEFAULT_PROFILE)
    assert set(p.templates["timer"])==set("0123456789")
    a=np.zeros((1080,1920,3),np.uint8)
    assert p.crop(a)["timer"].shape==(34,160,3)
    with pytest.raises(ValueError):p.crop(a[:540])

def test_blank_frame_is_not_clock():
    p=load_profile(DEFAULT_PROFILE)
    r=Reader(p).read(p.crop(np.zeros((1080,1920,3),np.uint8)),0,"0",0,1)
    assert r.timer_ms is None and r.cost is None
    assert r.auto=="unknown" and r.pause=="unknown"

def test_match_margin_and_no_contrast():
    m=np.array([[1,0,0],[0,1,0],[0,0,1]],np.float32)
    matcher=Matcher({"a":[m],"b":[np.fliplr(m)]})
    assert matcher.match(m,.8,.1)[0]=="a"
    assert matcher.match(None,.5)[0] is None
    assert feature(np.zeros((4,4))) is None
    assert Matcher({"a":[m],"b":[m]}).match(m,.8,.1)[0] is None

def test_timer_format():
    assert clock_text(231133)=="03:51.133"
    assert clock_text(None)==""
    assert clock_text(0)=="00:00.000"

def test_clock_does_not_interpolate_and_pause_events():
    rows=[obs(i,240000-16*i) for i in range(100)]
    rows[25].timer_ms=None;rows[25].cost=None
    for i in [30,31,33]:
        rows[i].pause="visible"
    segs=annotate(rows)
    assert len(segs)==1
    assert rows[25].timer_ms is None and rows[25].timer_consistency=="unread"
    ev=[e for e in events(rows) if e["type"]=="pause" and e["state"]=="visible"]
    assert [e["frame"] for e in ev]==[30,33]
    assert any(r["start_frame"]==25 and "timer" in r["reason"] for r in review_ranges(rows))

def test_battle_large_reset():
    rows=[obs(i,10000-16*i) for i in range(61)]
    rows += [obs(i,240000-16*(i-61)) for i in range(61,123)]
    segs=annotate(rows)
    assert len(segs)==2
    assert [s.start_frame for s in segs]==[0,61]

def test_isolated_clock_is_not_supported():
    rows=[obs(i,None) for i in range(100)]
    rows[10].timer_ms=12300
    assert annotate(rows)==[]
    assert rows[10].timer_consistency=="isolated"

def test_recognition_pipeline_cache(tmp_path):
    import av,csv,json
    from PIL import Image
    from ba_tl.config import Config
    from ba_tl.pipeline import run_stage
    src=tmp_path/"試験.mp4"
    with av.open(str(src),"w") as out:
        s=out.add_stream("mpeg4",rate=25)
        s.codec_context.width=1920;s.codec_context.height=1080;s.codec_context.pix_fmt="yuv420p"
        for i in range(4):
            f=av.VideoFrame.from_image(Image.new("RGB",(1920,1080),(0,0,0)))
            f.pts=i;f.time_base=Fraction(1,25)
            for packet in s.encode(f):out.mux(packet)
        for packet in s.encode():out.mux(packet)
    cfg=Config(tmp_path/"work")
    result=run_stage("recognize",src,cfg,start=1,end=3)
    with (result/"ui.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    assert [int(r["frame"]) for r in rows]==[1,2,3]
    assert Fraction(int(rows[0]["elapsed_num"]),int(rows[0]["elapsed_den"]))==Fraction(1,25)
    assert all(not r["timer_ms"] for r in rows)
    assert json.loads((result/"summary.json").read_text())["frames"]==3
    t=(result/"ui.csv").stat().st_mtime_ns
    assert run_stage("recognize",src,cfg,start=1,end=3)==result
    assert (result/"ui.csv").stat().st_mtime_ns==t
    (result/"ui.csv").write_text("broken")
    run_stage("recognize",src,cfg,start=1,end=3)
    assert (result/"ui.csv").read_text(encoding="utf-8-sig")!="broken"
