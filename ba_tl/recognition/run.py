"""全フレーム認識を既存PTSインデックスと照合してCSV保存。"""
from dataclasses import asdict,fields
from pathlib import Path
import csv
import logging
import hashlib
import json
import numpy as np
from ..cache import sha256_file, valid_cache, staging_folder, finish_cache, write_json
from ..frame_index import read_index
from ..video import iter_frames
from ..timing import decimal_seconds
from .reader import Reader,Observation
from .relock import ShiftTracker
from .viewport import get_viewport_spec, normalize_frame
from .profile import load_profile
from .timer import clock_text
from .segments import annotate,events,review_ranges,Segment

VERSION=1
DEFAULT_PROFILE=Path(__file__).resolve().parents[2]/"profiles"/"hodo_1920x1080.json"

def csv_out(path,fieldnames,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def recognition(path,job,index_path,source_hash,stream,profile_path=DEFAULT_PROFILE,start=0,end=None,force=False):
    profile=load_profile(profile_path)
    stamps=list(read_index(index_path)); total=len(stamps)
    end=total-1 if end is None else end
    if not 0<=start<=end<total:
        raise ValueError(f"フレーム範囲は0～{total-1}")
    profile_hashes=[sha256_file(x) for x in profile.files]
    code_files=sorted(Path(__file__).resolve().parent.glob("*.py"))
    code_hashes={x.name:sha256_file(x) for x in code_files}
    identity={"stage":"recognition","version":VERSION,"source_sha256":source_hash,
              "stream":stream,"index_sha256":sha256_file(index_path),
              "profile_sha256":profile_hashes,"code_sha256":code_hashes,"numpy":np.__version__,"start":start,"end":end}
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    final=job/"recognition"/key
    if not force and valid_cache(final,identity):
        logging.info("UI認識キャッシュ再利用: %s",final)
        return final
    reader=Reader(profile); base=stamps[0].media_time; rows=[]
    vp=get_viewport_spec(path)
    shifter=ShiftTracker(max_shift=24)
    with staging_folder(final) as temp:
        for stamp,frame in iter_frames(path,stream):
            n=stamp.number
            if n>=total or stamp!=stamps[n]:
                raise ValueError(f"再デコードのPTS/連番不一致: {n}")
            if n>=start:
                t=stamp.media_time-base
                rgb=normalize_frame(frame.to_ndarray(format="rgb24"),profile.size,active_bbox=vp["active_bbox"],ui_scale=vp["ui_scale"],ui_bands_only=True)
                crops=profile.crop_shifted(rgb,shifter.dx,shifter.dy,shifter.box_shifts)
                obs=reader.read(crops,n,decimal_seconds(t),t.numerator,t.denominator)
                if shifter.maybe_relock(n,rgb,profile,reader.timer,obs.timer_ms,reader.cost,obs.cost):
                    logging.info("ROI自動再ロック: f=%s timer=(%+d,%+d) cost=(%+d,%+d)",n,shifter.dx,shifter.dy,shifter.cost_dx,shifter.cost_dy)
                    crops=profile.crop_shifted(rgb,shifter.dx,shifter.dy,shifter.box_shifts)
                    obs=reader.read(crops,n,decimal_seconds(t),t.numerator,t.denominator)
                rows.append(obs)
            if len(rows)>0 and len(rows)%1000==0 and n>=start:
                logging.info("UI認識: %s/%sフレーム",len(rows),end-start+1)
            if n==end and end<total-1:break
        if len(rows)!=end-start+1:
            raise ValueError("認識数がインデックスと一致しません")
        if (sha256_file(path)!=source_hash or [sha256_file(x) for x in profile.files]!=profile_hashes
            or {x.name:sha256_file(x) for x in code_files}!=code_hashes):
            raise ValueError("解析中に入力が変更されました")
        segs=annotate(rows)
        def export_rows():
            for r in rows:
                d=asdict(r)
                d["timer_text"]=clock_text(r.timer_ms)
                yield d
        csv_out(temp/"ui.csv",[f.name for f in fields(Observation)]+["timer_text"],export_rows())
        csv_out(temp/"segments.csv",[f.name for f in fields(Segment)],map(asdict,segs))
        csv_out(temp/"events.csv",["type","state","frame","elapsed","battle","timer_ms","timer_consistency"],events(rows))
        csv_out(temp/"review.csv",["start_frame","end_frame","start_elapsed","end_elapsed","reason"],review_ranges(rows))
        summary={"profile":profile.name,"frames":len(rows),"start_frame":start,"end_frame":end,
                 "timer_read":sum(r.timer_ms is not None for r in rows),
                 "timer_supported":sum(r.timer_consistency=="supported" for r in rows),
                 "cost_read":sum(r.cost is not None for r in rows),
                 "pause_visible":sum(r.pause=="visible" for r in rows),
                 "auto_read":sum(r.auto!="unknown" for r in rows),
                 "battle_candidates":len(segs),
                 "relock_history":shifter.relock_history,
                 "warning":"観測値・凸候補であり確定TLではありません。未読値は補間していません。"}
        write_json(temp/"summary.json",summary)
        finish_cache(temp,identity,["ui.csv","segments.csv","events.csv","review.csv","summary.json"])
    logging.info("UI認識完了: %s",final)
    return final
