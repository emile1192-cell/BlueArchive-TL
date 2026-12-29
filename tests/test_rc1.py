from pathlib import Path
import json
import av
import numpy as np
import pytest
from ba_tl import review
from ba_tl.cache import finish_cache, sha256_file, write_json
from ba_tl.menu import find_video_artifacts
from ba_tl.export_tl import format_battle_draft
from ba_tl.tl_postprocess import merge_split_selections,format_decimal_cost
from ba_tl.recognition.alignment import Alignment
from ba_tl.recognition.student_cards import build_gallery

def test_cache(tmp_path):
    video = tmp_path / 'A.mp4'
    video.write_bytes(b'A')
    detail = tmp_path/'A'/'02_詳細版'
    detail.mkdir(parents=True)
    p = detail/'A_b1_ex_candidates.csv'
    p.write_bytes(b'A')
    work = tmp_path/'work'
    rec = work/'a'/'recognition'/'run'
    rec.mkdir(parents=True)
    ui = rec/'ui.csv'
    ui.write_bytes(b'A')
    finish_cache(rec, {'source_sha256':sha256_file(video)}, ['ui.csv'])
    record,d = review.begin(detail,rec,tmp_path,'A')
    def get():
        return find_video_artifacts(video,tmp_path,tmp_path,work)['ui_csv']
    assert get() is None
    review.complete(record,d,rec,[(1,p)])
    other = work/'b'/'recognition'/'run'/'ui.csv'
    other.parent.mkdir(parents=True)
    other.write_bytes(b'B')
    assert get()==ui
    video.write_bytes(b'B')
    assert get() is None
    video.write_bytes(b'A')
    p.write_bytes(b'changed')
    assert get() is None
    p.write_bytes(b'A')
    ui.write_bytes(b'changed')
    assert get() is None

@pytest.mark.parametrize('new,expect', [([2,3],['ウイ','']),([1,1],['','']),([2,1],['ウイ','ミカ[C]'])])
def test_restore(tmp_path,new,expect):
    p = tmp_path/'cards.json'
    old = [dict(signature=[1],label='ミカ[C]'),dict(signature=[2],label='ウイ')]
    write_json(p,dict(cards=[dict(label='',signature=[x],card_id=f'card_{i:02d}') for i,x in enumerate(new,1)]))
    review.restore(p,old)
    assert [r['label'] for r in review.read(p)['cards']]==expect

def test_alignment(tmp_path):
    p = tmp_path/'summary.json'
    write_json(p, dict(relock_history=[
        dict(target='timer',frame=3,dx=1,dy=-1),
        dict(target='cost',frame=5,dx=2,dy=0),
        dict(target='timer',frame=7,dx=0,dy=0)]))
    a = Alignment(p)
    x = np.arange(12).reshape(3,4)
    assert a.apply(2,x) is x and a.apply(7,x) is x
    assert a.apply(3,x)[1,0]==1 and a.apply(5,x)[1,0]==1
    assert not a.apply(4,x)[:,-1].any()

@pytest.mark.parametrize('fmt',['discord','draft'])
def test_export(tmp_path,fmt):
    f = tmp_path/'ex.csv'
    f.write_text('observation_kind,event_id,frame_first,frame_last,slot_id,timer_text\nslot_selected_start,e1,10,10,1,03:00.000\nslot_selected_end,e2,10,100,1,\n')
    rows = {i:dict(battle='1',auto='on' if 70<=i<110 else 'off',cost='6' if i<100 else '2',timer_text='03:00.000' if i==10 else '') for i in range(120)}
    def render():
        return '\n'.join(format_battle_draft(1,f,rows,event_labels={'e1':'ミカ[C]'},time_anchor='release',timer_search_frames=45,out_format=fmt,groggy_events=[dict(frame=50,timer_text='02:58.000'),dict(frame=105,timer_text='02:50.000')]))
    t=render()
    assert '03:00.000' not in t and '発動時刻要確認' in t
    assert t.index('02:58.000')<t.index('AUTO ON')<t.index('ミカ[C]')<t.index('02:50.000')<t.rindex('AUTO OFF')
    rows[100]['timer_text']='02:51.000'
    assert '02:51.000' in render() and '要確認' not in render()

@pytest.mark.parametrize('labels,drop,count',[({},False,2),({'a':'ミカ','b':'ミカ'},False,1),({'a':'ミカ','b':'ミカ'},True,2),({'a':'ミカ','b':'ミカ[C]'},False,2)])
def test_merge(labels,drop,count):
    rows = {i:dict(cost='5') for i in range(60)}
    if drop:
        rows[25]['cost']='2'
    events=[dict(event_id=k,frame_first=f,slot_id='0') for k,f in [('a',20),('b',50)]]
    assert len(merge_split_selections(events,labels,rows,8))==count

@pytest.mark.parametrize('cost,expected',[('-1','-1'),('0','0.0')])
def test_cost(cost,expected):
    assert format_decimal_cost(cost,{1:{'gauge_blue_fraction':'0'}},1,0.09,0)==expected

@pytest.mark.parametrize('fps',[30,60])
def test_gallery(tmp_path,fps):
    video=tmp_path/'x.mkv'
    with av.open(str(video),'w') as out:
        stream=out.add_stream('ffv1',rate=fps)
        stream.codec_context.width,stream.codec_context.height,stream.codec_context.pix_fmt=128,72,'yuv420p'
        for i in range(36):
            x=np.random.default_rng(i).integers(0,255,(72,128,3),dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(x,format='rgb24')):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    prof=tmp_path/'cards.json'
    box=[4,4,65,65]
    write_json(prof,dict(name='synthetic',size=[128,72],slots=[dict(slot_id=0,art=box,cost_badge=box,cancel=box)],speed=box,thresholds=dict(art_signature_size=[8,8])))
    csv=tmp_path/'ex.csv'
    csv.write_text('observation_kind,event_id,frame_first,frame_last,slot_id\nslot_card_changed,a,28,29,0\nslot_selected_start,b,30,30,0\n')
    db=tmp_path/'db.json'
    build_gallery(video,csv,prof,tmp_path/'sheet.png',db)
    assert review.read(db)['cards'][0]['rep_frame']>29

def test_pipeline_to_discord(tmp_path,monkeypatch):
    """Exercise orchestration, actual file IO and exports with synthetic recognizer outputs."""
    from ba_tl import run_all as app
    from ba_tl.recognition.ex_candidates import write_ex_candidates
    from ba_tl.export_tl import export_draft_txt
    video=tmp_path/'A.mp4'
    video.write_bytes(b'A')
    db=tmp_path/'database'
    cfg=tmp_path/'config.json'
    write_json(cfg, {})
    rec=tmp_path/'work'/'job'/'recognition'/'id'
    rec.mkdir(parents=True)
    (rec/'segments.csv').write_text('battle,start_frame,end_frame\n1,0,80\n')
    (rec/'ui.csv').write_text('frame,battle,cost,timer_text,auto,pause\n'+''.join(
        f'{i},1,{6 if i<50 else 2},02:30.000,off,hidden\n' for i in range(81)))
    finish_cache(rec,{'source_sha256':sha256_file(video)},['ui.csv','segments.csv'])
    monkeypatch.setattr(app,'run_stage',lambda *a,**kw:rec)
    monkeypatch.setattr(app,'setup_logging',lambda *a:None)
    def track(video,ui,profile,out,specs):
        rows=[dict(observation_kind='slot_selected_'+kind,event_id=key,slot_id=0,frame_first=20,frame_last=end)
              for key,kind,end in [('b1_e0001','start',20),('b1_e0002','end',50)]]
        return {1:(rows,*write_ex_candidates(rows,out,specs[0][3]))}
    monkeypatch.setattr(app,'run_card_tracking_multi',track)
    def gallery(video,csv,prof,png,out,summary):
        write_json(out,{'cards':[dict(label='ミカ',members=['b1_e0001'],signature=[1])]})
    monkeypatch.setattr(app,'build_gallery',gallery)
    for name in ['extract_opening_skills','export_boss_hp_sheet','detect_groggy_for_video']:
        monkeypatch.setattr(app,name,lambda *a,**kw:None)
    res=app.run_all_pipeline(video,config_path=cfg,db_dir=db,output_root=tmp_path,ui_profile=cfg,card_profile=cfg)
    assert 'ミカ' in Path(res['out_tl']).read_text(encoding='utf-8-sig')
    t=tmp_path/'A'/'02_詳細版'/'A_targets.template.json'
    assert review.read(t)['targets']['b1_e0001']['frame']==20
    art=find_video_artifacts(video,tmp_path,db,tmp_path/'work')
    out=tmp_path/'discord.txt'
    export_draft_txt(art['battle_csvs'],art['ui_csv'],out,cards_dbs=art['cards_dbs'],time_anchor='release',out_format='discord')
    assert 'ミカ' in out.read_text(encoding='utf-8-sig')

def test_immediate():
    from ba_tl.tl_postprocess import is_immediate_after
    a=dict(anchor_frame=10,frames=[10],timer_text='02:00.000')
    b=dict(anchor_frame=11,frames=[11],timer_text='')
    assert not is_immediate_after(a,b)
    b['timer_text']='01:58.500'
    assert is_immediate_after(a,b)
    b['timer_text']='01:58.499'
    assert not is_immediate_after(a,b)
