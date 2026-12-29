import av
import numpy as np
import pytest
from ba_tl.ai_review import make,preview,validate,write_json,read_json
from ba_tl.recognition.ex_candidates import write_ex_candidates

@pytest.fixture
def fixture(tmp_path):
    video=tmp_path/'sample.mkv'
    with av.open(str(video),'w') as out:
        st=out.add_stream('ffv1',rate=30)
        c=st.codec_context
        c.width,c.height,c.pix_fmt=128,72,'yuv420p'
        for i in range(90):
            frame=av.VideoFrame.from_ndarray(np.full((72,128,3),i,dtype=np.uint8),format='rgb24')
            for p in st.encode(frame):out.mux(p)
        for p in st.encode():out.mux(p)
    detail=tmp_path/'02_詳細版'
    detail.mkdir()
    write_json(detail/'analysis.json',{})
    rows=[]
    for i in range(1,5):
        for kind in ['start','end']:
            rows.append(dict(observation_kind='slot_selected_'+kind,event_id=f'b1_e{i}'+kind,
                         frame_first=i*17,frame_last=i*17+(5 if kind=='end' else 0),slot_id=0))
    csv=write_ex_candidates(rows,detail,'test')[1]
    ui=detail/'ui.csv'
    ui.write_text('frame,elapsed_num,elapsed_den,battle,cost,auto,timer_text\n'+''.join(
        f'{i},{i},30,1,{3 if i%17>=5 else 6},off,02:00.000\n' for i in range(90)))
    art=dict(battle_csvs=[(1,csv)],cards_dbs={},opening_jsons={},ui_csv=ui,
             targets_json=None,label_overrides_json=None,boss_hp_json=None,groggy_json=None)
    return video,tmp_path,art

@pytest.mark.parametrize('mode,page,count,images',[('lite',1,3,1),('lite',2,1,1),('full',1,4,2)])
def test_render(fixture,mode,page,count,images):
    folder=make(*fixture,mode,page)
    data=read_json(folder/'packet.json')
    assert len(list(folder.glob('*.jpg')))==images
    assert sum(map(len,data['batches'].values()))==count
    key=data['batches']['001'][0]
    ans=dict(packet=data['packet'],sheet='001',answers=[
        dict(id=key,student='ミカ[C]',target='左ピラー',status='ok',note='')])
    write_json(folder/'回答'/'001.json',ans)
    dest,n,left=preview(*fixture,folder)
    assert n==1 and left==3
    assert 'ミカ[C](左ピラー)' in (dest/'AI確認後_下書き.txt').read_text(encoding='utf-8-sig')
    art=fixture[2]
    manual=folder/'manual.json'
    write_json(manual,{'labels':{key:'ウイ'}})
    art['label_overrides_json']=manual
    dest,n,left=preview(*fixture,folder)
    assert left==4 and read_json(dest/'labels.json')['labels'][key]=='ウイ'
    assert not read_json(dest/'targets.json')['targets']
    art['ui_csv'].write_bytes(b'new')
    with pytest.raises(ValueError):preview(*fixture,folder)

@pytest.mark.parametrize('bad',['id','packet','sheet','status','note','duplicate'])
def test_validate(bad):
    item=dict(id='a',student='',target='',status='review',note='')
    data=dict(packet='a',sheet='001',answers=[item])
    if bad=='duplicate':data['answers'].append(item)
    elif bad in data:data[bad]='wrong'
    else:item[bad]='wrong\n'
    with pytest.raises(ValueError):validate(data,dict(packet='a',batches={'001':['a']}),'001')

def test_lite_resume(fixture):
    for page in [1,2,1]:
        root=make(*fixture,'lite',page)
        data=read_json(root/'packet.json')
        key=data['batches']['001'][0]
        ans=dict(packet=data['packet'],sheet='001',answers=[
            dict(id=key,student='ミカ' if page==2 or 'first' not in locals() else 'ウイ',target='本体',status='ok',note='')])
        write_json(root/'回答'/'001.json',ans)
        dest,n,left=preview(*fixture,root)
        if page==2:
            assert (n,left)==(2,2)
        first=True
    assert (n,left)==(2,3)


def test_ok_with_benign_note_is_adopted_but_suspect_note_held(fixture):
    folder = make(*fixture, "lite", 1)
    data = read_json(folder / "packet.json")
    keys = data["batches"]["001"]
    ans = dict(
        packet=data["packet"],
        sheet="001",
        answers=[
            dict(id=keys[0], student="水着ホシノ", target="自己", status="ok", note="左上ポップアップから確認"),
            dict(id=keys[1], student="臨戦リオ", target="本体", status="ok", note="キャンセルの疑いあり"),
        ],
    )
    write_json(folder / "回答" / "001.json", ans)
    dest, n, left = preview(*fixture, folder)
    assert n == 2
    labels = read_json(dest / "labels.json")["labels"]
    assert labels.get(keys[0]) == "水着ホシノ"
    assert keys[1] not in labels
