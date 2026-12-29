"""1:1原寸ドアップ確認シート生成（closeup_sheet.py）のテスト。"""
from pathlib import Path
import av
import numpy as np
from PIL import Image

from ba_tl.recognition.closeup_sheet import export_closeup_sheets
from ba_tl.recognition.ex_candidates import write_ex_candidates


def test_export_closeup_sheets_generates_native_1to1_png(tmp_path: Path):
    video = tmp_path / "sample.mkv"
    with av.open(str(video), "w") as out:
        st = out.add_stream("ffv1", rate=30)
        c = st.codec_context
        c.width, c.height, c.pix_fmt = 1920, 1080, "yuv420p"
        for i in range(60):
            arr = np.full((1080, 1920, 3), (i * 4) % 255, dtype=np.uint8)
            fr = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for p in st.encode(fr):
                out.mux(p)
        for p in st.encode():
            out.mux(p)

    detail = tmp_path / "02_詳細版"
    detail.mkdir()
    rows = [
        dict(observation_kind="slot_selected_start", event_id="b1_e1", frame_first=20, frame_last=20, slot_id=0),
        dict(observation_kind="slot_selected_end", event_id="b1_e2", frame_first=20, frame_last=25, slot_id=0),
    ]
    csv_p = write_ex_candidates(rows, detail, "test")[1]
    ui_p = detail / "ui.csv"
    ui_p.write_text(
        "frame,elapsed_num,elapsed_den,battle,cost,auto,timer_text\n"
        + "".join(f"{i},{i},30,1,{3 if i >= 25 else 6},off,02:00.000\n" for i in range(60)),
        encoding="utf-8",
    )

    out_dir = tmp_path / "03_確認用画像"
    paths = export_closeup_sheets(video, csv_p, ui_p, out_dir, battle_id=1, per_page=4)
    assert len(paths) == 1
    assert paths[0].exists()
    with Image.open(paths[0]) as im:
        # 3 columns x 640px = 1920px wide, 1 event x 360px = 360px tall (1:1 native pixel!)
        assert im.size == (1920, 360)
