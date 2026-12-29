"""全14ボスプリセット辞書・動画名自動判定・AIプロンプト自動切替のテスト。"""
from pathlib import Path
import av
import numpy as np

from ba_tl.ai_review import make, write_json
from ba_tl.recognition.ex_candidates import write_ex_candidates
from ba_tl.tl_loaders import find_boss_preset, load_boss_presets


def test_all_15_boss_presets_loaded_and_inferred():
    bosses = load_boss_presets()
    assert len(bosses) >= 15
    names = {b["name"] for b in bosses}
    for expected in (
        "ホド", "ヒエロニムス", "ビナー", "ケセド", "シロ＆クロ",
        "ペロロジラ", "カイテンジャー", "ゴズ", "グレゴリオ",
        "ホバークラフト", "クロカゲ", "ゲブラ", "イェソド", "ドラム缶ガニ", "悪夢急行",
    ):
        assert expected in names

    assert find_boss_preset("【ブルアカ】総力戦 ゲブラ Lunatic 3凸.mp4")["name"] == "ゲブラ"
    assert find_boss_preset("大決戦 ヒエロ 爆発 Torment.mp4")["name"] == "ヒエロニムス"
    assert find_boss_preset("ホバクラ 2凸.mp4")["name"] == "ホバークラフト"
    assert find_boss_preset("イエソド Lunatic.mp4")["name"] == "イェソド"
    assert find_boss_preset("ドラム缶ガニ 4凸.mp4")["name"] == "ドラム缶ガニ"
    assert find_boss_preset("総力戦 悪夢急行 Torment.mp4")["name"] == "悪夢急行"
    assert find_boss_preset("ナイトメアトレイン 2凸.mp4")["name"] == "悪夢急行"


def test_ai_review_injects_boss_specific_prompt_hint(tmp_path: Path):
    video = tmp_path / "ゲブラ_Lunatic.mkv"
    with av.open(str(video), "w") as out:
        st = out.add_stream("ffv1", rate=30)
        c = st.codec_context
        c.width, c.height, c.pix_fmt = 128, 72, "yuv420p"
        for i in range(40):
            fr = av.VideoFrame.from_ndarray(np.full((72, 128, 3), i, dtype=np.uint8), format="rgb24")
            for p in st.encode(fr):
                out.mux(p)
        for p in st.encode():
            out.mux(p)
    detail = tmp_path / "02_詳細版"
    detail.mkdir()
    write_json(detail / "analysis.json", {})
    rows = [
        dict(observation_kind="slot_selected_start", event_id="b1_e1", frame_first=15, frame_last=15, slot_id=0),
        dict(observation_kind="slot_selected_end", event_id="b1_e2", frame_first=15, frame_last=20, slot_id=0),
    ]
    csv_p = write_ex_candidates(rows, detail, "test")[1]
    ui_p = detail / "ui.csv"
    ui_p.write_text(
        "frame,elapsed_num,elapsed_den,battle,cost,auto,timer_text\n"
        + "".join(f"{i},{i},30,1,{3 if i >= 20 else 6},off,02:00.000\n" for i in range(40)),
        encoding="utf-8",
    )
    art = dict(
        battle_csvs=[(1, csv_p)],
        cards_dbs={},
        opening_jsons={},
        ui_csv=ui_p,
        targets_json=None,
        label_overrides_json=None,
        boss_hp_json=None,
        groggy_json=None,
    )
    folder = make(video, tmp_path, art, "lite", 1)
    prompt = (folder / "001.txt").read_text(encoding="utf-8")
    assert "ラジエーター" in prompt
    assert "氷柱" in prompt
    assert "左右ピラー" not in prompt
