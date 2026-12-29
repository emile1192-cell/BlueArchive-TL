"""グロッキーゲージ自動検出（groggy.py）および export_tl 差し込みのユニットテスト。"""
import json
from pathlib import Path
import numpy as np

from ba_tl.export_tl import export_draft_txt
from ba_tl.recognition.groggy import detect_groggy_events, measure_groggy_fill


def test_measure_groggy_fill_tracks_left_to_right_and_rejects_noise():
    bar_box = (635, 89, 1365, 95)
    rgb = np.full((1080, 1920, 3), 30, dtype=np.uint8)

    # 未充填
    assert measure_groggy_fill(rgb, bar_box) == 0.0

    # 右端だけ黄色（爆発ノイズ等）は左端から繋がっていないので 0.0
    rgb[89:95, 1200:1360] = (240, 200, 30)
    assert measure_groggy_fill(rgb, bar_box) == 0.0

    # 左端から 50% 充填
    rgb[89:95, 1200:1360] = 30
    rgb[89:95, 635:1000] = (245, 205, 35)
    fill = measure_groggy_fill(rgb, bar_box)
    assert fill is not None and 0.48 <= fill <= 0.52

    # 白ダイアログ（PAUSE / スキル説明バナー）遮蔽時は None
    rgb[89:95, 635:1365] = (235, 238, 240)
    assert measure_groggy_fill(rgb, bar_box) is None


def test_detect_groggy_events_and_export_tl_insertion(tmp_path: Path):
    samples = [
        {"frame": 100, "timer_text": "03:50.000", "fill": 0.20},
        {"frame": 110, "timer_text": "03:49.833", "fill": 0.55},
        {"frame": 120, "timer_text": "03:49.667", "fill": 0.85},
        {"frame": 130, "timer_text": "03:49.500", "fill": 0.96},
        {"frame": 140, "timer_text": "03:49.333", "fill": 0.92},
        {"frame": 150, "timer_text": "03:49.167", "fill": 0.10},
        {"frame": 160, "timer_text": "03:49.000", "fill": 0.05},
        {"frame": 170, "timer_text": "03:48.833", "fill": 0.05},
    ]
    evs = detect_groggy_events(samples)
    assert len(evs) == 1
    assert evs[0]["timer_text"] == "03:49.333"
    assert evs[0]["peak_fill"] >= 0.90

    # export_tl で Discord 版と詳細版の両方に時刻順差し込みされること
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        "100,1.666,100,60,230000,03:50.000,0.9,03:50.000,5,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "200,3.333,200,60,228333,03:48.333,0.9,03:48.333,6,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_selected_start,100,100,03:50.000,230000,0,5,5,0,observed,,unselected,selected,\n"
        "b1_e0002,1,slot_selected_start,200,200,03:48.333,228333,1,6,6,0,observed,,unselected,selected,\n",
        encoding="utf-8",
    )
    g_json = tmp_path / "groggy.json"
    g_json.write_text(json.dumps({"battles": {"1": {"events": evs}}}), encoding="utf-8")

    out_discord = tmp_path / "out_discord.txt"
    export_draft_txt([(1, cand_csv)], ui_csv, out_discord, out_format="discord", groggy_json=g_json)
    txt = out_discord.read_text(encoding="utf-8")
    assert "★グロッキー (03:49.333)" in txt
    assert txt.index("03:50.000") < txt.index("★グロッキー (03:49.333)") < txt.index("03:48.333")


def test_detect_groggy_ignores_brief_cutin_dip():
    """EXカットイン等で1〜2サンプルだけ0.0に落ちたあと元に戻る場合は誤検出しないこと。"""
    samples = [
        {"frame": 100, "timer_text": "03:00.000", "fill": 0.85},
        {"frame": 110, "timer_text": "02:59.833", "fill": 0.88},
        {"frame": 120, "timer_text": "02:59.667", "fill": 0.00},
        {"frame": 130, "timer_text": "02:59.500", "fill": 0.00},
        {"frame": 140, "timer_text": "02:59.333", "fill": 0.88},
        {"frame": 150, "timer_text": "02:59.167", "fill": 0.90},
    ]
    assert detect_groggy_events(samples, min_low_samples=3) == []
