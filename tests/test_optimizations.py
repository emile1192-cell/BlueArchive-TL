"""最適化（高速quantile/BLAS・1パス抽出・FPS連動グロッキー・キャンセル疑いタグ）の回帰テスト。"""
from pathlib import Path
import numpy as np

from ba_tl.export_tl import format_battle_draft
from ba_tl.recognition.cards import _fast_median_channel, _fast_percentile
from ba_tl.recognition.glyphs import Matcher, _fast_two_percentiles, feature, luminance
from ba_tl.recognition.groggy import resolve_groggy_step
from ba_tl.tl_postprocess import (
    detect_missed_cost_drops,
    estimate_fps_scale,
    has_cost_drop_around,
    resolve_activation_frame,
)


def test_fast_percentiles_match_numpy_exactly():
    rng = np.random.default_rng(42)
    for size in (1, 2, 17, 100, 600, 2400):
        arr = rng.uniform(0.0, 255.0, size=size).astype(np.float32)
        v20, v92 = _fast_two_percentiles(arr, 20.0, 92.0)
        e20, e92 = np.percentile(arr, [20.0, 92.0])
        assert abs(v20 - float(e20)) < 1e-4
        assert abs(v92 - float(e92)) < 1e-4
        v85 = _fast_percentile(arr, 85.0)
        e85 = float(np.percentile(arr, 85.0))
        assert abs(v85 - e85) < 1e-4


def test_feature_and_matcher_blas_equivalence():
    rng = np.random.default_rng(7)
    gray = rng.uniform(10.0, 240.0, size=(28, 20)).astype(np.float32)
    f = feature(gray)
    assert f is not None and f.shape == (28, 20)
    m = Matcher({"a": [f], "b": [1.0 - f]})
    label, score, gap = m.match(f, threshold=0.8)
    assert label == "a"
    assert score > 0.999
    assert gap > 1.5


def test_resolve_groggy_step_scales_with_fps(monkeypatch):
    import ba_tl.recognition.groggy as gmod

    monkeypatch.setattr(gmod, "get_video_fps", lambda _p, default=30.0: 60.0)
    assert resolve_groggy_step(Path("dummy.mp4"), None) == 20
    assert resolve_groggy_step(Path("dummy.mp4"), 10) == 10

    monkeypatch.setattr(gmod, "get_video_fps", lambda _p, default=30.0: 30.0)
    assert resolve_groggy_step(Path("dummy.mp4"), None) == 10


def test_draft_marks_cancel_suspect_only_when_no_drop_and_no_card_change(tmp_path):
    csv_p = tmp_path / "b1.csv"
    csv_p.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,value_before,value_after,cost_before,cost_after,cost_delta,similarity,review_reason\n"
        # 1) ホバーキャンセル: コスト減なし・slot0入替なし -> キャンセル疑いが付く
        "b1_e0001,1,slot_selected_start,100,100,03:50.000,230000,0,unselected,selected,8,8,0,,\n"
        "b1_e0002,1,slot_selected_end,100,115,03:49.500,229500,0,selected,unselected,8,8,0,,\n"
        # 2) 0コスト相当発動: コスト減なしだがslot1入替あり -> キャンセル疑いは付かない
        "b1_e0003,1,slot_selected_start,200,200,03:46.000,226000,1,unselected,selected,8,8,0,,\n"
        "b1_e0004,1,slot_selected_end,200,210,03:45.700,225700,1,selected,unselected,8,8,0,,\n"
        "b1_e0005,1,slot_card_changed,212,216,03:45.500,225500,1,a,b,8,8,0,0.2,\n"
        # 3) 通常発動: コスト急減あり -> キャンセル疑いは付かない
        "b1_e0006,1,slot_selected_start,300,300,03:42.000,222000,2,unselected,selected,8,5,-3,,\n"
        "b1_e0007,1,slot_selected_end,300,310,03:41.700,221700,2,selected,unselected,8,5,-3,,\n",
        encoding="utf-8",
    )
    ui_rows = {}
    for f in range(90, 340):
        cost = "5" if f >= 312 else "8"
        ui_rows[f] = {"frame": str(f), "cost": cost, "timer_text": "03:45.000", "battle": "1", "auto": "off"}

    lines = format_battle_draft(1, csv_p, ui_rows, out_format="draft", time_anchor="start")
    ev_lines = [l for l in lines if l[:2].isdigit() and l[2] == "."]
    assert len(ev_lines) == 3
    assert "キャンセル疑い" in ev_lines[0]
    assert "キャンセル疑い" not in ev_lines[1]
    assert "キャンセル疑い" not in ev_lines[2]


def test_luminance_and_fast_median_are_bit_exact():
    rng = np.random.default_rng(123)
    rgb = rng.integers(0, 256, size=(90, 120, 3), dtype=np.uint8)
    assert np.array_equal(luminance(rgb), rgb.min(axis=2).astype(np.float32))
    for h, w in ((7, 9), (8, 10), (1, 1), (15, 16)):
        patch = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
        assert _fast_median_channel(patch) == float(np.median(patch.astype(np.float32)))


def test_matcher_match_batch_matches_single_match():
    rng = np.random.default_rng(99)
    templates = {
        str(d): [rng.uniform(0, 1, size=(12, 8)).astype(np.float32) for _ in range(1 + (d % 3))]
        for d in range(10)
    }
    m = Matcher(templates)
    feats = [
        templates["3"][0],
        None,
        np.zeros((12, 8), dtype=np.float32),
        templates["7"][1] + rng.normal(0, 0.05, size=(12, 8)).astype(np.float32),
        rng.uniform(0, 1, size=(12, 8)).astype(np.float32),
    ]
    batch = m.match_batch(feats, threshold=0.5, margin=0.05)
    singles = [m.match(f, threshold=0.5, margin=0.05) for f in feats]
    assert len(batch) == len(singles)
    for (bl, bs, bg), (sl, ss, sg) in zip(batch, singles):
        assert bl == sl
        assert abs(bs - ss) < 1e-5
        assert abs(bg - sg) < 1e-5


def test_estimate_fps_scale():
    ui_30 = {f: {"elapsed_num": str(f), "elapsed_den": "30"} for f in range(100)}
    ui_60 = {f: {"elapsed_num": str(f), "elapsed_den": "60"} for f in range(100)}
    ui_empty = {f: {"cost": "5"} for f in range(10)}
    assert estimate_fps_scale(ui_30) == 1.0
    assert abs(estimate_fps_scale(ui_60) - 2.0) < 1e-6
    assert estimate_fps_scale(ui_empty) == 1.0


def test_resolve_activation_frame_prefers_release_nearest_and_scales_60fps():
    # 長押し [100, 180]: 直前スキルの残り減少が f=101 に被り、本命発動は f=179 (9 -> 5)
    ui_30 = {}
    for f in range(95, 190):
        if f <= 100:
            c = "7"
        elif f < 140:
            c = "4"
        elif f < 179:
            c = "9"
        else:
            c = "5"
        ui_30[f] = {"cost": c, "pause": "not_visible", "elapsed_num": str(f), "elapsed_den": "30"}
    act_f, pre_f, pre_c = resolve_activation_frame(ui_30, 100, 180)
    assert (act_f, pre_f, pre_c) == (179, 178, 9)

    # 60fps動画: end_frame=200 から 5フレーム後(83ms)の f=205 でコスト減少 -> 60fps自動スケールで捕捉
    ui_60 = {
        f: {
            "cost": "8" if f < 205 else "5",
            "pause": "not_visible",
            "elapsed_num": str(f),
            "elapsed_den": "60",
        }
        for f in range(180, 220)
    }
    act_f60, pre_f60, pre_c60 = resolve_activation_frame(ui_60, 190, 200)
    assert (act_f60, pre_f60, pre_c60) == (205, 204, 8)


def test_cost_glitch_guards_and_verified_one_cost_rescue():
    # 上向きスパイク (4 -> 8 -> 4) と 下向き1f誤読 (7 -> 3 -> 7) はどちらも実コスト減少と見なさない
    ui_up = {f: {"cost": "8" if f == 110 else "4", "pause": "not_visible", "battle": "1"} for f in range(100, 130)}
    assert not has_cost_drop_around(ui_up, 105, 115)

    ui_down = {f: {"cost": "3" if f == 110 else "7", "pause": "not_visible", "battle": "1"} for f in range(100, 130)}
    assert detect_missed_cost_drops(ui_down, 1, []) == []
    assert resolve_activation_frame(ui_down, 105, 115) == (115, None, None)

    # 1コスト軽減スキル裏発動 (5 -> 4 継続 + 強いカード入替) は救出される
    ui_one = {
        f: {"cost": "5" if f < 120 else "4", "pause": "not_visible", "battle": "1", "auto": "off", "timer_text": "03:40.000"}
        for f in range(100, 150)
    }
    card_changes = [{"frame_first": "126", "slot_id": "2", "similarity": "0.18"}]
    missed = detect_missed_cost_drops(ui_one, 1, [], card_changes=card_changes)
    assert len(missed) == 1
    assert missed[0]["frame"] == 120
    assert missed[0]["cost_before"] == "5" and missed[0]["cost_after"] == "4"

    # カード入替の無い単なる -1 変動は誤検出しない
    assert detect_missed_cost_drops(ui_one, 1, [], card_changes=[]) == []

    # .99境界の1コスト消費 (5 -> 4 -> 5 だがゲージが大きく減りカード入替あり) は救出
    ui_one_99 = {
        f: {
            "cost": "4" if f == 120 else "5",
            "gauge_blue_fraction": "0.54" if f < 120 else ("0.44" if f == 120 else "0.45"),
            "pause": "not_visible",
            "battle": "1",
            "auto": "off",
            "timer_text": "03:40.000",
        }
        for f in range(100, 150)
    }
    missed_99 = detect_missed_cost_drops(ui_one_99, 1, [], card_changes=card_changes)
    assert len(missed_99) == 1 and missed_99[0]["frame"] == 120
