"""v1.1.0 改良点（生徒名照合・最速入力スロット推定・下部帯域高速化・GUI起動ヘルパー）のテスト。"""
import json
from pathlib import Path
import numpy as np

from ba_tl.export_tl import export_draft_txt
from ba_tl.recognition.alignment import Alignment
from ba_tl.recognition.viewport import normalize_frame
from ba_tl.tl_loaders import (
    apply_short_name,
    build_short_name_map,
    load_student_specs,
    resolve_student_spec,
    strip_student_state,
    student_name_aliases,
)


def test_student_name_aliases_and_state_stripping():
    assert strip_student_state("臨戦リオ[C]") == "臨戦リオ"
    assert strip_student_state("水着イブキ[お友達指定]") == "水着イブキ"
    aliases = student_name_aliases("ホシノ（水着）")
    assert "ホシノ（水着）" in aliases
    assert "ホシノ(水着)" in aliases
    assert "水着ホシノ" in aliases


def test_load_student_specs_resolves_variants_and_aliases(tmp_path: Path):
    p = tmp_path / "students.json"
    p.write_text(
        json.dumps(
            {
                "students": [
                    {"Id": 10045, "Name": "ホシノ（水着）", "SquadType": "Main", "short_name": "水ホシノ"},
                    {"Id": 10090, "Name": "リオ（臨戦）", "SquadType": "Main"},
                    {"Id": 10098, "Name": "ホシノ（臨戦）", "SquadType": "Main", "ex_cost": 4},
                    {"Id": 10099, "Name": "ホシノ（臨戦）", "SquadType": "Main", "ex_cost": 6},
                ],
                "short_names": {"ドレスアル": "ドアル", "水着ホシノ": "水ホシノ"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    specs = load_student_specs(p)
    assert resolve_student_spec(specs, "水着ホシノ")["id"] == 10045
    assert resolve_student_spec(specs, "ホシノ(水着)")["id"] == 10045
    assert resolve_student_spec(specs, "水ホシノ")["id"] == 10045
    assert resolve_student_spec(specs, "臨戦リオ[C]")["id"] == 10090

    # 同名別IDは上書きされず variants に両方保持される
    hoshino_armed = resolve_student_spec(specs, "臨戦ホシノ")
    assert hoshino_armed is not None
    assert len(hoshino_armed["variants"]) == 2
    assert {v["id"] for v in hoshino_armed["variants"]} == {10098, 10099}

    # 略称適用も SchaleDB 形式・攻略形式・状態付きすべて対応
    smap = build_short_name_map(specs)
    assert apply_short_name("ホシノ（水着）", smap) == "水ホシノ"
    assert apply_short_name("水着ホシノ[バフ]", smap) == "水ホシノ[バフ]"


def test_missed_cost_drop_infers_slot_from_card_change(tmp_path: Path):
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        "100,1.666,100,60,238000,03:58.000,0.9,03:58.000,6,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "102,1.700,102,60,237967,03:57.967,0.9,03:57.967,3,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_c0001,1,slot_card_changed,108,108,03:57.867,237867,2,3,3,0,observed,0.12,,,\n",
        encoding="utf-8",
    )
    out = tmp_path / "draft.txt"
    export_draft_txt(
        [(1, cand_csv)],
        ui_csv,
        out,
        cost_pre_offset=0,
        out_format="draft",
        include_cost_drop_missed=True,
        drop_match_window=100,
    )
    text = out.read_text(encoding="utf-8")
    assert "slot2" in text
    assert "cost_drop_only(slot2入替)" in text


def test_bottom_band_only_and_alignment_y_start_match_bottom_region(tmp_path: Path):
    rng = np.random.default_rng(7)
    ipad = rng.integers(0, 255, size=(1080, 1547, 3), dtype=np.uint8)
    full_bands = normalize_frame(ipad, (1920, 1080), ui_scale=1.03, ui_bands_only=True)
    bot_only = normalize_frame(ipad, (1920, 1080), ui_scale=1.03, bottom_band_only=True)
    # 下部280pxは完全一致、上部は計算省略で0
    assert np.array_equal(full_bands[800:], bot_only[800:])
    assert bot_only[:280].sum() == 0

    summary = tmp_path / "summary.json"
    summary.write_text(
        json.dumps({"relock_history": [{"frame": 10, "target": "timer", "dx": -19, "dy": 0, "cost_dx": -26, "cost_dy": -22}]}),
        encoding="utf-8",
    )
    al = Alignment(summary)
    shifted_full = al.apply(20, full_bands)
    shifted_bot = al.apply(20, full_bands, y_start=760)
    assert np.array_equal(shifted_full[782:], shifted_bot[782:])


def test_zero_cost_selection_does_not_swallow_following_auto_cost_drop(tmp_path: Path):
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        "100,1.666,100,60,238000,03:58.000,0.9,03:58.000,0,0.9,not_visible,0.0,on,0.9,0.4,1,supported\n"
        "140,2.333,140,60,237333,03:57.333,0.9,03:57.333,1,0.9,not_visible,0.0,on,0.9,0.2,1,supported\n"
        "145,2.416,145,60,237250,03:57.250,0.9,03:57.250,-4,0.9,not_visible,0.0,on,0.9,0.0,1,supported\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_selected_start,100,100,03:58.000,238000,2,0,0,0,observed,,unselected,selected,\n"
        "b1_e0002,1,slot_selected_end,100,104,03:57.933,237933,2,0,0,0,observed,,selected,unselected,\n",
        encoding="utf-8",
    )
    ov = tmp_path / "ov.json"
    ov.write_text('{"labels": {"b1_e0001": "水着キサキ", "f145": "ミカ[C]"}}', encoding="utf-8")
    out = tmp_path / "out.txt"
    export_draft_txt(
        [(1, cand_csv)],
        ui_csv,
        out,
        cost_pre_offset=0,
        label_overrides_json=ov,
        out_format="discord",
        include_cost_drop_missed=True,
        drop_match_window=120,
        time_anchor="release",
    )
    text = out.read_text(encoding="utf-8")
    assert "水着キサキ" in text
    assert "ミカ[C]" in text


def test_slot_set_matching_separates_fast_other_slot_and_preserves_multi_slot_change(tmp_path: Path):
    # ケース1: slot2 で 0コスト発動し、わずか 15f 後（after_window以内）に slot0 が消費＋入替 → 別スキルとして分離
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        "100,1.666,100,60,238000,03:58.000,0.9,03:58.000,5,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "118,1.966,118,60,237700,03:57.700,0.9,03:57.700,5,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "120,2.000,120,60,237667,03:57.667,0.9,03:57.667,2,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_selected_start,100,100,03:58.000,238000,2,5,5,0,observed,,unselected,selected,\n"
        "b1_e0002,1,slot_selected_end,100,105,03:57.917,237917,2,5,5,0,observed,,selected,unselected,\n"
        "b1_c0001,1,slot_card_changed,124,124,03:57.600,237600,0,2,2,0,observed,0.10,,,\n",
        encoding="utf-8",
    )
    ov = tmp_path / "ov.json"
    ov.write_text('{"labels": {"b1_e0001": "水着キサキ", "f120": "ミカ"}}', encoding="utf-8")
    out = tmp_path / "out1.txt"
    export_draft_txt(
        [(1, cand_csv)], ui_csv, out, cost_pre_offset=0, label_overrides_json=ov,
        out_format="discord", include_cost_drop_missed=True, drop_match_window=120, time_anchor="release",
    )
    txt1 = out.read_text(encoding="utf-8")
    assert "水着キサキ" in txt1 and "ミカ" in txt1

    # ケース2: slot0 発動時に slot0 と slot2 が同時入替 → slot0 が入替集合に含まれるため誤分裂しない
    cand_csv2 = tmp_path / "b2.csv"
    cand_csv2.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_selected_start,100,100,03:58.000,238000,0,5,5,0,observed,,unselected,selected,\n"
        "b1_e0002,1,slot_selected_end,100,118,03:57.700,237700,0,5,2,-3,observed,,selected,unselected,\n"
        "b1_c0001,1,slot_card_changed,122,122,03:57.633,237633,2,2,2,0,observed,0.08,,,\n"
        "b1_c0002,1,slot_card_changed,124,124,03:57.600,237600,0,2,2,0,observed,0.15,,,\n",
        encoding="utf-8",
    )
    out2 = tmp_path / "out2.txt"
    export_draft_txt(
        [(1, cand_csv2)], ui_csv, out2, cost_pre_offset=0, label_overrides_json=ov,
        out_format="discord", include_cost_drop_missed=True, drop_match_window=120, time_anchor="release",
    )
    skill_lines = [l for l in out2.read_text(encoding="utf-8").splitlines() if "コスト" in l]
    assert len(skill_lines) == 1
