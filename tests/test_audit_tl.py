from pathlib import Path
from ba_tl.audit_tl import audit_battle, write_audit_report
from ba_tl.recognition.ex_candidates import load_ui_rows


def test_audit_detects_missed_cost_drop_and_zero_cost(tmp_path: Path):
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        "100,1.666,100,60,238000,03:58.000,0.9,03:58.000,0,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "300,5.000,300,60,235000,03:55.000,0.9,03:55.000,6,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "305,5.083,305,60,234917,03:54.917,0.9,03:54.917,3,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_selected_start,100,100,03:58.000,238000,0,0,0,0,observed,,unselected,selected,\n",
        encoding="utf-8",
    )
    ui_rows = load_ui_rows(ui_csv)
    res = audit_battle(1, cand_csv, ui_rows, match_window_frames=60)
    assert len(res["missed_candidates"]) == 1
    assert res["missed_candidates"][0]["frame"] == 305
    assert len(res["zero_cost_events"]) == 1
    assert len(res["no_drop_events"]) == 1

    out_md = tmp_path / "audit.md"
    write_audit_report([res], out_md)
    text = out_md.read_text(encoding="utf-8")
    assert "f=305" in text
    assert "コスト `6 -> 3`" in text


def test_audit_detects_zero_cost_watermark_card_change(tmp_path: Path):
    """選択検出もコスト急減も無いが、強いカード入替(sim<0.25)が起きた0コスト/透かし被り発動候補を拾える。"""
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        "100,1.666,100,60,238000,03:58.000,0.9,03:58.000,3,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "500,8.333,500,60,230000,03:50.000,0.9,03:50.000,3,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_card_changed,500,504,03:50.000,230000,2,3,3,0,observed,0.12,ref_f499,new_f504,\n",
        encoding="utf-8",
    )
    ui_rows = load_ui_rows(ui_csv)
    res = audit_battle(1, cand_csv, ui_rows, match_window_frames=60)
    assert len(res["card_change_candidates"]) == 1
    assert res["card_change_candidates"][0]["frame"] == 500
    assert res["card_change_candidates"][0]["slot_id"] == "2"

    out_md = tmp_path / "audit.md"
    write_audit_report([res], out_md)
    text = out_md.read_text(encoding="utf-8")
    assert "0コスト／透かし被り発動候補" in text
    assert "f=500" in text
