from pathlib import Path
from ba_tl.export_tl import export_draft_txt


def test_export_draft_txt_keeps_unknowns(tmp_path: Path):
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        "100,1.666,100,60,234000,03:54.000,0.9,03:54.000,4,0.9,not_visible,0.0,on,0.9,0.0,1,supported\n"
        "108,1.800,108,60,233867,03:53.867,0.9,03:53.867,0,0.9,not_visible,0.0,on,0.9,0.0,1,supported\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_selected_start,108,108,03:53.867,233867,0,0,0,0,observed,,unselected,selected,\n"
        "b1_e0002,1,speed_changed,110,110,03:53.800,233800,,0,0,0,observed,,normal,fast,\n",
        encoding="utf-8",
    )
    out = tmp_path / "draft.txt"
    export_draft_txt([(1, cand_csv)], ui_csv, out, source_label="sample.mp4", cost_pre_offset=8)
    text = out.read_text(encoding="utf-8")
    assert "03:53.867 コスト4 (選択時:0) slot0 [生徒未確定] [AUTO] (対象:不明) | f=108" in text
    assert "--- AUTO ON (03:54.000 | f=100) ---" in text
    assert "speed_changed" not in text


def test_export_draft_txt_applies_labels_and_schaledb_specs(tmp_path: Path):
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        "100,1.666,100,60,234000,03:54.000,0.9,03:54.000,5,0.9,not_visible,0.0,on,0.9,0.0,1,supported\n"
        "108,1.800,108,60,233867,03:53.867,0.9,03:53.867,5,0.9,not_visible,0.0,on,0.9,0.0,1,supported\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_selected_start,108,108,03:53.867,233867,0,5,5,0,observed,,unselected,selected,\n",
        encoding="utf-8",
    )
    cards_db = tmp_path / "cards_b1.json"
    cards_db.write_text(
        '{"cards": [{"card_id": "card_01", "label": "テスト生徒", "members": ["b1_e0001"]}]}',
        encoding="utf-8",
    )
    students_json = tmp_path / "students.json"
    students_json.write_text(
        '{"10000": {"Name": "テスト生徒", "SquadType": "Support", "Skills": {"Ex": {"Cost": [4, 3]}}}}',
        encoding="utf-8",
    )
    out = tmp_path / "draft.txt"
    export_draft_txt(
        [(1, cand_csv)],
        ui_csv,
        out,
        source_label="sample.mp4",
        cost_pre_offset=8,
        cards_dbs={1: cards_db},
        students_json=students_json,
    )
    text = out.read_text(encoding="utf-8")
    assert "03:53.867 コスト5 slot0 テスト生徒 [素コスト:3] [AUTO] (対象:不明) | f=108" in text


def test_export_draft_txt_merges_only_same_cost_split(tmp_path: Path):
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        "100,1.666,100,60,238000,03:58.000,0.9,03:58.000,6,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "105,1.750,105,60,237917,03:57.917,0.9,03:57.917,6,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "130,2.166,130,60,237500,03:57.500,0.9,03:57.500,3,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_selected_start,100,100,, ,1,6,6,0,observed,,unselected,selected,timer_unread\n"
        "b1_e0002,1,slot_selected_start,105,105,03:57.917,237917,1,6,6,0,observed,,unselected,selected,\n"
        "b1_e0003,1,slot_selected_start,130,130,03:57.500,237500,1,3,3,0,observed,,unselected,selected,\n",
        encoding="utf-8",
    )
    cards_db = tmp_path / "cards_b1.json"
    cards_db.write_text(
        '{"cards": [{"card_id": "card_01", "label": "生徒X", "members": ["b1_e0001", "b1_e0002", "b1_e0003"]}]}',
        encoding="utf-8",
    )
    out = tmp_path / "draft.txt"
    export_draft_txt([(1, cand_csv)], ui_csv, out, cards_dbs={1: cards_db}, cost_pre_offset=0, merge_gap_frames=90)
    text = out.read_text(encoding="utf-8")
    assert "検出件数: 2 件（元イベント: 3 件）" in text
    assert "01. 03:58.000 コスト6 slot1 生徒X (対象:不明) | f=100..105 (2件統合)" in text
    assert "02. 即 03:57.500 コスト3 slot1 生徒X (対象:不明) | f=130" in text


def test_export_draft_txt_applies_targets_json(tmp_path: Path):
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        "100,1.666,100,60,234000,03:54.000,0.9,03:54.000,3,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_selected_start,100,100,03:54.000,234000,0,3,3,0,observed,,unselected,selected,\n",
        encoding="utf-8",
    )
    targets_json = tmp_path / "targets.json"
    targets_json.write_text(
        '{"targets": {"b1_e0001": {"target": "ピラー", "part": "左", "target_kind": "enemy"}}}',
        encoding="utf-8",
    )
    out = tmp_path / "draft.txt"
    export_draft_txt([(1, cand_csv)], ui_csv, out, cost_pre_offset=0, targets_json=targets_json)
    text = out.read_text(encoding="utf-8")
    assert "(対象:ピラー:左)" in text


def test_export_discord_format_with_override_and_nearby_timer(tmp_path: Path):
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        "98,1.633,98,60,234100,03:54.100,0.9,03:54.100,3,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "100,1.666,100,60,,,0.0,,3,0.9,not_visible,0.0,off,0.9,0.0,1,unread\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_selected_start,100,100,,,0,3,3,0,review,,unselected,selected,timer_unread\n",
        encoding="utf-8",
    )
    ov = tmp_path / "ov.json"
    ov.write_text('{"labels": {"f100": "ココロ"}}', encoding="utf-8")
    tg = tmp_path / "tg.json"
    tg.write_text('{"targets": {"f100": "ミカ"}}', encoding="utf-8")
    out = tmp_path / "final.txt"
    export_draft_txt(
        [(1, cand_csv)],
        ui_csv,
        out,
        cost_pre_offset=0,
        label_overrides_json=ov,
        targets_json=tg,
        timer_search_frames=5,
        out_format="discord",
    )
    text = out.read_text(encoding="utf-8")
    assert "03:54.100[近接] コスト3 ココロ(ミカ)" in text
    assert "slot0" not in text
    assert "f=100" not in text


def test_lookup_cost_before_recovers_pre_drop_cost_for_auto(tmp_path: Path):
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        "90,1.500,90,60,235000,03:55.000,0.9,03:55.000,3,0.9,not_visible,0.0,on,0.9,0.0,1,supported\n"
        "91,1.516,91,60,234983,03:54.983,0.9,03:54.983,0,0.9,not_visible,0.0,on,0.9,0.0,1,supported\n"
        "100,1.666,100,60,234833,03:54.833,0.9,03:54.833,0,0.9,not_visible,0.0,on,0.9,0.0,1,supported\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_selected_start,100,100,03:54.833,234833,0,0,0,0,observed,,unselected,selected,\n",
        encoding="utf-8",
    )
    out = tmp_path / "auto.txt"
    export_draft_txt([(1, cand_csv)], ui_csv, out, cost_pre_offset=8, out_format="discord")
    text = out.read_text(encoding="utf-8")
    assert "03:54.833 コスト3 [生徒未確定] AUTO" in text


def test_export_hybrid_inserts_missed_cost_drop(tmp_path: Path):
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        "100,1.666,100,60,238000,03:58.000,0.9,03:58.000,3,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "400,6.666,400,60,233000,03:53.000,0.9,03:53.000,6,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "402,6.700,402,60,232967,03:52.967,0.9,03:52.967,3,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_selected_start,100,100,03:58.000,238000,0,3,3,0,observed,,unselected,selected,\n",
        encoding="utf-8",
    )
    ov = tmp_path / "ov.json"
    ov.write_text('{"labels": {"f402": "ミカ"}}', encoding="utf-8")
    tg = tmp_path / "tg.json"
    tg.write_text('{"targets": {"f402": "ホド"}}', encoding="utf-8")
    out = tmp_path / "hybrid.txt"
    export_draft_txt(
        [(1, cand_csv)],
        ui_csv,
        out,
        cost_pre_offset=0,
        label_overrides_json=ov,
        targets_json=tg,
        out_format="discord",
        include_cost_drop_missed=True,
        drop_match_window=100,
    )
    text = out.read_text(encoding="utf-8")
    assert "03:52.967 コスト6 ミカ(ホド)" in text


def test_export_one_to_one_drop_matching_catches_back_to_back_soku_ura(tmp_path: Path):
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        "100,1.666,100,60,238000,03:58.000,0.9,03:58.000,9,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "108,1.800,108,60,237867,03:57.867,0.9,03:57.867,6,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "120,2.000,120,60,237667,03:57.667,0.9,03:57.667,3,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_selected_start,100,100,03:58.000,238000,0,9,9,0,observed,,unselected,selected,\n"
        "b1_e0002,1,slot_selected_end,100,108,03:58.000,238000,0,9,6,-3,observed,,selected,unselected,\n",
        encoding="utf-8",
    )
    out = tmp_path / "soku_ura.txt"
    export_draft_txt(
        [(1, cand_csv)],
        ui_csv,
        out,
        cost_pre_offset=0,
        out_format="discord",
        include_cost_drop_missed=True,
        drop_match_window=120,
        time_anchor="release",
    )
    text = out.read_text(encoding="utf-8")
    # 1手目は発動瞬間（f=108）の時計 03:57.867 を採用
    assert "03:57.867 コスト9 [生徒未確定]" in text
    # 直後 12f 後の2手目消費（f=120: 6->3）も 1対1 対応付けで弾かれず救出される
    assert "即 03:57.667 コスト6 [生徒未確定]" in text


def test_export_includes_boss_hp_line(tmp_path: Path):
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        "100,1.666,100,60,238000,03:58.000,0.9,03:58.000,3,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_selected_start,100,100,03:58.000,238000,0,3,3,0,observed,,unselected,selected,\n",
        encoding="utf-8",
    )
    hp_json = tmp_path / "boss_hp.json"
    hp_json.write_text(
        '{"battles": {"1": {"end_hp": "21,571,545", "max_hp": "75,000,000", "note": "ギブアップ"}}}',
        encoding="utf-8",
    )
    out = tmp_path / "hp.txt"
    export_draft_txt([(1, cand_csv)], ui_csv, out, out_format="discord", boss_hp_json=hp_json)
    text = out.read_text(encoding="utf-8")
    assert "残HP: 21,571,545 / 75,000,000 (ギブアップ)" in text


def test_export_ignores_nonphysical_cost_spike_in_missed_drops(tmp_path: Path):
    """カットイン暗転中の 0 -> 8 -> 0 のような単発スパイク誤読をコスト急減として拾わないこと。"""
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        "100,1.666,100,60,238000,03:58.000,0.9,03:58.000,3,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "200,3.333,200,60,236333,03:56.333,0.9,03:56.333,0,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "202,3.366,202,60,236300,03:56.300,0.9,03:56.300,8,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "206,3.433,206,60,236233,03:56.233,0.9,03:56.233,0,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_selected_start,100,100,03:58.000,238000,0,3,3,0,observed,,unselected,selected,\n",
        encoding="utf-8",
    )
    out = tmp_path / "no_spike.txt"
    export_draft_txt(
        [(1, cand_csv)],
        ui_csv,
        out,
        cost_pre_offset=0,
        out_format="discord",
        include_cost_drop_missed=True,
        drop_match_window=50,
    )
    text = out.read_text(encoding="utf-8")
    assert "コスト8" not in text


def test_export_discord_omit_boss_target_and_hide_stance(tmp_path: Path):
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        "100,1.666,100,60,238000,03:58.000,0.9,03:58.000,4,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "200,3.333,200,60,236000,03:56.000,0.9,03:56.000,4,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "300,5.000,300,60,234000,03:54.000,0.9,03:54.000,5,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_selected_start,100,100,03:58.000,238000,0,4,4,0,observed,,unselected,selected,\n"
        "b1_e0002,1,slot_selected_start,200,200,03:56.000,236000,0,4,4,0,observed,,unselected,selected,\n"
        "b1_e0003,1,slot_selected_start,300,300,03:54.000,234000,1,5,5,0,observed,,unselected,selected,\n",
        encoding="utf-8",
    )
    ov = tmp_path / "ov.json"
    ov.write_text('{"labels": {"f100": "ドレスヒナ[構え]", "f200": "ドレスヒナ", "f300": "アズサ"}}', encoding="utf-8")
    tg = tmp_path / "tg.json"
    tg.write_text('{"targets": {"f100": "自己", "f200": "ヒエロニムス", "f300": "赤聖遺物"}}', encoding="utf-8")
    out = tmp_path / "fmt.txt"
    export_draft_txt(
        [(1, cand_csv)],
        ui_csv,
        out,
        cost_pre_offset=0,
        label_overrides_json=ov,
        targets_json=tg,
        out_format="discord",
        omit_targets={"ヒエロニムス"},
        hide_students={"ドレスヒナ[構え]"},
    )
    text = out.read_text(encoding="utf-8")
    assert "ドレスヒナ[構え]" not in text
    assert "03:56.000 コスト4 ドレスヒナ\n" in text
    assert "(ヒエロニムス)" not in text
    assert "03:54.000 コスト5 アズサ(赤聖遺物)" in text


def test_export_auto_opening_1_to_0_rescue_and_cancel_duplicate_filter(tmp_path: Path):
    """AUTO ON 中の 1->0 消費を救出し、コスト未消費の選択キャンセル重複行を自動除外すること。"""
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        "50,0.833,50,60,237000,03:57.000,0.9,03:57.000,1,0.9,not_visible,0.0,on,0.9,0.0,1,supported\n"
        "60,1.000,60,60,236833,03:56.833,0.9,03:56.833,0,0.9,not_visible,0.0,on,0.9,0.0,1,supported\n"
        "200,3.333,200,60,234000,03:54.000,0.9,03:54.000,8,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "210,3.500,210,60,233833,03:53.833,0.9,03:53.833,9,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "260,4.333,260,60,233000,03:53.000,0.9,03:53.000,9,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "270,4.500,270,60,232833,03:52.833,0.9,03:52.833,6,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_selected_start,200,200,03:54.000,234000,0,8,8,0,observed,,unselected,selected,\n"
        "b1_e0002,1,slot_selected_end,200,210,03:53.833,233833,0,8,9,1,observed,,selected,unselected,\n"
        "b1_e0003,1,slot_selected_start,260,260,03:53.000,233000,0,9,9,0,observed,,unselected,selected,\n"
        "b1_e0004,1,slot_selected_end,260,270,03:52.833,232833,0,9,6,-3,observed,,selected,unselected,\n",
        encoding="utf-8",
    )
    ov = tmp_path / "ov.json"
    ov.write_text('{"labels": {"f60": "ドレスミチル", "f200": "ドレスアコ", "f260": "ドレスアコ"}}', encoding="utf-8")
    out = tmp_path / "auto_cancel.txt"
    export_draft_txt(
        [(1, cand_csv)],
        ui_csv,
        out,
        cost_pre_offset=0,
        label_overrides_json=ov,
        out_format="discord",
        include_cost_drop_missed=True,
        drop_match_window=50,
        time_anchor="release",
    )
    text = out.read_text(encoding="utf-8")
    # AUTO ON 中の 1->0 が救出されている
    assert "03:56.833 コスト1 ドレスミチル AUTO" in text
    # 選択キャンセル(03:53.833)が消え、本発動(03:52.833)のみ残る
    assert "03:53.833" not in text
    assert "03:52.833 コスト9 ドレスアコ" in text


def test_export_use_short_names_converts_student_opening_and_target(tmp_path: Path):
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        "100,1.666,100,60,238000,03:58.000,0.9,03:58.000,5,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n"
        "200,3.333,200,60,236000,03:56.000,0.9,03:56.000,4,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_selected_start,100,100,03:58.000,238000,0,5,5,0,observed,,unselected,selected,\n"
        "b1_e0002,1,slot_selected_start,200,200,03:56.000,236000,1,4,4,0,observed,,unselected,selected,\n",
        encoding="utf-8",
    )
    ov = tmp_path / "ov.json"
    ov.write_text('{"labels": {"f100": "正月フウカ", "f200": "水着キサキ[本日休業]"}}', encoding="utf-8")
    tg = tmp_path / "tg.json"
    tg.write_text('{"targets": {"f100": "ドレスヒナ", "f200": "自己"}}', encoding="utf-8")
    op = tmp_path / "op1.json"
    op.write_text('{"opening_skills": [{"label": "正月フウカ"}, {"label": "ドレスヒナ"}]}', encoding="utf-8")
    sn = tmp_path / "short.json"
    sn.write_text(
        '{"short_names": {"正月フウカ": "正フウカ", "ドレスヒナ": "ドヒナ", "水着キサキ": "水キサキ"}}',
        encoding="utf-8",
    )
    out = tmp_path / "short.txt"
    export_draft_txt(
        [(1, cand_csv)],
        ui_csv,
        out,
        cost_pre_offset=0,
        students_json=sn,
        label_overrides_json=ov,
        targets_json=tg,
        opening_jsons={1: op},
        out_format="discord",
        use_short_names=True,
    )
    text = out.read_text(encoding="utf-8")
    assert "開始: 正フウカ / ドヒナ" in text
    assert "03:58.000 コスト5 正フウカ(ドヒナ)" in text
    assert "03:56.000 コスト4 水キサキ[本日休業]" in text


def test_export_decimal_cost_formats_tenths_and_falls_back_on_occlusion(tmp_path: Path):
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        # デフォルト slope=0.090, intercept=0.0 -> cost=9, g=0.891 => est=9.9 -> コスト9.9
        "100,1.666,100,60,238000,03:58.000,0.9,03:58.000,9,0.9,not_visible,0.0,off,0.9,0.891,1,supported\n"
        # cost=7, g=0.675 => est=7.5 -> コスト7.5
        "200,3.333,200,60,236000,03:56.000,0.9,03:56.000,7,0.9,not_visible,0.0,off,0.9,0.675,1,supported\n"
        # cost=5 だが暗転遮蔽で g=0.0 -> 異常値ガードで整数 コスト5 を維持
        "300,5.000,300,60,234000,03:54.000,0.9,03:54.000,5,0.9,not_visible,0.0,off,0.9,0.0,1,supported\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_selected_start,100,100,03:58.000,238000,0,9,9,0,observed,,unselected,selected,\n"
        "b1_e0002,1,slot_selected_start,200,200,03:56.000,236000,1,7,7,0,observed,,unselected,selected,\n"
        "b1_e0003,1,slot_selected_start,300,300,03:54.000,234000,2,5,5,0,observed,,unselected,selected,\n",
        encoding="utf-8",
    )
    out = tmp_path / "dec.txt"
    export_draft_txt(
        [(1, cand_csv)],
        ui_csv,
        out,
        cost_pre_offset=0,
        out_format="discord",
        decimal_cost=True,
    )
    text = out.read_text(encoding="utf-8")
    assert "03:58.000 コスト9.9" in text
    assert "03:56.000 コスト7.5" in text
    assert "03:54.000 コスト5 " in text


def test_release_anchor_uses_cost_drop_activation_time_and_cost(tmp_path: Path):
    """スキルを保持(f=100)してから発動(f=180でコスト減少)した場合、保持開始ではなく発動瞬間の時刻とコストを出力する。"""
    ui_csv = tmp_path / "ui.csv"
    ui_csv.write_text(
        "frame,elapsed,elapsed_num,elapsed_den,timer_ms,timer_text,timer_score,timer_candidate,cost,cost_score,pause,pause_score,auto,auto_score,gauge_blue_fraction,battle,timer_consistency\n"
        "100,1.666,100,60,159566,02:39.566,0.9,02:39.566,9,0.9,not_visible,0.0,off,0.9,0.846,1,supported\n"
        "179,2.983,179,60,159000,02:39.000,0.9,02:39.000,9,0.9,not_visible,0.0,off,0.9,0.891,1,supported\n"
        "180,3.000,180,60,158966,02:38.966,0.9,02:38.966,6,0.9,not_visible,0.0,off,0.9,0.580,1,supported\n"
        "195,3.250,195,60,158700,02:38.700,0.9,02:38.700,6,0.9,not_visible,0.0,off,0.9,0.590,1,supported\n",
        encoding="utf-8",
    )
    cand_csv = tmp_path / "b1.csv"
    cand_csv.write_text(
        "event_id,battle_candidate_id,observation_kind,frame_first,frame_last,timer_text,observed_timer_ms,slot_id,cost_before,cost_after,cost_delta,state,similarity,value_before,value_after,review_reason\n"
        "b1_e0001,1,slot_selected_start,100,100,02:39.566,159566,0,9,9,0,observed,,unselected,selected,\n"
        "b1_e0002,1,slot_selected_end,100,195,02:39.566,159566,0,9,6,-3,observed,,selected,unselected,\n",
        encoding="utf-8",
    )
    out = tmp_path / "rel.txt"
    export_draft_txt(
        [(1, cand_csv)],
        ui_csv,
        out,
        out_format="discord",
        time_anchor="release",
        decimal_cost=True,
    )
    text = out.read_text(encoding="utf-8")
    # 保持開始(02:39.566 / 9.4)や暗転遅延end(02:38.700)ではなく、コスト減少瞬間(02:38.966)＋直前コスト(9.9)になる
    assert "02:38.966 コスト9.9" in text
    assert "02:39.566" not in text
