"""EX候補CSV（slot_selected_start）とui.csvからDiscord共有用TL下書き/完成版TXTを生成する。

JSON読込は tl_loaders.py、時計・コスト・分裂統合・AUTO/即・キャンセル除去は tl_postprocess.py へ分離。
"""
import argparse
import csv
from pathlib import Path
from typing import Optional
from .recognition.ex_candidates import load_ui_rows
from .tl_loaders import (
    apply_short_name as _apply_short_name,
    build_short_name_map as _build_short_name_map,
    load_boss_hp,
    load_event_labels,
    load_groggy_events,
    load_label_overrides,
    load_opening_skills,
    load_student_specs,
    load_targets_map,
)
from .tl_postprocess import (
    calibrate_cost_gauge as _calibrate_cost_gauge,
    collect_auto_transitions as _collect_auto_transitions,
    detect_missed_cost_drops as _detect_missed_cost_drops,
    estimate_fps_scale as _estimate_fps_scale,
    filter_cancel_duplicates as _filter_cancel_duplicates,
    format_decimal_cost as _format_decimal_cost,
    has_cost_drop_around as _has_cost_drop_around,
    is_immediate_after as _is_immediate_after,
    lookup_auto_state as _lookup_auto_state,
    lookup_cost_before as _lookup_cost_before,
    lookup_cost_before_with_frame as _lookup_cost_before_with_frame,
    lookup_nearby_timer as _lookup_nearby_timer,
    merge_split_selections as _merge_split_selections,
    parse_timer_ms as _parse_timer_ms,
    resolve_activation_frame as _resolve_activation_frame,
    scale_frames as _scale_frames,
)


def _infer_missed_drop_slot(
    card_changes: list[dict],
    drop_frame: int,
    *,
    window_before: int = 10,
    window_after: int = 45,
    max_sim: float = 0.35,
) -> str:
    """コスト急減直後の強いカード入替(slot_card_changed)から発動スロットを推定する。"""
    cands: list[tuple[float, int, str]] = []
    for r in card_changes:
        try:
            f = int(r["frame_first"])
            sim_raw = r.get("similarity")
            if sim_raw in (None, ""):
                sim_raw = r.get("art_similarity")
            sim = float(sim_raw) if sim_raw not in (None, "") else 1.0
        except (KeyError, ValueError, TypeError):
            continue
        if drop_frame - window_before <= f <= drop_frame + window_after and sim < max_sim:
            slot = str(r.get("slot_id") or "").strip()
            if slot:
                cands.append((sim, abs(f - drop_frame), slot))
    if not cands:
        return "?"
    cands.sort(key=lambda x: (x[0], x[1]))
    return cands[0][2]


def format_battle_draft(
    battle_id: int,
    candidates_csv: Path,
    ui_rows: dict[int, dict],
    cost_pre_offset: int = 8,
    event_labels: Optional[dict[str, str]] = None,
    student_specs: Optional[dict[str, dict]] = None,
    merge_gap_frames: int = 90,
    soku_ms: int = 1500,
    targets_map: Optional[dict[str, str]] = None,
    label_overrides: Optional[dict[str, str]] = None,
    timer_search_frames: int = 0,
    out_format: str = "draft",
    include_cost_drop_missed: bool = False,
    drop_match_window: int = 120,
    time_anchor: str = "start",
    opening_skills: Optional[list[str]] = None,
    boss_hp_info: Optional[dict] = None,
    groggy_events: Optional[list[dict]] = None,
    omit_targets: Optional[set[str]] = None,
    hide_students: Optional[set[str]] = None,
    use_short_names: bool = False,
    decimal_cost: bool = False,
) -> list[str]:
    event_labels = event_labels or {}
    student_specs = student_specs or {}
    targets_map = targets_map or {}
    label_overrides = label_overrides or {}
    omit_target_set = {"不明", "自動", "自己"} | (set(omit_targets) if omit_targets else set())
    hide_student_set = set(hide_students) if hide_students else set()
    short_map = _build_short_name_map(student_specs) if use_short_names else {}
    gauge_slope, gauge_intercept = _calibrate_cost_gauge(ui_rows) if decimal_cost else (0.090, 0.0)
    fps_scale = _estimate_fps_scale(ui_rows)
    eff_cost_offset = cost_pre_offset
    eff_merge_gap = _scale_frames(merge_gap_frames, fps_scale)
    eff_timer_search = _scale_frames(timer_search_frames, fps_scale)
    eff_card_before = _scale_frames(10, fps_scale)
    eff_card_after = _scale_frames(45, fps_scale)
    with candidates_csv.open("r", encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))
    events = [r for r in all_rows if r.get("observation_kind") == "slot_selected_start"]
    end_by_start = {
        int(r["frame_first"]): int(r["frame_last"])
        for r in all_rows
        if r.get("observation_kind") == "slot_selected_end"
    }

    groups = _merge_split_selections(
        events,
        event_labels,
        ui_rows,
        cost_pre_offset=eff_cost_offset,
        merge_gap_frames=eff_merge_gap,
        label_overrides=label_overrides,
        timer_search_frames=eff_timer_search,
    )

    # time_anchor == "release" のときはスキル保持開始ではなく発動瞬間（コスト消費フレーム or slot_selected_end）を採用
    if time_anchor == "release":
        for g in groups:
            rel_f = max(end_by_start.get(f, f) for f in g["frames"])
            act_f, pre_f, pre_c = _resolve_activation_frame(
                ui_rows, g["frames"][0], rel_f, fps_scale=fps_scale
            )
            g["anchor_frame"] = act_f
            t_text, t_near = _lookup_nearby_timer(ui_rows, act_f, eff_timer_search)
            g["timer_text"] = t_text or ""
            g["timer_nearby"] = bool(t_text and t_near)
            if not t_text:
                g["review"] = "発動時刻要確認"
            if pre_f is not None and pre_c is not None:
                g["pre_cost"] = str(pre_c)
                g["cost_ref_frame"] = pre_f

    card_changes = [r for r in all_rows if r.get("observation_kind") == "slot_card_changed"]

    if include_cost_drop_missed:
        sel_ranges = [
            (g["frames"][0], max(end_by_start.get(f, f) for f in g["frames"]))
            for g in groups
        ]
        sel_slots = [str(g["ev"].get("slot_id") or "") for g in groups]
        missed = _detect_missed_cost_drops(
            ui_rows,
            battle_id,
            sel_ranges,
            match_window_frames=drop_match_window,
            sel_slots=sel_slots,
            card_changes=card_changes,
            fps_scale=fps_scale,
        )
        for m in missed:
            fi = m["frame"]
            t_text = m["timer_text"]
            t_near = False
            if not t_text and eff_timer_search > 0:
                t_text, t_near = _lookup_nearby_timer(ui_rows, fi, eff_timer_search)
            student = label_overrides.get(f"f{fi}", "")
            inferred_slot = _infer_missed_drop_slot(
                card_changes, fi, window_before=eff_card_before, window_after=eff_card_after
            )
            review_tag = (
                ""
                if student
                else (f"cost_drop_only(slot{inferred_slot}入替)" if inferred_slot != "?" else "cost_drop_only")
            )
            groups.append(
                {
                    "ev": {"event_id": f"drop_f{fi}", "slot_id": inferred_slot},
                    "student": student,
                    "frames": [fi],
                    "timer_text": t_text,
                    "timer_nearby": t_near,
                    "pre_cost": m["cost_before"],
                    "now_cost": m["cost_after"],
                    "review": review_tag,
                }
            )
        groups.sort(key=lambda g: g["frames"][0])

    # 下書き出力時: コスト急減も同スロットのカード入替も無い非0コスト選択に「キャンセル疑い」を自動マーキング
    if out_format != "discord" and card_changes:
        changes_by_slot: dict[str, list[int]] = {}
        for cr in card_changes:
            sid_s = str(cr.get("slot_id") or "")
            changes_by_slot.setdefault(sid_s, []).append(int(cr["frame_last"]))
        for g in groups:
            ev_id = str(g["ev"].get("event_id") or "")
            if ev_id.startswith("drop_f"):
                continue
            sid_s = str(g["ev"].get("slot_id") or "")
            start_f = g["frames"][0]
            rel_f = max(end_by_start.get(f, f) for f in g["frames"])
            pre_c_str = str(g.get("pre_cost") or "")
            if pre_c_str == "0":
                continue
            has_drop = _has_cost_drop_around(ui_rows, start_f, rel_f, fps_scale=fps_scale)
            slot_changed = any(
                (start_f - eff_card_before) <= cf <= (rel_f + eff_card_after)
                for cf in changes_by_slot.get(sid_s, ())
            )
            if not has_drop and not slot_changed:
                cur_rev = g.get("review") or ""
                if "キャンセル疑い" not in cur_rev:
                    g["review"] = f"{cur_rev};キャンセル疑い" if cur_rev else "キャンセル疑い"

    if out_format == "discord":
        groups = _filter_cancel_duplicates(groups, end_by_start, ui_rows, fps_scale=fps_scale)
        lines = [f"【{battle_id}凸目】"]
        if opening_skills:
            disp_open = [_apply_short_name(s, short_map) for s in opening_skills] if short_map else opening_skills
            lines.append("開始: " + " / ".join(disp_open))
    else:
        lines = [
            f"=== 戦闘候補 {battle_id}（下書き / 対象は未確定） ===",
            f"検出件数: {len(groups)} 件（元イベント: {len(events)} 件）"
            if len(groups) != len(events)
            else f"検出件数: {len(groups)} 件",
        ]
        if opening_skills:
            lines.append("開始スキル(観測): " + " / ".join(opening_skills))
    groups.sort(key=lambda g: g.get("anchor_frame", g["frames"][0]))
    if not groups:
        lines.append("（イベントなし）")

    if groups and out_format != "discord":
        first_t = groups[0]["timer_text"] or "時計未読"
        last_t = groups[-1]["timer_text"] or "時計未読"
        anchor_label = "発動瞬間" if time_anchor == "release" else "選択開始"
        lines.append(f"時計範囲（{anchor_label}）: {first_t} 〜 {last_t}")
        lines.append("")

    # 該当戦闘候補（battle 列 == battle_id）の AUTO 切替を時刻順に差し込む
    battle_frames = [
        int(f) for f, r in ui_rows.items() if str(r.get("battle", "")) == str(battle_id)
    ]
    auto_events = (
        _collect_auto_transitions(ui_rows, min(battle_frames), max(battle_frames))
        if battle_frames
        else []
    )
    markers = [(int(e["frame"]), "AUTO " + e["state"].upper(), e) for e in auto_events]
    markers.extend((int(e["frame"]), "グロッキー", e) for e in groggy_events or [])
    markers.sort(key=lambda item: item[0])
    cursor = 0

    def emit_until(limit):
        nonlocal cursor
        while cursor < len(markers) and markers[cursor][0] <= limit:
            frame, label, event = markers[cursor]
            timer = event.get("timer_text") or "時計未読"
            if out_format == "discord":
                lines.append(f"★グロッキー ({timer})" if label == "グロッキー" else label)
            else:
                lines.append(f"--- {label} ({timer} | f={frame}) ---")
            cursor += 1

    prev_g: Optional[dict] = None
    for idx, g in enumerate(groups, start=1):
        ev = g["ev"]
        frames = g["frames"]
        anchor_f = int(g.get("anchor_frame", frames[0]))
        emit_until(anchor_f)
        frame_note = (
            f"f={frames[0]}..{frames[-1]} ({len(frames)}件統合)"
            if len(frames) > 1
            else f"f={frames[0]}"
        )
        timer_text = g["timer_text"] or "時計未読"
        timer_near_note = "[近接]" if g.get("timer_nearby") and g["timer_text"] else ""
        slot_id = ev.get("slot_id", "?")
        pre_cost = g["pre_cost"]
        now_cost = g["now_cost"] or "?"
        if decimal_cost:
            if g.get("cost_ref_frame") is not None:
                cost_ref_f = int(g["cost_ref_frame"])
                base_c = pre_cost
            else:
                raw_c, cost_ref_f = _lookup_cost_before_with_frame(ui_rows, anchor_f, offset=eff_cost_offset)
                base_c = raw_c if raw_c is not None else pre_cost
            dec_c = _format_decimal_cost(base_c, ui_rows, cost_ref_f, gauge_slope, gauge_intercept)
            cost_label = f"コスト{dec_c}" if dec_c is not None else f"コスト{now_cost}"
        else:
            cost_label = f"コスト{pre_cost}" if pre_cost is not None else f"コスト{now_cost}"
        if pre_cost is not None and pre_cost != now_cost:
            cost_note = f" (選択時:{now_cost})"
        else:
            cost_note = ""
        soku_note = "即 " if _is_immediate_after(prev_g, g, soku_ms=soku_ms) else ""
        auto_state = _lookup_auto_state(ui_rows, anchor_f)
        auto_note = " [AUTO]" if auto_state == "on" else ""
        student = g["student"]
        if out_format == "discord" and student in hide_student_set:
            continue
        student_label = (_apply_short_name(student, short_map) if short_map else student) if student else "[生徒未確定]"
        spec = student_specs.get(student) if student else None
        spec_notes = []
        if spec:
            if spec.get("special_type") not in ("", "normal", None):
                spec_notes.append(f"特殊:{spec['special_type']}")
            if spec.get("ex_cost") is not None:
                spec_notes.append(f"素コスト:{spec['ex_cost']}")
        spec_note = f" [{'/'.join(spec_notes)}]" if spec_notes else ""
        review = g["review"]
        if timer_text != "時計未読" and review == "timer_unread":
            review = ""
        review_note = f" [要確認:{review}]" if review else ""
        ev_id = ev.get("event_id", "")
        target = targets_map.get(ev_id) or targets_map.get(f"f{frames[0]}") or "不明"
        if time_anchor == "release" and not g["timer_text"]:
            timer_text = "[発動時刻要確認]"
        if out_format == "discord":
            t_name = _apply_short_name(target, short_map) if short_map else target
            t_disp = f"({t_name})" if target not in omit_target_set else ""
            a_disp = " AUTO" if auto_state == "on" else ""
            lines.append(f"{soku_note}{timer_text}{timer_near_note} {cost_label} {student_label}{t_disp}{a_disp}")
        else:
            lines.append(
                f"{idx:02d}. {soku_note}{timer_text}{timer_near_note} {cost_label}{cost_note} slot{slot_id} {student_label}{spec_note}{auto_note} (対象:{target}) | {frame_note}{review_note}"
            )
        prev_g = g

    emit_until(float("inf"))

    if boss_hp_info:
        end_hp = str(boss_hp_info.get("end_hp") or "").strip()
        max_hp = str(boss_hp_info.get("max_hp") or "").strip()
        note = str(boss_hp_info.get("note") or "").strip()
        if end_hp:
            hp_str = f"残HP: {end_hp}" + (f" / {max_hp}" if max_hp else "") + (f" ({note})" if note else "")
            lines.append(hp_str)

    return lines


def export_draft_txt(
    battle_csvs: list[tuple[int, Path]],
    ui_csv: Path,
    out_txt: Path,
    source_label: str = "source_video.mp4",
    cost_pre_offset: int = 8,
    cards_dbs: Optional[dict[int, Path]] = None,
    students_json: Optional[Path] = None,
    merge_gap_frames: int = 90,
    soku_ms: int = 1500,
    targets_json: Optional[Path] = None,
    label_overrides_json: Optional[Path] = None,
    timer_search_frames: int = 0,
    out_format: str = "draft",
    include_cost_drop_missed: bool = False,
    drop_match_window: int = 120,
    time_anchor: str = "start",
    opening_jsons: Optional[dict[int, Path]] = None,
    boss_hp_json: Optional[Path] = None,
    groggy_json: Optional[Path] = None,
    omit_targets: Optional[set[str]] = None,
    hide_students: Optional[set[str]] = None,
    use_short_names: bool = False,
    decimal_cost: bool = False,
) -> Path:
    ui_rows = load_ui_rows(ui_csv)
    student_specs = load_student_specs(students_json)
    targets_map = load_targets_map(targets_json)
    label_overrides = load_label_overrides(label_overrides_json)
    boss_hp_map = load_boss_hp(boss_hp_json)
    groggy_map = load_groggy_events(groggy_json)
    cards_dbs = cards_dbs or {}
    opening_jsons = opening_jsons or {}
    if out_format == "discord":
        lines = [
            f"【{source_label} タイムライン】",
            f"※「即」= 直前スキルから {soku_ms}ms 以内 / [近接]=フェード中の近接実観測時計",
            "",
        ]
    else:
        lines = [
            f"# BlueArchive-TL 自動抽出下書き（{source_label}）",
            "# 生成方式: ローカルPython（UI認識＋カード赤帯選択検出＋分裂統合）",
            f"# 注記: 「即」は直前スキルからゲーム時計 {soku_ms}ms 以内（時計未読時は60f以内）の実観測です。",
            "# 注意: 未登録の生徒名・バフ/攻撃対象の最終確認が必要です。推測補完はしていません。",
            "",
        ]
    for battle_id, csv_path in battle_csvs:
        labels = load_event_labels(cards_dbs.get(battle_id))
        opening = load_opening_skills(opening_jsons.get(battle_id))
        lines.extend(
            format_battle_draft(
                battle_id,
                csv_path,
                ui_rows,
                cost_pre_offset=cost_pre_offset,
                event_labels=labels,
                student_specs=student_specs,
                merge_gap_frames=merge_gap_frames,
                soku_ms=soku_ms,
                targets_map=targets_map,
                label_overrides=label_overrides,
                timer_search_frames=timer_search_frames,
                out_format=out_format,
                include_cost_drop_missed=include_cost_drop_missed,
                drop_match_window=drop_match_window,
                time_anchor=time_anchor,
                opening_skills=opening,
                boss_hp_info=boss_hp_map.get(battle_id),
                groggy_events=groggy_map.get(battle_id),
                omit_targets=omit_targets,
                hide_students=hide_students,
                use_short_names=use_short_names,
                decimal_cost=decimal_cost,
            )
        )
        lines.append("")

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(lines), encoding="utf-8")
    return out_txt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ui-csv", type=Path, required=True)
    ap.add_argument("--battle-csv", action="append", required=True, help="battle_id:path の形式で複数指定可")
    ap.add_argument("--cards-db", action="append", default=[], help="battle_id:path の形式でラベル済み cards_bN.json を指定")
    ap.add_argument("--opening-json", action="append", default=[], help="battle_id:path の形式で opening_bN.json を指定")
    ap.add_argument("--boss-hp-json", type=Path, default=None, help="各凸のボス残りHP JSON（boss_hp.py出力）")
    ap.add_argument("--groggy-json", type=Path, default=None, help="各凸のグロッキーイベント JSON（groggy.py出力）")
    ap.add_argument("--students-json", type=Path, default=None, help="任意のローカル students.json（最小形式 / SchaleDB形式）")
    ap.add_argument("--targets-json", type=Path, default=None, help="任意の確定対象 JSON（event_id / f<frame> -> 対象名）")
    ap.add_argument("--label-overrides-json", type=Path, default=None, help="個別フレームの生徒名上書き JSON")
    ap.add_argument("--timer-search-frames", type=int, default=0, help="時計未読時に近接実観測時計を探すフレーム幅（0で無効）")
    ap.add_argument("--include-cost-drop-missed", action="store_true", help="選択未検出のコスト急減イベントも時刻順でハイブリッド挿入")
    ap.add_argument("--drop-match-window", type=int, default=120, help="コスト急減を選択済みとみなすフレーム距離")
    ap.add_argument("--time-anchor", choices=("start", "release"), default="release", help="出力時刻の基準（release=発動瞬間[既定] / start=選択開始）")
    ap.add_argument("--format", choices=("draft", "discord"), default="draft", help="出力形式")
    ap.add_argument("--merge-gap-frames", type=int, default=90, help="同一選択の分裂統合フレーム間隔（0で無効）")
    ap.add_argument("--soku-ms", type=int, default=1500, help="「即」表記を付ける直前スキルとのゲーム時計差(ms)（0で無効）")
    ap.add_argument("--out", type=Path, default=Path("../output/01_最終TL/source_video_draft_TL.txt"))
    ap.add_argument("--source-label", type=str, default="source_video.mp4")
    ap.add_argument("--cost-pre-offset", type=int, default=8)
    ap.add_argument("--omit-target", action="append", default=[], help="Discord出力時に()を省略する対象名（例: ボス本体名）")
    ap.add_argument("--hide-student", action="append", default=[], help="Discord出力時に行ごと省略する生徒/状態名（例: ドレスヒナ[構え]）")
    ap.add_argument("--use-short-names", action="store_true", help="students-json の short_name を使って略称出力する")
    ap.add_argument("--decimal-cost", action="store_true", help="gauge_blue_fraction からコストを小数点第1位まで表記する（例: コスト9.9）")
    args = ap.parse_args()

    pairs: list[tuple[int, Path]] = []
    for item in args.battle_csv:
        bid_s, path_s = item.split(":", 1)
        pairs.append((int(bid_s), Path(path_s)))

    cards_dbs: dict[int, Path] = {}
    for item in args.cards_db:
        bid_s, path_s = item.split(":", 1)
        cards_dbs[int(bid_s)] = Path(path_s)

    opening_jsons: dict[int, Path] = {}
    for item in args.opening_json:
        bid_s, path_s = item.split(":", 1)
        opening_jsons[int(bid_s)] = Path(path_s)

    out_path = export_draft_txt(
        pairs,
        args.ui_csv,
        args.out,
        source_label=args.source_label,
        cost_pre_offset=args.cost_pre_offset,
        cards_dbs=cards_dbs,
        students_json=args.students_json,
        merge_gap_frames=args.merge_gap_frames,
        soku_ms=args.soku_ms,
        targets_json=args.targets_json,
        label_overrides_json=args.label_overrides_json,
        timer_search_frames=args.timer_search_frames,
        out_format=args.format,
        include_cost_drop_missed=args.include_cost_drop_missed,
        drop_match_window=args.drop_match_window,
        time_anchor=args.time_anchor,
        opening_jsons=opening_jsons,
        boss_hp_json=args.boss_hp_json,
        groggy_json=args.groggy_json,
        omit_targets=set(args.omit_target) if args.omit_target else None,
        hide_students=set(args.hide_student) if args.hide_student else None,
        use_short_names=args.use_short_names,
        decimal_cost=args.decimal_cost,
    )
    print(f"saved={out_path}")


if __name__ == "__main__":
    main()
