"""ui.csv と ex_candidates.csv を突合し、見逃し候補・コスト不整合・コスト0発動を自動検算する。

全ボス共通・ローカルPythonのみで実行し、AI（Gemini Neon / 6.3 Astra等）や人が
ピンポイントで見直すべきフレームだけをレポート化する。
"""
import argparse
import csv
from pathlib import Path
from typing import Optional
from .export_tl import (
    _lookup_cost_before,
    _merge_split_selections,
    load_event_labels,
    load_label_overrides,
)
from .recognition.ex_candidates import load_ui_rows


def detect_cost_drops(
    ui_rows: dict[int, dict],
    start_frame: int,
    end_frame: int,
    min_drop: int = 2,
    cooldown_frames: int = 25,
) -> list[dict]:
    """ui.csv からコスト急減（スキル消費候補）を機械的に列挙する。"""
    drops: list[dict] = []
    prev_cost: Optional[int] = None
    prev_frame: Optional[int] = None
    last_drop_frame = -10**9

    for f in range(start_frame, end_frame + 1):
        row = ui_rows.get(f)
        if not row:
            continue
        if row.get("pause") == "visible":
            continue
        c_str = row.get("cost", "")
        if c_str == "":
            continue
        try:
            c = int(c_str)
        except ValueError:
            continue
        if prev_cost is not None and (prev_cost - c) >= min_drop:
            if (f - last_drop_frame) > cooldown_frames:
                drops.append(
                    {
                        "frame": f,
                        "prev_frame": prev_frame,
                        "timer_text": row.get("timer_text") or "",
                        "cost_before": prev_cost,
                        "cost_after": c,
                        "drop": prev_cost - c,
                    }
                )
                last_drop_frame = f
        prev_cost = c
        prev_frame = f
    return drops


def audit_battle(
    battle_id: int,
    candidates_csv: Path,
    ui_rows: dict[int, dict],
    cards_db: Optional[Path] = None,
    label_overrides_json: Optional[Path] = None,
    match_window_frames: int = 120,
    min_drop: int = 2,
) -> dict:
    labels = load_event_labels(cards_db)
    overrides = load_label_overrides(label_overrides_json)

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
        labels,
        ui_rows,
        cost_pre_offset=8,
        merge_gap_frames=90,
        label_overrides=overrides,
        timer_search_frames=60,
    )

    battle_frames = [
        int(f) for f, r in ui_rows.items() if str(r.get("battle", "")) == str(battle_id)
    ]
    if battle_frames:
        s_f, e_f = min(battle_frames), max(battle_frames)
    elif events:
        s_f, e_f = int(events[0]["frame_first"]), int(events[-1]["frame_first"])
    else:
        s_f, e_f = 0, 0

    drops = detect_cost_drops(ui_rows, s_f, e_f, min_drop=min_drop)
    sel_ranges = [
        (g["frames"][0], max(end_by_start.get(f, f) for f in g["frames"]))
        for g in groups
    ]

    def _dist_to_range(f: int, r0: int, r1: int) -> int:
        if r0 <= f <= r1:
            return 0
        return min(abs(f - r0), abs(f - r1))

    # 1) コスト急減があるのに近くに選択区間 [frame_first, frame_last] がない → 見逃し候補
    missed_candidates = []
    for d in drops:
        df = d["frame"]
        nearest = min((_dist_to_range(df, r0, r1) for r0, r1 in sel_ranges), default=10**9)
        if nearest > match_window_frames:
            missed_candidates.append({**d, "nearest_selection_dist": nearest})

    # 2) slot_selected_start があるのにコスト0発動 → 例外（0コスト/前借り/誤読）チェック
    zero_cost_events = []
    # 3) 選択区間の前後でコスト急減がない → 選択キャンセル or 0コスト確認
    no_drop_events = []
    for idx, (g, (r0, r1)) in enumerate(zip(groups, sel_ranges), start=1):
        sf = g["frames"][0]
        pre_cost = _lookup_cost_before(ui_rows, sf, offset=8) or ui_rows.get(sf, {}).get("cost") or g.get("now_cost")
        if pre_cost == "0":
            zero_cost_events.append(
                {
                    "index": idx,
                    "frame": sf,
                    "timer_text": g["timer_text"] or "時計未読",
                    "student": g["student"] or "[未確定]",
                }
            )
        nearest_drop = min((_dist_to_range(d["frame"], r0, r1) for d in drops), default=10**9)
        if nearest_drop > match_window_frames:
            no_drop_events.append(
                {
                    "index": idx,
                    "frame": sf,
                    "timer_text": g["timer_text"] or "時計未読",
                    "student": g["student"] or "[未確定]",
                    "cost_before": pre_cost or "?",
                }
            )

    # 4) 0コストスキル／透かし被り発動候補（強いカード入替があるのに近くに選択もコスト急減もない）
    drop_frames = [d["frame"] for d in drops]
    card_change_candidates = []
    last_cc_by_slot: dict[str, int] = {}
    for row in all_rows:
        if row.get("observation_kind") != "slot_card_changed":
            continue
        if row.get("review_reason"):
            continue
        try:
            cf = int(row["frame_first"])
            sim = float(row.get("similarity") or 1.0)
        except ValueError:
            continue
        # 開幕手札配り区間（戦闘開始90f以内）および弱い変化（sim >= 0.25）を除外
        if cf <= s_f + 90 or sim >= 0.25:
            continue
        sid = str(row.get("slot_id", "?"))
        if cf - last_cc_by_slot.get(sid, -10**9) < 60:
            continue
        near_sel = min((_dist_to_range(cf, r0, r1) for r0, r1 in sel_ranges), default=10**9)
        near_drop = min((abs(cf - df) for df in drop_frames), default=10**9)
        if near_sel > match_window_frames and near_drop > match_window_frames:
            last_cc_by_slot[sid] = cf
            card_change_candidates.append(
                {
                    "frame": cf,
                    "slot_id": sid,
                    "timer_text": row.get("timer_text") or ui_rows.get(cf, {}).get("timer_text") or "時計未読",
                    "similarity": round(sim, 3),
                }
            )

    return {
        "battle_id": battle_id,
        "selected_count": len(groups),
        "cost_drop_count": len(drops),
        "missed_candidates": missed_candidates,
        "zero_cost_events": zero_cost_events,
        "no_drop_events": no_drop_events,
        "card_change_candidates": card_change_candidates,
    }


def write_audit_report(results: list[dict], out_md: Path, source_label: str = "source_video.mp4") -> Path:
    lines = [
        f"# BlueArchive-TL 自動検算レポート（{source_label}）",
        "",
        "Python によるコスト収支・見逃し候補の機械検算結果です。",
        "ここに出たフレームだけを動画・AI（Gemini Neon / 6.3 Astra 等）でピンポイント再確認してください。",
        "",
    ]
    for r in results:
        bid = r["battle_id"]
        lines.append(f"## 戦闘候補 {bid}")
        lines.append(
            f"- 統合後の選択候補数（最終TLとは異なる場合あり）: `{r['selected_count']}` 件 / コスト急減検出数: `{r['cost_drop_count']}` 件"
        )
        lines.append(f"- **見逃し候補（コスト急減あり・近くに選択検出なし）**: `{len(r['missed_candidates'])}` 件")
        for m in r["missed_candidates"]:
            lines.append(
                f"  - `f={m['frame']}` (`{m['timer_text'] or '時計未読'}`) コスト `{m['cost_before']} -> {m['cost_after']}` (-{m['drop']}) / 最寄り選択まで `{m['nearest_selection_dist']}f`"
            )
        lines.append(f"- **コスト0発動チェック（0コストスキル/前借り/誤読の確認）**: `{len(r['zero_cost_events'])}` 件")
        for z in r["zero_cost_events"]:
            lines.append(f"  - #{z['index']:02d} `f={z['frame']}` (`{z['timer_text']}`) {z['student']}")
        lines.append(f"- **前後コスト急減なし（0コストスキル/選択キャンセルの確認）**: `{len(r['no_drop_events'])}` 件")
        for n in r["no_drop_events"]:
            lines.append(
                f"  - #{n['index']:02d} `f={n['frame']}` (`{n['timer_text']}`) コスト{n['cost_before']} {n['student']}"
            )
        cc_list = r.get("card_change_candidates", [])
        lines.append(f"- **0コスト／透かし被り発動候補（カード入替のみ検出）**: `{len(cc_list)}` 件")
        for cc in cc_list:
            lines.append(
                f"  - `f={cc['frame']}` (`{cc['timer_text']}`) slot{cc['slot_id']} (sim={cc['similarity']})"
            )
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ui-csv", type=Path, required=True)
    ap.add_argument("--battle-csv", action="append", required=True)
    ap.add_argument("--cards-db", action="append", default=[])
    ap.add_argument("--label-overrides-json", type=Path, default=None)
    ap.add_argument("--match-window", type=int, default=120)
    ap.add_argument("--out", type=Path, default=Path("../output/02_詳細版/source_video_audit_report.md"))
    ap.add_argument("--source-label", type=str, default="source_video.mp4")
    args = ap.parse_args()

    ui_rows = load_ui_rows(args.ui_csv)
    cards_dbs = {}
    for item in args.cards_db:
        bid_s, path_s = item.split(":", 1)
        cards_dbs[int(bid_s)] = Path(path_s)

    results = []
    for item in args.battle_csv:
        bid_s, path_s = item.split(":", 1)
        bid = int(bid_s)
        results.append(
            audit_battle(
                bid,
                Path(path_s),
                ui_rows,
                cards_db=cards_dbs.get(bid),
                label_overrides_json=args.label_overrides_json,
                match_window_frames=args.match_window,
            )
        )

    out_p = write_audit_report(results, args.out, source_label=args.source_label)
    print(f"saved={out_p}")
    for r in results:
        print(
            f"b{r['battle_id']}: sel={r['selected_count']} drops={r['cost_drop_count']} "
            f"missed={len(r['missed_candidates'])} zero_cost={len(r['zero_cost_events'])} no_drop={len(r['no_drop_events'])}"
        )


if __name__ == "__main__":
    main()
