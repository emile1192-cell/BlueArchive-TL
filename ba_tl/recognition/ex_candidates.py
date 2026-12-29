"""ui.csv と CardEvent 列を突合し、EX候補JSONL/CSVを生成する。"""
import csv
import json
from pathlib import Path
from typing import Optional
from .card_tracker import CardEvent


def load_ui_rows(ui_csv: Path) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    with ui_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows[int(r["frame"])] = r
    return rows


def _parse_int(val: Optional[str]) -> Optional[int]:
    if val is None or val == "":
        return None
    return int(val)


def build_ex_candidates(
    events: list[CardEvent],
    ui_rows: dict[int, dict],
    battle_candidate_id: int = 1,
    cost_lookback: int = 12,
    cost_lookahead: int = 12,
) -> list[dict]:
    records: list[dict] = []
    for idx, ev in enumerate(events, start=1):
        row_first = ui_rows.get(ev.frame_first, {})
        row_last = ui_rows.get(ev.frame_last, {})
        cost_before = _parse_int(row_first.get("cost"))
        if cost_before is None:
            for d in range(1, cost_lookback + 1):
                c = _parse_int(ui_rows.get(ev.frame_first - d, {}).get("cost"))
                if c is not None:
                    cost_before = c
                    break
        cost_after = _parse_int(row_last.get("cost"))
        if cost_after is None:
            for d in range(1, cost_lookahead + 1):
                c = _parse_int(ui_rows.get(ev.frame_last + d, {}).get("cost"))
                if c is not None:
                    cost_after = c
                    break
        cost_delta = None
        if cost_before is not None and cost_after is not None:
            cost_delta = cost_after - cost_before

        observed_timer_ms = _parse_int(row_first.get("timer_ms"))
        reasons = [r for r in ev.review_reason.split(",") if r]
        if observed_timer_ms is None:
            reasons.append("timer_unread")
        if ev.observation_kind == "slot_card_changed" and cost_before is None:
            reasons.append("cost_before_unread")

        state = "review" if reasons else "observed"
        records.append(
            {
                "event_id": f"b{battle_candidate_id}_e{idx:04d}",
                "parent_event_id": None,
                "stage_index": None,
                "battle_candidate_id": battle_candidate_id,
                "observation_kind": ev.observation_kind,
                "frame_first": ev.frame_first,
                "frame_last": ev.frame_last,
                "elapsed_num": _parse_int(row_first.get("elapsed_num")),
                "elapsed_den": _parse_int(row_first.get("elapsed_den")),
                "observed_timer_ms": observed_timer_ms,
                "timer_text": row_first.get("timer_text", ""),
                "inferred_timer_ms": None,
                "inference_basis": None,
                "slot_id": ev.slot_id,
                "displayed_student_id": None,
                "skill_id": None,
                "actor_id": None,
                "source_card_id": None,
                "copied_from": None,
                "cost_before": cost_before,
                "cost_after": cost_after,
                "cost_delta": cost_delta,
                "target_kind": "unknown",
                "target_id": None,
                "target_evidence": None,
                "state": state,
                "similarity": ev.similarity,
                "value_before": ev.value_before,
                "value_after": ev.value_after,
                "review_reason": ",".join(reasons),
                "evidence_frames": [ev.frame_first, ev.frame_last]
                if ev.frame_first != ev.frame_last
                else [ev.frame_first],
            }
        )
    return records


def write_ex_candidates(records: list[dict], out_dir: Path, stem: str = "ex_candidates") -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{stem}.jsonl"
    csv_path = out_dir / f"{stem}.csv"

    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    fields = [
        "event_id",
        "battle_candidate_id",
        "observation_kind",
        "frame_first",
        "frame_last",
        "timer_text",
        "observed_timer_ms",
        "slot_id",
        "cost_before",
        "cost_after",
        "cost_delta",
        "state",
        "similarity",
        "value_before",
        "value_after",
        "review_reason",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k) for k in fields})

    return jsonl_path, csv_path
