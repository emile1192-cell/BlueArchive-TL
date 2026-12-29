"""指定動画・ui.csv に対してカード認識とEX候補抽出を実行し、JSONL/CSVを保存する。"""
import argparse
from collections import Counter
from pathlib import Path
import av
from .cards import CardFrameObservation, SlotObservation, load_card_profile, read_cards_frame
from .card_tracker import CardTracker
from .ex_candidates import build_ex_candidates, load_ui_rows, write_ex_candidates
from .viewport import get_viewport_spec, normalize_frame
from .alignment import Alignment


def run_card_tracking_multi(
    video_path: Path,
    ui_csv: Path,
    profile_path: Path,
    out_dir: Path,
    battle_specs: list[tuple[int, int, int, str]],
) -> dict[int, tuple[list[dict], Path, Path]]:
    """複数凸のカード追跡を『動画1パス走査』で一括実行する（凸ごとの重複デコードを削減）。

    battle_specs: [(battle_candidate_id, start_frame, end_frame, stem), ...]
    """
    if not battle_specs:
        return {}
    alignment = Alignment(ui_csv.with_name("summary.json"))
    ui_rows = load_ui_rows(ui_csv)
    profile = load_card_profile(profile_path)
    specs_sorted = sorted(battle_specs, key=lambda x: x[1])
    max_end = max(e for _, _, e, _ in specs_sorted)

    trackers: dict[int, CardTracker] = {
        bid: CardTracker(
            similarity_same=profile.thresholds["art_similarity_same"],
            stable_frames_confirm=profile.thresholds["stable_frames_confirm"],
            badge_stable_frames=profile.thresholds.get("badge_stable_frames", 3),
        )
        for bid, _, _, _ in specs_sorted
    }

    zero_sig = None
    dummy_pause_slots = tuple(
        SlotObservation(
            slot_id=int(s["slot_id"]),
            state="unknown",
            selected=False,
            cancel_red_fraction=0.0,
            art_saturation=0.0,
            art_std=0.0,
            cost_badge_color="unknown",
            signature=zero_sig,  # pause時は参照されない
        )
        for s in profile.slots
    )

    vp = get_viewport_spec(video_path)
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        for i, frame in enumerate(container.decode(stream)):
            if i > max_end:
                break
            active = [bid for bid, s_f, e_f, _ in specs_sorted if s_f <= i <= e_f]
            if not active:
                continue
            ui_row = ui_rows.get(i, {})
            try:
                p_score = float(ui_row.get("pause_score") or 0.0)
            except (TypeError, ValueError):
                p_score = 0.0
            pause_vis = (ui_row.get("pause") == "visible") or (p_score >= 0.65)
            if pause_vis:
                obs = CardFrameObservation(frame=i, slots=dummy_pause_slots, speed="unknown")
                for bid in active:
                    trackers[bid].update(obs, pause_visible=True)
                continue
            rgb = alignment.apply(
                i,
                normalize_frame(
                    frame.to_ndarray(format="rgb24"),
                    profile.size,
                    active_bbox=vp["active_bbox"],
                    ui_scale=vp["ui_scale"],
                    bottom_band_only=True,
                ),
                y_start=760,
            )
            obs = read_cards_frame(i, rgb, profile)
            for bid in active:
                trackers[bid].update(obs, pause_visible=False)

    results: dict[int, tuple[list[dict], Path, Path]] = {}
    for bid, _, _, stem in battle_specs:
        records = build_ex_candidates(trackers[bid].events, ui_rows, battle_candidate_id=bid)
        jsonl_p, csv_p = write_ex_candidates(records, out_dir, stem=stem)
        results[bid] = (records, jsonl_p, csv_p)
    return results


def run_card_tracking(
    video_path: Path,
    ui_csv: Path,
    profile_path: Path,
    out_dir: Path,
    start_frame: int,
    end_frame: int,
    battle_candidate_id: int = 1,
    stem: str = "ex_candidates",
) -> tuple[list[dict], Path, Path]:
    res = run_card_tracking_multi(
        video_path,
        ui_csv,
        profile_path,
        out_dir,
        [(battle_candidate_id, start_frame, end_frame, stem)],
    )
    return res[battle_candidate_id]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--ui-csv", type=Path, required=True)
    ap.add_argument("--profile", type=Path, default=Path("profiles/hodo_cards_1920x1080.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("../output/02_詳細版"))
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--battle-id", type=int, default=1)
    ap.add_argument("--stem", type=str, default="ex_candidates")
    args = ap.parse_args()

    records, jsonl_p, csv_p = run_card_tracking(
        args.video,
        args.ui_csv,
        args.profile,
        args.out_dir,
        args.start,
        args.end,
        battle_candidate_id=args.battle_id,
        stem=args.stem,
    )
    print(f"total={len(records)} jsonl={jsonl_p} csv={csv_p}")
    print("by_kind:", dict(Counter(r["observation_kind"] for r in records)))


if __name__ == "__main__":
    main()
