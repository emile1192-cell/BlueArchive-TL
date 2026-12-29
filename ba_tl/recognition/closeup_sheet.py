"""バフ先（頭上ミニ顔バブル・青い波紋）とリオ複製[C]を1:1原寸で視認するためのドアップ確認シート生成。

画面全体を縮小せず、元動画（または1920x1080正規化）から味方陣営エリアと手札エリアを
そのまま原寸切り出しして3コマ比較（f-10 / f-3 / 手札pre・post）で並べる。
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional

import av
from PIL import Image, ImageDraw

from ..tl_loaders import load_event_labels, load_label_overrides
from ..tl_postprocess import detect_missed_cost_drops, resolve_activation_frame
from .ex_candidates import load_ui_rows
from .viewport import get_viewport_spec, normalize_frame


def _crop_clamped(im: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    w, h = im.size
    x0 = max(0, min(w - 1, box[0]))
    y0 = max(0, min(h - 1, box[1]))
    x1 = max(x0 + 1, min(w, box[2]))
    y1 = max(y0 + 1, min(h, box[3]))
    return im.crop((x0, y0, x1, y1))


def export_closeup_sheets(
    video_path: Path,
    candidates_csv: Path,
    ui_csv: Path,
    out_dir: Path,
    *,
    battle_id: int = 1,
    stem: Optional[str] = None,
    cards_db_json: Optional[Path] = None,
    label_overrides_json: Optional[Path] = None,
    per_page: int = 4,
    ally_box: tuple[int, int, int, int] = (260, 560, 900, 920),
    hand_box: tuple[int, int, int, int] = (1180, 860, 1820, 1040),
    dedup_gap_frames: int = 25,
) -> list[Path]:
    """指定凸の全発動イベントに対し、1:1原寸ドアップ確認シートPNGを出力する。"""
    ui_rows = load_ui_rows(ui_csv)
    ev_labels = load_event_labels(cards_db_json)
    overrides = load_label_overrides(label_overrides_json)

    with candidates_csv.open("r", encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))
    starts = [r for r in all_rows if r.get("observation_kind") == "slot_selected_start"]
    ends = {
        int(r["frame_first"]): int(r["frame_last"])
        for r in all_rows
        if r.get("observation_kind") == "slot_selected_end"
    }
    card_changes = [r for r in all_rows if r.get("observation_kind") == "slot_card_changed"]

    items: list[dict] = []
    sel_ranges: list[tuple[int, int]] = []
    sel_slots: list[str] = []
    for r in starts:
        sf = int(r["frame_first"])
        ef = ends.get(sf, sf)
        sel_ranges.append((sf, ef))
        sel_slots.append(str(r.get("slot_id") or ""))
        act_f, _, _ = resolve_activation_frame(ui_rows, sf, ef)
        eid = r.get("event_id", "")
        lbl = overrides.get(eid) or overrides.get(f"f{sf}") or ev_labels.get(eid, "")
        timer = ui_rows.get(act_f, {}).get("timer_text", "") or r.get("timer_text", "")
        items.append({"frame": act_f, "tag": f"{eid} {lbl or '?'} {timer}".strip()})

    missed = detect_missed_cost_drops(
        ui_rows, battle_id, sel_ranges, sel_slots=sel_slots, card_changes=card_changes
    )
    for m in missed:
        fi = int(m["frame"])
        lbl = overrides.get(f"f{fi}", "")
        items.append({"frame": fi, "tag": f"drop_f{fi} {lbl or '?'} {m.get('timer_text', '')}".strip()})

    items.sort(key=lambda x: x["frame"])
    # 短間隔の分裂を閲覧用に間引き
    deduped: list[dict] = []
    for it in items:
        if deduped and (it["frame"] - deduped[-1]["frame"]) <= dedup_gap_frames:
            continue
        deduped.append(it)
    if not deduped:
        return []

    needed: set[int] = set()
    for it in deduped:
        f0 = it["frame"]
        needed.update((max(0, f0 - 10), max(0, f0 - 3), f0 + 30))

    vp = get_viewport_spec(video_path)
    max_f = max(needed)
    grabbed: dict[int, Image.Image] = {}
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        for i, fr in enumerate(container.decode(stream)):
            if i in needed:
                rgb = normalize_frame(
                    fr.to_ndarray(format="rgb24"),
                    (1920, 1080),
                    active_bbox=vp["active_bbox"],
                    ui_scale=vp["ui_scale"],
                )
                grabbed[i] = Image.fromarray(rgb)
            if i > max_f:
                break

    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = stem or f"{video_path.stem}_b{battle_id}_closeup"
    tile_w = ally_box[2] - ally_box[0]
    tile_h = ally_box[3] - ally_box[1]
    hand_w = hand_box[2] - hand_box[0]
    hand_h = hand_box[3] - hand_box[1]
    col3_w = max(tile_w, hand_w)
    row_h = max(tile_h, hand_h * 2)

    out_paths: list[Path] = []
    for page_idx in range(0, len(deduped), max(1, per_page)):
        chunk = deduped[page_idx : page_idx + max(1, per_page)]
        sheet = Image.new("RGB", (tile_w * 2 + col3_w, row_h * len(chunk)), (18, 18, 22))
        for ri, it in enumerate(chunk):
            f0 = it["frame"]
            im_pre = grabbed.get(max(0, f0 - 10))
            im_rel = grabbed.get(max(0, f0 - 3))
            im_post = grabbed.get(f0 + 30) or im_rel or im_pre
            y0 = ri * row_h

            if im_pre is not None:
                c1 = _crop_clamped(im_pre, ally_box)
                d = ImageDraw.Draw(c1)
                d.rectangle([0, 0, min(tile_w, 360), 20], fill=(0, 0, 0))
                d.text((4, 3), f"{it['tag']} (f-10)", fill=(255, 255, 0))
                sheet.paste(c1, (0, y0))

            if im_rel is not None:
                c2 = _crop_clamped(im_rel, ally_box)
                d = ImageDraw.Draw(c2)
                d.rectangle([0, 0, min(tile_w, 360), 20], fill=(0, 0, 0))
                d.text((4, 3), f"{it['tag']} (f-3)", fill=(120, 255, 160))
                sheet.paste(c2, (tile_w, y0))

            c3 = Image.new("RGB", (col3_w, row_h), (12, 12, 16))
            if im_pre is not None:
                c3.paste(_crop_clamped(im_pre, hand_box), (0, 0))
            if im_post is not None:
                c3.paste(_crop_clamped(im_post, hand_box), (0, hand_h))
            d3 = ImageDraw.Draw(c3)
            d3.rectangle([0, 0, 210, 20], fill=(0, 0, 0))
            d3.text((4, 3), f"hand pre/post (f={f0})", fill=(180, 220, 255))
            sheet.paste(c3, (tile_w * 2, y0))

        out_p = out_dir / f"{prefix}_p{page_idx // max(1, per_page) + 1:02d}.png"
        sheet.save(out_p)
        out_paths.append(out_p)
    return out_paths


def main() -> None:
    ap = argparse.ArgumentParser(description="バフ先・リオ複製確認用の1:1原寸ドアップシートを生成")
    ap.add_argument("video", type=Path)
    ap.add_argument("--ui-csv", type=Path, required=True)
    ap.add_argument("--candidates-csv", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--battle-id", type=int, default=1)
    ap.add_argument("--cards-db", type=Path, default=None)
    ap.add_argument("--label-overrides", type=Path, default=None)
    ap.add_argument("--per-page", type=int, default=4)
    args = ap.parse_args()

    paths = export_closeup_sheets(
        args.video,
        args.candidates_csv,
        args.ui_csv,
        args.out_dir,
        battle_id=args.battle_id,
        cards_db_json=args.cards_db,
        label_overrides_json=args.label_overrides,
        per_page=args.per_page,
    )
    print(f"generated {len(paths)} closeup sheets")
    for p in paths:
        print(f"  {p}")


if __name__ == "__main__":
    main()
