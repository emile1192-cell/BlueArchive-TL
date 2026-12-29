"""EX候補イベントの前後フレームから確認用コンタクトシート（PNG）を生成する。"""
import argparse
import csv
from pathlib import Path
import av
from PIL import Image, ImageDraw


def export_evidence_sheet(
    video_path: Path,
    candidates_csv: Path,
    out_path: Path,
    kind: str = "slot_selected_start",
    offsets: tuple[int, ...] = (-8, 0, 25),
    crop_box: tuple[int, int, int, int] = (1140, 740, 1920, 1020),
    thumb_width: int = 390,
    per_page: int = 0,
    anchor: str = "first",
) -> tuple[int, list[Path]]:
    with candidates_csv.open("r", encoding="utf-8-sig", newline="") as f:
        events = [r for r in csv.DictReader(f) if r.get("observation_kind") == kind]

    if not events:
        raise ValueError(f"対象イベントがありません: kind={kind}")

    anchor_col = "frame_last" if anchor == "last" else "frame_first"
    needed: set[int] = set()
    for ev in events:
        base = int(ev[anchor_col])
        for off in offsets:
            needed.add(max(0, base + off))
    max_f = max(needed)

    grabbed: dict[int, Image.Image] = {}
    container = av.open(str(video_path))
    try:
        for i, frame in enumerate(container.decode(video=0)):
            if i in needed:
                grabbed[i] = frame.to_image().crop(crop_box)
            if i > max_f:
                break
    finally:
        container.close()

    cw = crop_box[2] - crop_box[0]
    ch = crop_box[3] - crop_box[1]
    thumb_h = max(1, int(ch * (thumb_width / cw)))
    cols = len(offsets)
    label_w = 180
    pad = 6
    row_h = thumb_h + 22

    if per_page and per_page > 0:
        pages = [events[i : i + per_page] for i in range(0, len(events), per_page)]
    else:
        pages = [events]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for p_idx, page_events in enumerate(pages, start=1):
        sheet_w = label_w + cols * (thumb_width + pad) + pad
        sheet_h = len(page_events) * (row_h + pad) + pad
        sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 28))
        draw = ImageDraw.Draw(sheet)

        for r_idx, ev in enumerate(page_events):
            y0 = pad + r_idx * (row_h + pad)
            base = int(ev[anchor_col])
            txt = (
                f"{ev['event_id']}\n"
                f"f={ev['frame_first']}..{ev['frame_last']}\n"
                f"t={ev['timer_text']}\n"
                f"slot={ev['slot_id']}\n"
                f"cost={ev['cost_before']}->{ev['cost_after']}"
            )
            draw.multiline_text((pad + 4, y0 + 18), txt, fill=(235, 235, 240))

            for c_idx, off in enumerate(offsets):
                fi = max(0, base + off)
                x0 = label_w + pad + c_idx * (thumb_width + pad)
                draw.text((x0 + 2, y0 + 2), f"{off:+d}f (f={fi})", fill=(200, 220, 255))
                img = grabbed.get(fi)
                if img is not None:
                    thumb = img.resize((thumb_width, thumb_h), Image.Resampling.BILINEAR)
                    sheet.paste(thumb, (x0, y0 + 18))

        if len(pages) == 1:
            target = out_path
        else:
            target = out_path.with_name(f"{out_path.stem}_p{p_idx}{out_path.suffix}")
        sheet.save(target)
        saved.append(target)

    return len(events), saved


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--candidates-csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("../output/03_確認用画像/battle1_selected_sheet.png"))
    ap.add_argument("--kind", type=str, default="slot_selected_start")
    ap.add_argument("--offsets", type=str, default="-8,0,25")
    ap.add_argument("--crop-box", type=str, default="1140,740,1920,1020", help="x0,y0,x1,y1")
    ap.add_argument("--thumb-width", type=int, default=390)
    ap.add_argument("--per-page", type=int, default=0)
    ap.add_argument("--anchor", type=str, choices=("first", "last"), default="first")
    args = ap.parse_args()

    offsets = tuple(int(x.strip()) for x in args.offsets.split(",") if x.strip())
    crop_box = tuple(int(x.strip()) for x in args.crop_box.split(","))
    if len(crop_box) != 4:
        raise ValueError("--crop-box は x0,y0,x1,y1 の4整数で指定してください")
    count, paths = export_evidence_sheet(
        args.video,
        args.candidates_csv,
        args.out,
        kind=args.kind,
        offsets=offsets,
        crop_box=crop_box,
        thumb_width=args.thumb_width,
        per_page=args.per_page,
        anchor=args.anchor,
    )
    print(f"events={count} pages={len(paths)} saved={[str(p) for p in paths]}")


if __name__ == "__main__":
    main()
