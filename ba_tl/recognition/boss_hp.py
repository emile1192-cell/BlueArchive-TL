"""各戦闘候補の開始時・終了直前のボスHPバー領域を切り出し、1枚の確認用PNGとJSON雛形を出力する。

桁数・ボス種別に依存せず全ボス共通で動作し、確定したHP値を boss_hp.json に記入すれば
export_tl.py が各凸の末尾へ自動で残りHPを出力する。
"""
import argparse
import csv
import json
from pathlib import Path
import av
from PIL import Image, ImageDraw
from .frame_batch import run_frame_callbacks
from .viewport import crop_boss_hp_normalized, get_viewport_spec


class BossHPCollector:
    """1パス走査と単独実行の両方で使えるボスHP確認シート収集器。"""

    def __init__(
        self,
        video_path: Path,
        segments_csv: Path,
        out_png: Path,
        out_json: Path,
        crop_box: tuple[int, int, int, int] = (540, 20, 1460, 180),
    ) -> None:
        with segments_csv.open("r", encoding="utf-8-sig", newline="") as f:
            segments = list(csv.DictReader(f))
        if not segments:
            raise ValueError("segments.csv に戦闘候補がありません。")

        self.out_png = out_png
        self.out_json = out_json
        self.crop_box = crop_box
        self.vp = get_viewport_spec(video_path)
        self.plan: list[dict] = []
        self.needed_frames: set[int] = set()
        for seg in segments:
            bid = int(seg["battle"])
            s_f = int(seg["start_frame"])
            e_f = int(seg["end_frame"])
            f_start = min(e_f, s_f + 15)
            f_mid = (s_f + e_f) // 2
            f_end_a = max(s_f, e_f - 12)
            f_end_b = e_f
            self.plan.append(
                {
                    "battle_id": bid,
                    "start_frame": f_start,
                    "mid_frame": f_mid,
                    "end_frames": [f_end_a, f_end_b],
                    "first_timer_ms": seg.get("first_timer_ms", ""),
                    "last_timer_ms": seg.get("last_timer_ms", ""),
                }
            )
            self.needed_frames.update((f_start, f_mid, f_end_a, f_end_b))
        self.grabbed: dict[int, Image.Image] = {}

    def on_frame(self, i: int, raw_rgb) -> None:
        if i in self.needed_frames:
            self.grabbed[i] = crop_boss_hp_normalized(
                raw_rgb,
                self.crop_box,
                active_bbox=self.vp["active_bbox"],
            )

    def finalize(self) -> tuple[int, Path, Path]:
        cw = self.crop_box[2] - self.crop_box[0]
        ch = self.crop_box[3] - self.crop_box[1]
        tw = 420
        th = max(1, int(ch * (tw / cw)))
        pad = 8
        label_w = 130
        cols = 4  # 開始 / 中盤 / 終了-12f / 終了
        row_h = th + 24
        sheet = Image.new(
            "RGB",
            (label_w + cols * (tw + pad) + pad, len(self.plan) * (row_h + pad) + pad),
            (24, 24, 28),
        )
        draw = ImageDraw.Draw(sheet)

        json_entries: dict[str, dict] = {}
        for ri, item in enumerate(self.plan):
            bid = item["battle_id"]
            y0 = pad + ri * (row_h + pad)
            draw.multiline_text((pad + 4, y0 + 16), f"Battle {bid}\nHP check", fill=(240, 240, 245))
            frames_row = [
                ("start", item["start_frame"]),
                ("mid", item["mid_frame"]),
                ("end-12f", item["end_frames"][0]),
                ("end", item["end_frames"][1]),
            ]
            for ci, (tag, fi) in enumerate(frames_row):
                x0 = label_w + pad + ci * (tw + pad)
                draw.text((x0 + 2, y0 + 2), f"{tag} (f={fi})", fill=(180, 220, 255))
                im = self.grabbed.get(fi)
                if im is not None:
                    sheet.paste(im.resize((tw, th), Image.Resampling.BILINEAR), (x0, y0 + 18))

            json_entries[str(bid)] = {
                "start_frame": item["start_frame"],
                "end_frame": item["end_frames"][1],
                "start_hp": "",
                "end_hp": "",
                "max_hp": "",
                "note": "",
            }

        self.out_png.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(self.out_png)

        if self.out_json.exists():
            try:
                old = json.loads(self.out_json.read_text(encoding="utf-8-sig")).get("battles", {})
                for k, v in json_entries.items():
                    if k in old and isinstance(old[k], dict):
                        for fld in ("start_hp", "end_hp", "max_hp", "note"):
                            if old[k].get(fld):
                                v[fld] = old[k][fld]
            except Exception:
                pass

        self.out_json.parent.mkdir(parents=True, exist_ok=True)
        self.out_json.write_text(json.dumps({"battles": json_entries}, ensure_ascii=False, indent=2), encoding="utf-8")
        return len(self.plan), self.out_png, self.out_json


def export_boss_hp_sheet(
    video_path: Path,
    segments_csv: Path,
    out_png: Path,
    out_json: Path,
    crop_box: tuple[int, int, int, int] = (540, 20, 1460, 180),
) -> tuple[int, Path, Path]:
    collector = BossHPCollector(video_path, segments_csv, out_png, out_json, crop_box=crop_box)
    run_frame_callbacks(video_path, {fi: [collector.on_frame] for fi in collector.needed_frames})
    return collector.finalize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--segments-csv", type=Path, required=True)
    ap.add_argument("--out-png", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--crop-box", type=str, default="540,95,1460,180")
    args = ap.parse_args()

    crop_box = tuple(int(x.strip()) for x in args.crop_box.split(","))
    n, png_p, json_p = export_boss_hp_sheet(args.video, args.segments_csv, args.out_png, args.out_json, crop_box=crop_box)
    print(f"battles={n} png={png_p} json={json_p}")


if __name__ == "__main__":
    main()
