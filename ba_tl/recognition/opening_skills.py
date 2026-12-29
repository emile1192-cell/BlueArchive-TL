"""戦闘開始直後の初期手札3枚＋最初2回の補充カード（計5枠）から開始スキルを抽出する。

全ボス共通・ローカルPythonのみ。既存ラベル付き cards_bN.json があれば類似度で生徒名を照合し、
閾値未満や未登録は推測せず空欄（未確定）のまま保持する。確認用PNG（5枚並び）も出力する。
"""
import argparse
import csv
import json
from pathlib import Path
from typing import Optional
import av
import numpy as np
from PIL import Image, ImageDraw
from .cards import CardProfile, _compute_signature, load_card_profile, signature_similarity
from .frame_batch import run_frame_callbacks
from .student_cards import _clean_card_score, _extract_art_crop
from .viewport import get_viewport_spec, normalize_frame
from .alignment import Alignment


def _load_db_templates(cards_db_json: Optional[Path]) -> list[tuple[str, np.ndarray]]:
    if not cards_db_json or not cards_db_json.exists():
        return []
    data = json.loads(cards_db_json.read_text(encoding="utf-8-sig"))
    out: list[tuple[str, np.ndarray]] = []
    for entry in data.get("cards", []):
        label = (entry.get("label") or "").strip()
        sig = entry.get("signature")
        if label and sig:
            out.append((label, np.array(sig, dtype=np.float32)))
    return out


def match_card_label(
    sig: np.ndarray,
    templates: list[tuple[str, np.ndarray]],
    min_similarity: float = 0.65,
) -> tuple[str, float]:
    best_label = ""
    best_sim = -1.0
    for label, tmpl in templates:
        sim = signature_similarity(sig, tmpl)
        if sim > best_sim:
            best_sim = sim
            best_label = label
    if best_sim >= min_similarity:
        return best_label, round(best_sim, 4)
    return "", round(max(0.0, best_sim), 4)


class OpeningCollector:
    """1パス走査と単独実行の両方で使える開始スキル収集器。"""

    def __init__(
        self,
        video_path: Path,
        candidates_csv: Path,
        profile_path: Path,
        battle_start_frame: int,
        out_png: Path,
        out_json: Path,
        min_similarity: float = 0.65,
        thumb_size: tuple[int, int] = (128, 88),
        summary=None,
    ) -> None:
        self.alignment = Alignment(summary)
        self.profile: CardProfile = load_card_profile(profile_path)
        self.sig_size = tuple(self.profile.thresholds["art_signature_size"])
        self.battle_start_frame = battle_start_frame
        self.out_png = out_png
        self.out_json = out_json
        self.min_similarity = min_similarity
        self.thumb_size = thumb_size
        self.vp = get_viewport_spec(video_path)

        with candidates_csv.open("r", encoding="utf-8-sig", newline="") as f:
            all_rows = list(csv.DictReader(f))
        ends = [r for r in all_rows if r.get("observation_kind") == "slot_selected_end"]

        self.num_slots = len(self.profile.slots)
        init_offsets = (10, 25, 45)
        self.init_frames = [battle_start_frame + off for off in init_offsets]

        self.refill_targets: list[tuple[int, int, list[int]]] = []
        seen_end_frames: list[int] = []
        for ev in ends:
            fl = int(ev["frame_last"])
            if seen_end_frames and (fl - seen_end_frames[-1]) <= 20:
                continue
            seen_end_frames.append(fl)
            sid = int(ev["slot_id"])
            self.refill_targets.append((len(seen_end_frames) + self.num_slots, sid, [fl + 35, fl + 60, fl + 95, fl + 130]))
            if len(self.refill_targets) >= 2:
                break

        self.needed_frames: set[int] = set(self.init_frames)
        for _, _, fs in self.refill_targets:
            self.needed_frames.update(fs)
        # 各 (slot_id, frame) について切り出し済みの小画像だけを保持して省メモリ化
        self._needed_slots_by_frame: dict[int, set[int]] = {}
        for fi in self.init_frames:
            self._needed_slots_by_frame.setdefault(fi, set()).update(range(self.num_slots))
        for _, sid, fs in self.refill_targets:
            for fi in fs:
                self._needed_slots_by_frame.setdefault(fi, set()).add(sid)
        self._crops: dict[tuple[int, int], np.ndarray] = {}

    def on_frame(self, i: int, raw_rgb: np.ndarray) -> None:
        sids = self._needed_slots_by_frame.get(i)
        if not sids:
            return
        rgb = self.alignment.apply(
            i,
            normalize_frame(
                raw_rgb,
                self.profile.size,
                active_bbox=self.vp["active_bbox"],
                ui_scale=self.vp["ui_scale"],
                bottom_band_only=True,
            ),
            y_start=760,
        )
        for sid in sids:
            self._crops[(sid, i)] = _extract_art_crop(rgb, self.profile.slots[sid], offset_y=0).copy()

    def finalize(self, cards_db_json: Optional[Path] = None) -> dict:
        templates = _load_db_templates(cards_db_json)

        def _pick_best(slot_id: int, cand_frames: list[int]) -> tuple[Optional[np.ndarray], int]:
            best_crop = None
            best_score = -1e9
            best_f = cand_frames[0]
            for fi in cand_frames:
                crop = self._crops.get((slot_id, fi))
                if crop is None:
                    continue
                sc = _clean_card_score(crop)
                if sc > best_score:
                    best_score = sc
                    best_crop = crop
                    best_f = fi
            return best_crop, best_f

        entries: list[dict] = []
        crops_for_sheet: list[tuple[str, Optional[np.ndarray], str]] = []

        for sid in range(self.num_slots):
            crop, bf = _pick_best(sid, self.init_frames)
            label, sim = ("", 0.0)
            if crop is not None:
                sig = _compute_signature(crop, self.sig_size)
                label, sim = match_card_label(sig, templates, min_similarity=self.min_similarity)
            entries.append(
                {
                    "order": sid + 1,
                    "source": "initial_hand",
                    "slot_id": sid,
                    "frame": bf,
                    "label": label,
                    "similarity": sim,
                }
            )
            crops_for_sheet.append((f"#{sid + 1} init s{sid}", crop, label or "?"))

        for order_idx, sid, fs in self.refill_targets:
            crop, bf = _pick_best(sid, fs)
            label, sim = ("", 0.0)
            if crop is not None:
                sig = _compute_signature(crop, self.sig_size)
                label, sim = match_card_label(sig, templates, min_similarity=self.min_similarity)
            entries.append(
                {
                    "order": order_idx,
                    "source": "refill",
                    "slot_id": sid,
                    "frame": bf,
                    "label": label,
                    "similarity": sim,
                }
            )
            crops_for_sheet.append((f"#{order_idx} next s{sid}", crop, label or "?"))

        tw, th = self.thumb_size
        pad = 10
        label_h = 36
        sheet = Image.new(
            "RGB",
            (len(crops_for_sheet) * (tw + pad) + pad, th + label_h + pad * 2),
            (24, 24, 28),
        )
        draw = ImageDraw.Draw(sheet)
        for idx, (title, crop, lbl) in enumerate(crops_for_sheet):
            x0 = pad + idx * (tw + pad)
            y0 = pad
            if crop is not None:
                sheet.paste(Image.fromarray(crop).resize((tw, th), Image.Resampling.BILINEAR), (x0, y0))
            draw.text((x0 + 2, y0 + th + 4), title, fill=(180, 210, 255))
            draw.text((x0 + 2, y0 + th + 20), f"f={entries[idx]['frame']} s={entries[idx]['similarity']}", fill=(235, 235, 240))

        self.out_png.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(self.out_png)

        result = {"battle_start_frame": self.battle_start_frame, "opening_skills": entries}
        self.out_json.parent.mkdir(parents=True, exist_ok=True)
        self.out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result


def extract_opening_skills(
    video_path: Path,
    candidates_csv: Path,
    profile_path: Path,
    battle_start_frame: int,
    out_png: Path,
    out_json: Path,
    cards_db_json: Optional[Path] = None,
    min_similarity: float = 0.65,
    thumb_size: tuple[int, int] = (128, 88),
    summary=None,
) -> dict:
    collector = OpeningCollector(
        video_path,
        candidates_csv,
        profile_path,
        battle_start_frame,
        out_png,
        out_json,
        min_similarity=min_similarity,
        thumb_size=thumb_size,
        summary=summary,
    )
    run_frame_callbacks(video_path, {fi: [collector.on_frame] for fi in collector.needed_frames})
    return collector.finalize(cards_db_json=cards_db_json)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--candidates-csv", type=Path, required=True)
    ap.add_argument("--profile", type=Path, default=Path("profiles/hodo_cards_1920x1080.json"))
    ap.add_argument("--start-frame", type=int, required=True)
    ap.add_argument("--cards-db", type=Path, default=None)
    ap.add_argument("--min-sim", type=float, default=0.65)
    ap.add_argument("--out-png", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    res = extract_opening_skills(
        args.video,
        args.candidates_csv,
        args.profile,
        args.start_frame,
        args.out_png,
        args.out_json,
        cards_db_json=args.cards_db,
        min_similarity=args.min_sim,
    )
    summary = [f"{e['order']}:{e['label'] or '?'}(sim={e['similarity']})" for e in res["opening_skills"]]
    print("opening:", " / ".join(summary))


if __name__ == "__main__":
    main()
