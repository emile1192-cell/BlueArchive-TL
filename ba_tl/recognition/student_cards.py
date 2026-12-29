"""EX候補（slot_selected_start）からカード絵柄を重複排除してギャラリー画像と未ラベルテンプレートを作る。

特定の生徒・ボスをハードコードせず、複数候補フレームからクリック波紋・ポーズ画面・白飛びを避けて
最も鮮明な1枚を選び、どの編成・どの動画でも再利用できる。
"""
import argparse
import csv
import json
from pathlib import Path
import av
import numpy as np
from PIL import Image, ImageDraw
from .cards import CardProfile, _compute_signature, load_card_profile, signature_similarity
from .frame_batch import run_frame_callbacks
from .viewport import get_viewport_spec, normalize_frame
from .alignment import Alignment


def _extract_art_crop(rgb: np.ndarray, slot_cfg: dict, offset_y: int = 0) -> np.ndarray:
    ax, ay, aX, aY = slot_cfg["art"]
    h, w, _ = rgb.shape
    y0 = max(0, min(h - 1, ay + offset_y))
    y1 = max(y0 + 1, min(h, aY + offset_y))
    return rgb[y0:y1, ax:aX]


def _clean_card_score(crop: np.ndarray) -> float:
    """ギブアップ画面（白ダイアログ）・クリック青波紋・白飛び・暗転を減点して鮮明なカードを高評価する。"""
    f = crop.astype(np.float32)
    r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    sat_map = f.max(axis=2) - f.min(axis=2)
    sat = float(sat_map.mean())
    std = float(f.std())

    # ギブアップ画面の明るい白/水色ダイアログ被り
    dialog_white = float(((r > 205) & (g > 215) & (b > 220) & (sat_map < 35)).mean())
    # クリック時の明るい青・シアン波紋（エミュレータのタップ可視化円を含む）
    click_blue_mask = (b > 175) & ((b - r) > 60) & (g > 90)
    click_blue = float(click_blue_mask.mean())
    # 青波紋の高彩度が sat 加点に化けないよう、非波紋画素の平均彩度を使う
    non_blue_sat = float(sat_map[~click_blue_mask].mean()) if not bool(click_blue_mask.all()) else 0.0
    # 白飛び・黒潰れ
    white_blow = float(((r > 242) & (g > 242) & (b > 242)).mean())
    dark_crush = float(((r < 35) & (g < 35) & (b < 35)).mean())

    return (
        non_blue_sat * 0.9
        + std * 0.55
        - dialog_white * 160.0
        - click_blue * 420.0
        - white_blow * 100.0
        - dark_crush * 90.0
    )


def _compute_color_signature(crop: np.ndarray, sig_size: tuple[int, int]) -> np.ndarray:
    """RGB 3チャンネルの正規化カラー特徴ベクトルを返す（髪色・瞳色・背景色の違いを保持）。"""
    w, h = sig_size
    resized = np.asarray(Image.fromarray(crop).resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
    vec = resized.reshape(-1)
    vec = vec - float(vec.mean())
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def _mean_saturation(crop: np.ndarray) -> float:
    f = crop.astype(np.float32)
    return float((f.max(axis=2) - f.min(axis=2)).mean())


def _card_pair_similarity(
    a_gray: np.ndarray,
    a_rgb: np.ndarray,
    a_sat: float,
    b_gray: np.ndarray,
    b_rgb: np.ndarray,
    b_sat: float,
) -> tuple[float, float]:
    """(類似度, 必要な追加閾値ペナルティ) を返す。カラー同士はRGB重視、モノクロ混在は厳格化。"""
    g_sim = signature_similarity(a_gray, b_gray)
    both_color = a_sat >= 16.0 and b_sat >= 16.0
    if both_color:
        c_sim = float(np.dot(a_rgb, b_rgb))
        return 0.45 * g_sim + 0.55 * c_sim, 0.0
    # 片方または両方がモノクロの場合は誤合流を防ぐため閾値を厳しめにする
    return g_sim, 0.08


class GalleryCollector:
    """1パス走査と単独実行の両方で使えるカードギャラリー収集器。"""

    def __init__(
        self,
        video_path: Path,
        candidates_csv: Path,
        profile_path: Path,
        out_gallery_png: Path,
        out_db_json: Path,
        cluster_sim: float = 0.78,
        candidate_offsets: tuple[tuple[int, int], ...] = (
            (-4, 0),
            (-12, 0),
            (-20, 0),
            (-28, 0),
            (-45, 0),
            (-70, 0),
            (-100, 0),
            (1, -22),
        ),
        thumb_size: tuple[int, int] = (128, 88),
        summary=None,
    ) -> None:
        self.alignment = Alignment(summary)
        self.profile: CardProfile = load_card_profile(profile_path)
        self.sig_size = tuple(self.profile.thresholds["art_signature_size"])
        self.out_gallery_png = out_gallery_png
        self.out_db_json = out_db_json
        self.cluster_sim = cluster_sim
        self.thumb_size = thumb_size
        self.vp = get_viewport_spec(video_path)

        with candidates_csv.open("r", encoding="utf-8-sig", newline="") as f:
            all_rows = list(csv.DictReader(f))
        self.events = [r for r in all_rows if r.get("observation_kind") == "slot_selected_start"]
        changed_by_slot: dict[int, list[int]] = {}
        for r in all_rows:
            if r.get("observation_kind") == "slot_card_changed":
                sid = int(r["slot_id"])
                changed_by_slot.setdefault(sid, []).append(int(r["frame_last"]))
        for s_list in changed_by_slot.values():
            s_list.sort()

        if not self.events:
            raise ValueError("slot_selected_start イベントがありません。")

        self.needed: dict[int, list[tuple[dict, int]]] = {}
        for ev in self.events:
            base = int(ev["frame_first"])
            sid = int(ev["slot_id"])
            prev_changes = [cf for cf in changed_by_slot.get(sid, []) if cf <= base]
            min_safe_frame = prev_changes[-1] + 1 if prev_changes else 0
            if prev_changes and base - 2 >= min_safe_frame:
                self.needed.setdefault(base - 2, []).append((ev, 0))
            for df, dy in candidate_offsets:
                fi = max(0, base + df)
                if fi < min_safe_frame or any(base < cf <= fi for cf in changed_by_slot.get(sid, [])):
                    continue
                self.needed.setdefault(fi, []).append((ev, dy))

        self.needed_frames: set[int] = set(self.needed.keys())
        self.best_by_event: dict[str, dict] = {}

    def on_frame(self, i: int, raw_rgb: np.ndarray) -> None:
        items = self.needed.get(i)
        if not items:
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
        for ev, dy in items:
            ev_id = ev["event_id"]
            sid = int(ev["slot_id"])
            crop = _extract_art_crop(rgb, self.profile.slots[sid], offset_y=dy).copy()
            score = _clean_card_score(crop)
            prev = self.best_by_event.get(ev_id)
            if prev is None or score > prev["score"]:
                self.best_by_event[ev_id] = {
                    "event_id": ev_id,
                    "frame": i,
                    "slot_id": sid,
                    "crop": crop,
                    "sig": _compute_signature(crop, self.sig_size),
                    "rgb_sig": _compute_color_signature(crop, self.sig_size),
                    "sat": _mean_saturation(crop),
                    "score": score,
                }

    def finalize(self) -> tuple[int, int, Path, Path]:
        samples = [self.best_by_event[ev["event_id"]] for ev in self.events if ev["event_id"] in self.best_by_event]
        if not samples:
            raise ValueError("slot_selected_start イベントがありません。")
        clusters: list[dict] = []
        for s in samples:
            best_idx = -1
            best_margin = -1e9
            for ci, cl in enumerate(clusters):
                sim, pen = _card_pair_similarity(
                    s["sig"], s["rgb_sig"], s["sat"], cl["sig"], cl["rgb_sig"], cl["sat"]
                )
                margin = sim - (self.cluster_sim + pen)
                if margin >= 0.0 and margin > best_margin:
                    best_margin = margin
                    best_idx = ci
            if best_idx >= 0:
                cl = clusters[best_idx]
                cl["count"] += 1
                cl["members"].append(s["event_id"])
                if s["score"] > cl["score"]:
                    cl["crop"] = s["crop"]
                    cl["sig"] = s["sig"]
                    cl["rgb_sig"] = s["rgb_sig"]
                    cl["sat"] = s["sat"]
                    cl["score"] = s["score"]
                    cl["rep_frame"] = s["frame"]
            else:
                clusters.append(
                    {
                        "crop": s["crop"],
                        "sig": s["sig"],
                        "rgb_sig": s["rgb_sig"],
                        "sat": s["sat"],
                        "score": s["score"],
                        "rep_frame": s["frame"],
                        "count": 1,
                        "members": [s["event_id"]],
                    }
                )

        clusters.sort(key=lambda x: x["count"], reverse=True)

        cols = min(6, max(1, len(clusters)))
        rows = (len(clusters) + cols - 1) // cols
        tw, th = self.thumb_size
        pad = 12
        label_h = 38
        sheet = Image.new("RGB", (cols * (tw + pad) + pad, rows * (th + label_h + pad) + pad), (24, 24, 28))
        draw = ImageDraw.Draw(sheet)

        db_entries = []
        for idx, cl in enumerate(clusters, start=1):
            cid = f"card_{idx:02d}"
            r, c = divmod(idx - 1, cols)
            x0 = pad + c * (tw + pad)
            y0 = pad + r * (th + label_h + pad)
            thumb = Image.fromarray(cl["crop"]).resize((tw, th), Image.Resampling.BILINEAR)
            sheet.paste(thumb, (x0, y0))
            draw.text((x0 + 2, y0 + th + 4), f"{cid} (n={cl['count']})", fill=(240, 240, 245))
            draw.text((x0 + 2, y0 + th + 20), f"f={cl['rep_frame']}", fill=(180, 200, 240))
            db_entries.append(
                {
                    "card_id": cid,
                    "label": "",
                    "count": cl["count"],
                    "rep_frame": cl["rep_frame"],
                    "sig_size": list(self.sig_size),
                    "signature": [round(float(v), 6) for v in cl["sig"]],
                    "members": cl["members"],
                }
            )

        self.out_gallery_png.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(self.out_gallery_png)
        self.out_db_json.parent.mkdir(parents=True, exist_ok=True)
        self.out_db_json.write_text(json.dumps({"cards": db_entries}, ensure_ascii=False, indent=2), encoding="utf-8")
        return len(samples), len(clusters), self.out_gallery_png, self.out_db_json


def build_gallery(
    video_path: Path,
    candidates_csv: Path,
    profile_path: Path,
    out_gallery_png: Path,
    out_db_json: Path,
    cluster_sim: float = 0.78,
    candidate_offsets: tuple[tuple[int, int], ...] = (
        (-4, 0),
        (-12, 0),
        (-20, 0),
        (-28, 0),
        (-45, 0),
        (-70, 0),
        (-100, 0),
        (1, -22),
    ),
    thumb_size: tuple[int, int] = (128, 88),
    summary=None,
) -> tuple[int, int, Path, Path]:
    collector = GalleryCollector(
        video_path,
        candidates_csv,
        profile_path,
        out_gallery_png,
        out_db_json,
        cluster_sim=cluster_sim,
        candidate_offsets=candidate_offsets,
        thumb_size=thumb_size,
        summary=summary,
    )
    run_frame_callbacks(video_path, {fi: [collector.on_frame] for fi in collector.needed_frames})
    return collector.finalize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--candidates-csv", type=Path, required=True)
    ap.add_argument("--profile", type=Path, default=Path("profiles/hodo_cards_1920x1080.json"))
    ap.add_argument("--out-gallery", type=Path, required=True)
    ap.add_argument("--out-db", type=Path, required=True)
    ap.add_argument("--cluster-sim", type=float, default=0.72)
    args = ap.parse_args()

    n_samples, n_clusters, gp, dp = build_gallery(
        args.video,
        args.candidates_csv,
        args.profile,
        args.out_gallery,
        args.out_db,
        cluster_sim=args.cluster_sim,
    )
    print(f"samples={n_samples} clusters={n_clusters} gallery={gp} db={dp}")


if __name__ == "__main__":
    main()
