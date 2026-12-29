"""異解像度（720p/1440p/4K）および異アスペクト比（iPad 4:3・スマホ横長 20:9 等）の自動正規化とプロファイル自動選択。

- すでに 1920x1080 の動画はゼロコピーでそのまま返す（オーバーヘッド 0）。
- 16:9 相当（720p/1440p/4K 等）は 1920x1080 へ直接リサイズ。
- 16:9 より縦長（iPad 4:3 / 3:2 等）は横幅1920基準で等倍リサイズし、上端（時計・ボスHP）と下端（コスト・カード・AUTO）を合成。
- 16:9 より横長（スマホ 19.5:9 / 20:9 等）は高さ1080基準で等倍リサイズし、左端と右端（時計・コスト・カード・AUTO）を合成。
"""
import logging
from pathlib import Path
from typing import Optional
import av
import numpy as np
from PIL import Image

from .profile import load_profile
from .relock import find_timer_shift
from .timer import TimerReader

STANDARD_SIZE = (1920, 1080)
_VIEWPORT_CACHE: dict[str, dict] = {}


def detect_active_bbox(
    frames: list[np.ndarray],
    *,
    dark_thresh: float = 10.0,
    min_bar_px: int = 16,
) -> Optional[tuple[int, int, int, int]]:
    """複数フレームから左右ピラーボックス／上下レターボックスの黒帯を除いた有効画面領域 (x0, y0, x1, y1) を検出する。

    下部の透かし文字（PowerDirector 等）の影響を避けるため、左右境界は画面上側75%から測定する。
    黒帯が無ければ None を返す。
    """
    if not frames:
        return None
    h, w = frames[0].shape[:2]
    if w < 100 or h < 100:
        return None
    upper_h = max(1, int(h * 0.75))
    mid_x0 = int(w * 0.10)
    mid_x1 = max(mid_x0 + 1, int(w * 0.90))

    col_max = np.zeros(w, dtype=np.float32)
    row_max = np.zeros(h, dtype=np.float32)
    for rgb in frames:
        if rgb.shape[:2] != (h, w):
            continue
        col_m = rgb[:upper_h].mean(axis=(0, 2))
        row_m = rgb[:, mid_x0:mid_x1].mean(axis=(1, 2))
        col_max = np.maximum(col_max, col_m)
        row_max = np.maximum(row_max, row_m)

    xs = np.where(col_max > dark_thresh)[0]
    ys = np.where(row_max > dark_thresh)[0]
    if len(xs) == 0 or len(ys) == 0:
        return None
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    if (x1 - x0) < w // 2 or (y1 - y0) < h // 2:
        return None
    has_lr_bar = x0 >= min_bar_px or (w - x1) >= min_bar_px
    has_tb_bar = y0 >= min_bar_px or (h - y1) >= min_bar_px
    if not (has_lr_bar or has_tb_bar):
        return None
    return (x0 if x0 >= min_bar_px else 0, y0 if y0 >= min_bar_px else 0, x1 if (w - x1) >= min_bar_px else w, y1 if (h - y1) >= min_bar_px else h)


def classify_aspect(width: int, height: int) -> str:
    """アスペクト比から画面種別を分類する。"""
    if width <= 0 or height <= 0:
        raise ValueError(f"不正な解像度: {width}x{height}")
    ratio = width / float(height)
    if ratio < 1.70:
        return "tall_ipad"
    if ratio > 1.85:
        return "wide_phone"
    return "standard_16_9"


def normalize_frame(
    rgb: np.ndarray,
    target_size: tuple[int, int] = STANDARD_SIZE,
    *,
    active_bbox: Optional[tuple[int, int, int, int]] = None,
    ui_scale: float = 1.0,
    ui_bands_only: bool = False,
    bottom_band_only: bool = False,
) -> np.ndarray:
    """任意解像度・任意比率・黒帯付きRGBフレームを target_size (1920x1080) の標準UI配置へ正規化する。

    ui_bands_only=True の場合、UI認識で参照する上下帯域（上280px・下280px）だけをリサイズして高速化する。
    bottom_band_only=True の場合、カード追跡で参照する下帯域（下280px）だけをリサイズしてさらに高速化する。
    """
    if active_bbox is not None:
        x0, y0, x1, y1 = active_bbox
        rgb = rgb[y0:y1, x0:x1]
    h, w = rgb.shape[:2]
    tw, th = target_size
    if (w, h) == (tw, th) and abs(ui_scale - 1.0) < 1e-4:
        return rgb

    kind = classify_aspect(w, h)

    if kind == "standard_16_9" and abs(ui_scale - 1.0) < 1e-4:
        if ui_bands_only or bottom_band_only:
            band_h = min(280, th // 2)
            sy = h / float(th)
            src_band_h = min(h, int(np.ceil(band_h * sy)) + 2)
            out_band_h = max(band_h, int(round(src_band_h / sy)))
            out = np.zeros((th, tw, 3), dtype=np.uint8)
            if not bottom_band_only:
                top_s = np.asarray(
                    Image.fromarray(rgb[:src_band_h]).resize((tw, out_band_h), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
                out[:band_h, :] = top_s[:band_h, :]
            bot_s = np.asarray(
                Image.fromarray(rgb[h - src_band_h :]).resize((tw, out_band_h), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
            out[th - band_h :, :] = bot_s[out_band_h - band_h :, :]
            return out
        return np.asarray(Image.fromarray(rgb).resize((tw, th), Image.Resampling.BILINEAR), dtype=np.uint8)

    if kind == "tall_ipad" or (kind == "standard_16_9" and abs(ui_scale - 1.0) >= 1e-4):
        # 横幅基準の等倍スケーリング（iPadセーフエリア時は ui_scale で微調整）
        # 上半分は上端右寄せ、下半分は下端右寄せで貼り合わせ（時計・カード・コスト・AUTOを右端基準で揃える）
        scale = (tw / float(w)) * float(ui_scale)
        new_w = max(1, int(round(w * scale)))
        rw = min(new_w, tw)
        out = np.zeros((th, tw, 3), dtype=np.uint8)
        if ui_bands_only or bottom_band_only:
            band_h = min(280, th // 2)
            src_band_h = min(h, int(np.ceil(band_h / scale)) + 2)
            out_band_h = max(band_h, int(round(src_band_h * scale)))
            if not bottom_band_only:
                top_s = np.asarray(
                    Image.fromarray(rgb[:src_band_h]).resize((new_w, out_band_h), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
                out[:band_h, tw - rw :] = top_s[:band_h, new_w - rw :]
            bot_s = np.asarray(
                Image.fromarray(rgb[h - src_band_h :]).resize((new_w, out_band_h), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
            out[th - band_h :, tw - rw :] = bot_s[out_band_h - band_h :, new_w - rw :]
            return out

        im = Image.fromarray(rgb)
        new_h = max(th, int(round(h * scale)))
        scaled = np.asarray(im.resize((new_w, new_h), Image.Resampling.BILINEAR), dtype=np.uint8)
        top_h = th // 2
        bot_h = th - top_h
        out[:top_h, tw - rw :] = scaled[:top_h, new_w - rw :]
        out[top_h:, tw - rw :] = scaled[new_h - bot_h :, new_w - rw :]
        return out

    # wide_phone: 高さ th 基準で等倍スケーリング（iPhoneセーフエリア時は ui_scale で微調整）
    # 上下帯域のみモード時は上280px/下280pxだけ高速リサイズ
    scale = (th / float(h)) * float(ui_scale)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    rw = min(new_w, tw)
    if ui_bands_only or bottom_band_only:
        band_h = min(280, th // 2)
        src_band_h = min(h, int(np.ceil(band_h / scale)) + 2)
        out_band_h = max(band_h, int(round(src_band_h * scale)))
        out = np.zeros((th, tw, 3), dtype=np.uint8)
        if not bottom_band_only:
            top_s = np.asarray(
                Image.fromarray(rgb[:src_band_h]).resize((new_w, out_band_h), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
            out[:band_h, tw - rw :] = top_s[:band_h, new_w - rw :]
        bot_s = np.asarray(
            Image.fromarray(rgb[h - src_band_h :]).resize((new_w, out_band_h), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        out[th - band_h :, tw - rw :] = bot_s[out_band_h - band_h :, new_w - rw :]
        return out

    im = Image.fromarray(rgb)
    scaled = np.asarray(im.resize((new_w, new_h), Image.Resampling.BILINEAR), dtype=np.uint8)
    left_w = min(tw // 2, new_w)
    right_w = min(tw - left_w, new_w)
    out = np.zeros((th, tw, 3), dtype=np.uint8)
    top_h = min(th // 2, new_h)
    bot_h = min(th - top_h, new_h)
    out[:top_h, :left_w, :] = scaled[:top_h, :left_w, :]
    out[:top_h, tw - right_w :, :] = scaled[:top_h, new_w - right_w :, :]
    out[th - bot_h :, :left_w, :] = scaled[new_h - bot_h :, :left_w, :]
    out[th - bot_h :, tw - right_w :, :] = scaled[new_h - bot_h :, new_w - right_w :, :]
    return out


def crop_boss_hp_normalized(
    rgb: np.ndarray,
    crop_box_1080: tuple[int, int, int, int] = (540, 20, 1460, 180),
    target_size: tuple[int, int] = STANDARD_SIZE,
    *,
    active_bbox: Optional[tuple[int, int, int, int]] = None,
) -> Image.Image:
    """任意解像度・任意比率・黒帯付きフレームから、上部中央のボスHPバーを途切れなく切り出す。"""
    if active_bbox is not None:
        x0_a, y0_a, x1_a, y1_a = active_bbox
        rgb = rgb[y0_a:y1_a, x0_a:x1_a]
    h, w = rgb.shape[:2]
    tw, th = target_size
    x0, y0, x1, y1 = crop_box_1080
    kind = classify_aspect(w, h)

    if (w, h) == (tw, th):
        return Image.fromarray(rgb[y0:y1, x0:x1])

    im = Image.fromarray(rgb)
    if kind == "standard_16_9":
        scaled = im.resize((tw, th), Image.Resampling.BILINEAR)
        return scaled.crop((x0, y0, x1, y1))

    if kind == "tall_ipad":
        new_h = max(th, int(round(h * (tw / float(w)))))
        scaled = im.resize((tw, new_h), Image.Resampling.BILINEAR)
        return scaled.crop((x0, y0, x1, min(new_h, y1)))

    # wide_phone: 高さ th 基準でスケーリングし、中央からの相対オフセットで切り出す
    new_w = max(tw, int(round(w * (th / float(h)))))
    scaled = im.resize((new_w, th), Image.Resampling.BILINEAR)
    cx = new_w // 2
    ref_cx = tw // 2
    nx0 = max(0, cx + (x0 - ref_cx))
    nx1 = min(new_w, cx + (x1 - ref_cx))
    return scaled.crop((nx0, y0, nx1, y1))


def _sample_video_frames(video_path: Path, sample_count: int = 8) -> tuple[tuple[int, int], list[np.ndarray]]:
    """動画全体から等間隔に最大 sample_count フレームを高速シークでサンプリングする。"""
    frames: list[np.ndarray] = []
    orig_size = (0, 0)
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        orig_size = (int(stream.codec_context.width), int(stream.codec_context.height))
        dur = container.duration  # microseconds (AV_TIME_BASE = 1_000_000)
        if dur and dur > 0:
            # 冒頭5%〜終盤90%の間を均等サンプリング
            ratios = [0.05 + 0.85 * (k / max(1, sample_count - 1)) for k in range(sample_count)]
            for r in ratios:
                target_us = int(dur * r)
                try:
                    container.seek(target_us)
                    for frame in container.decode(stream):
                        frames.append(frame.to_ndarray(format="rgb24"))
                        break
                except Exception:
                    continue
        if not frames:
            # シークできない動画の場合は先頭から間引き取得
            container.seek(0)
            for idx, frame in enumerate(container.decode(stream)):
                if idx % 120 == 0:
                    frames.append(frame.to_ndarray(format="rgb24"))
                    if len(frames) >= sample_count:
                        break
    return orig_size, frames


def _discover_profile_pairs(profiles_dir: Path) -> list[tuple[Path, Path]]:
    """profiles_dir から (UIプロファイル, 対応カードプロファイル) の候補ペアを列挙する。"""
    preferred = [
        ("full_1920x1080.json", "full_cards_1920x1080.json"),
        ("hodo_1920x1080.json", "hodo_cards_1920x1080.json"),
    ]
    pairs: list[tuple[Path, Path]] = []
    seen: set[Path] = set()
    for ui_name, card_name in preferred:
        ui_p = (profiles_dir / ui_name).resolve()
        card_p = (profiles_dir / card_name).resolve()
        if ui_p.exists() and card_p.exists():
            pairs.append((ui_p, card_p))
            seen.add(ui_p)
    return pairs


def get_viewport_spec(
    video_path: Path,
    profiles_dir: Optional[Path] = None,
    *,
    sample_count: int = 8,
    max_shift: int = 24,
) -> dict:
    """動画の黒帯境界 (active_bbox) と最適 UI スケール (ui_scale) を検出してキャッシュする。"""
    key = str(Path(video_path).resolve())
    if key in _VIEWPORT_CACHE:
        return _VIEWPORT_CACHE[key]

    orig_size, raw_frames = _sample_video_frames(Path(video_path), sample_count=sample_count)
    active_bbox = detect_active_bbox(raw_frames)
    if active_bbox is not None:
        eff_w = active_bbox[2] - active_bbox[0]
        eff_h = active_bbox[3] - active_bbox[1]
    else:
        eff_w, eff_h = orig_size
    aspect_kind = classify_aspect(eff_w, eff_h) if eff_w > 0 and eff_h > 0 else "unknown"

    ui_scale = 1.0
    if aspect_kind == "wide_phone":
        # スマホ超横長（ネイティブ21:9・16:9枠内上下黒帯21:9の両方）の左右セーフエリア余白と UI スケールを自動検出
        pdir = profiles_dir or (Path(__file__).resolve().parents[2] / "profiles")
        pairs = _discover_profile_pairs(pdir)
        if pairs and raw_frames:
            prof = load_profile(pairs[0][0])
            t_reader = TimerReader(prof)
            direct_ok = sum(
                1
                for rgb in raw_frames
                if t_reader.read(prof.crop(normalize_frame(rgb, active_bbox=active_bbox, ui_bands_only=True)))[0] is not None
                or find_timer_shift(normalize_frame(rgb, active_bbox=active_bbox, ui_bands_only=True), prof, t_reader, max_shift=max_shift) is not None
            )
            if direct_ok == 0:
                tx, ty, tX, tY = prof.boxes["timer"]
                ix, iy, iX, iY = prof.boxes["icon"]
                probe_frames = raw_frames[1 : min(len(raw_frames), 6)] or raw_frames[:2]
                best_wide = (-1.0, 1.0, 0)  # (score, scale, dx)
                for cand_s in (0.96, 1.00, 0.92, 0.90, 0.94, 0.98, 0.88):
                    for rgb in probe_frames:
                        nrgb = normalize_frame(rgb, active_bbox=active_bbox, ui_scale=cand_s, ui_bands_only=True)
                        best_raw = (-1.0, 0, 0)
                        for dy in range(-6, 7, 2):
                            for dx in range(-240, -20, 3):
                                if ix + dx < 0 or tX + dx > 1920 or ty + dy < 0 or tY + dy > 280:
                                    continue
                                ms, sc, _ = t_reader.read({
                                    "timer": nrgb[ty + dy : tY + dy, tx + dx : tX + dx],
                                    "icon": nrgb[iy + dy : iY + dy, ix + dx : iX + dx],
                                })
                                fsc = float(sc)
                                if fsc > best_raw[0]:
                                    best_raw = (fsc, dx, dy)
                                if ms is not None and fsc > best_wide[0]:
                                    best_wide = (fsc, cand_s, dx)
                        # 最高生スコア周辺を 1px 微調整
                        if best_raw[0] >= 0.35:
                            bx, by = best_raw[1], best_raw[2]
                            for dy in range(by - 2, by + 3):
                                for dx in range(bx - 3, bx + 4):
                                    if ix + dx < 0 or tX + dx > 1920 or ty + dy < 0 or tY + dy > 280:
                                        continue
                                    ms, sc, _ = t_reader.read({
                                        "timer": nrgb[ty + dy : tY + dy, tx + dx : tX + dx],
                                        "icon": nrgb[iy + dy : iY + dy, ix + dx : iX + dx],
                                    })
                                    if ms is not None and float(sc) > best_wide[0]:
                                        best_wide = (float(sc), cand_s, dx)
                    if best_wide[0] >= 0.82:
                        break
                # 見つかった最良スケール周辺を ±0.01 微調整
                if best_wide[0] > 0.0:
                    base_s, base_dx = best_wide[1], best_wide[2]
                    for ds in (-0.01, 0.01):
                        cand_s = round(base_s + ds, 3)
                        for rgb in probe_frames:
                            nrgb = normalize_frame(rgb, active_bbox=active_bbox, ui_scale=cand_s, ui_bands_only=True)
                            for dy in range(-3, 4):
                                for dx in range(base_dx - 10, base_dx + 11):
                                    if ix + dx < 0 or tX + dx > 1920 or ty + dy < 0 or tY + dy > 280:
                                        continue
                                    ms, sc, _ = t_reader.read({
                                        "timer": nrgb[ty + dy : tY + dy, tx + dx : tX + dx],
                                        "icon": nrgb[iy + dy : iY + dy, ix + dx : iX + dx],
                                    })
                                    if ms is not None and float(sc) > best_wide[0]:
                                        best_wide = (float(sc), cand_s, dx)
                if best_wide[0] > 0.0 and best_wide[2] < -20:
                    ui_scale = best_wide[1]
                    scale_px = (1080.0 / float(eff_h)) * ui_scale
                    right_trim = int(round(-best_wide[2] / scale_px))
                    bx0, by0, bx1, by1 = active_bbox if active_bbox is not None else (0, 0, orig_size[0], orig_size[1])
                    if (bx1 - right_trim) - bx0 > eff_w // 2:
                        active_bbox = (bx0, by0, bx1 - right_trim, by1)
    elif active_bbox is not None or aspect_kind == "tall_ipad":
        pdir = profiles_dir or (Path(__file__).resolve().parents[2] / "profiles")
        pairs = _discover_profile_pairs(pdir)
        if pairs:
            prof = load_profile(pairs[0][0])
            t_reader = TimerReader(prof)
            best_rank = (-1, -1.0)
            best_scale = 1.0
            for cand_s in (1.0, 1.03, 1.06, 0.97):
                hits = 0
                score_sum = 0.0
                for rgb in raw_frames:
                    nrgb = normalize_frame(rgb, active_bbox=active_bbox, ui_scale=cand_s)
                    ms, sc, _ = t_reader.read(prof.crop(nrgb))
                    if ms is not None:
                        hits += 1
                        score_sum += float(sc) + 0.05
                        continue
                    found = find_timer_shift(nrgb, prof, t_reader, max_shift=max_shift)
                    if found is not None:
                        hits += 1
                        score_sum += float(found[2])
                rank = (hits, score_sum)
                if rank > best_rank:
                    best_rank = rank
                    best_scale = cand_s
                if cand_s == 1.0 and hits >= max(2, len(raw_frames) // 2):
                    break
            if best_rank[0] > 0:
                ui_scale = best_scale

    spec = {
        "orig_size": list(orig_size),
        "active_bbox": active_bbox,
        "aspect_kind": aspect_kind,
        "ui_scale": ui_scale,
    }
    _VIEWPORT_CACHE[key] = spec
    if active_bbox is not None or abs(ui_scale - 1.0) >= 1e-4:
        logging.info(
            "ビューポート自動補正: orig=%dx%d active_bbox=%s aspect=%s ui_scale=%.3f",
            orig_size[0],
            orig_size[1],
            active_bbox,
            aspect_kind,
            ui_scale,
        )
    return spec


def auto_select_profiles(
    video_path: Path,
    profiles_dir: Path,
    *,
    sample_count: int = 8,
    max_shift: int = 24,
) -> tuple[Path, Path, dict]:
    """動画を数フレームサンプリングし、最も時計スコアの高い (ui_profile, card_profile, info) を自動選択する。"""
    pairs = _discover_profile_pairs(profiles_dir)
    if not pairs:
        raise FileNotFoundError(f"利用可能なプロファイルペアが見つかりません: {profiles_dir}")

    spec = get_viewport_spec(video_path, profiles_dir=profiles_dir, sample_count=sample_count, max_shift=max_shift)
    orig_size, raw_frames = _sample_video_frames(video_path, sample_count=sample_count)
    active_bbox = spec["active_bbox"]
    ui_scale = spec["ui_scale"]
    aspect_kind = spec["aspect_kind"]
    norm_frames = [normalize_frame(rgb, active_bbox=active_bbox, ui_scale=ui_scale) for rgb in raw_frames]

    best_pair = pairs[0]
    best_rank = (-1, -1.0)  # (direct_hits + shift_hits, total_score)
    best_detail: dict = {}
    all_scores: dict[str, dict] = {}

    for ui_p, card_p in pairs:
        prof = load_profile(ui_p)
        t_reader = TimerReader(prof)
        direct_hits = 0
        shift_hits = 0
        total_score = 0.0
        sample_shifts: list[tuple[int, int]] = []

        for nrgb in norm_frames:
            crops = prof.crop(nrgb)
            ms, sc, _ = t_reader.read(crops)
            if ms is not None:
                direct_hits += 1
                total_score += float(sc) + 0.05  # ズレ0で直接読めるプロファイルを優遇
                sample_shifts.append((0, 0))
                continue
            found = find_timer_shift(nrgb, prof, t_reader, max_shift=max_shift)
            if found is not None:
                dx, dy, fsc = found
                shift_hits += 1
                total_score += float(fsc)
                sample_shifts.append((dx, dy))

        hits = direct_hits + shift_hits
        detail = {
            "direct_hits": direct_hits,
            "shift_hits": shift_hits,
            "samples": len(norm_frames),
            "score_sum": round(total_score, 4),
            "shifts": sample_shifts[:3],
        }
        all_scores[ui_p.name] = detail
        rank = (hits, total_score)
        if rank > best_rank:
            best_rank = rank
            best_pair = (ui_p, card_p)
            best_detail = detail

    info = {
        "orig_size": list(orig_size),
        "aspect_kind": aspect_kind,
        "selected_ui_profile": best_pair[0].name,
        "selected_card_profile": best_pair[1].name,
        "best_detail": best_detail,
        "candidates": all_scores,
    }
    logging.info(
        "プロファイル自動選択: %dx%d (%s) -> UI=%s / Card=%s (direct=%s, shift=%s)",
        orig_size[0],
        orig_size[1],
        aspect_kind,
        best_pair[0].name,
        best_pair[1].name,
        best_detail.get("direct_hits", 0),
        best_detail.get("shift_hits", 0),
    )
    return best_pair[0], best_pair[1], info
