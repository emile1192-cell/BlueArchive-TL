"""スキルカード3スロット・選択赤帯・コスト丸色・倍速表示の1フレーム観測。"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import json
import numpy as np
from PIL import Image
from .glyphs import feature, luminance


@dataclass(frozen=True)
class CardProfile:
    name: str
    size: tuple
    slots: tuple
    speed_box: tuple
    thresholds: dict
    cancel_template: Optional[np.ndarray] = None

    def validate_rgb(self, rgb: np.ndarray) -> None:
        if (rgb.shape[1], rgb.shape[0]) != self.size:
            raise ValueError(f"解像度不一致: {rgb.shape[1]}x{rgb.shape[0]} / {self.size}")


def load_card_profile(path: Path) -> CardProfile:
    path = path.resolve()
    d = json.loads(path.read_text(encoding="utf-8-sig"))
    size = tuple(d["size"])
    if len(size) != 2 or min(size) <= 0:
        raise ValueError("不正なカードプロファイル解像度")
    slots = []
    for s in d["slots"]:
        for key in ("art", "cost_badge", "cancel"):
            x, y, X, Y = s[key]
            if not (0 <= x < X <= size[0] and 0 <= y < Y <= size[1]):
                raise ValueError(f"不正なカードROI: slot={s['slot_id']} key={key}")
        slots.append(
            {
                "slot_id": int(s["slot_id"]),
                "art": tuple(s["art"]),
                "cost_badge": tuple(s["cost_badge"]),
                "cancel": tuple(s["cancel"]),
            }
        )
    sx, sy, sX, sY = d["speed"]
    if not (0 <= sx < sX <= size[0] and 0 <= sy < sY <= size[1]):
        raise ValueError("不正なspeed ROI")

    cancel_tmpl: Optional[np.ndarray] = None
    tmpl_name = d.get("cancel_template")
    if tmpl_name:
        tmpl_path = path.parent / tmpl_name
        raw = json.loads(tmpl_path.read_text(encoding="utf-8-sig"))
        t = np.array(raw["cancel"][0], dtype=np.float32)
        t = t - t.mean()
        n = float(np.linalg.norm(t))
        if n > 1e-6:
            cancel_tmpl = t / n

    return CardProfile(
        d["name"], size, tuple(slots), tuple(d["speed"]), dict(d["thresholds"]), cancel_template=cancel_tmpl
    )


@dataclass(frozen=True)
class SlotObservation:
    slot_id: int
    state: str  # "selected" | "available" | "grey" | "unknown"
    selected: bool
    cancel_red_fraction: float
    art_saturation: float
    art_std: float
    cost_badge_color: str  # "blue" | "dark" | "unknown"
    signature: np.ndarray  # 正規化ベクトル（1D float32）


@dataclass(frozen=True)
class CardFrameObservation:
    frame: int
    slots: tuple
    speed: str  # "fast" | "normal" | "unknown"


def _fast_percentile(flat: np.ndarray, p: float) -> float:
    n = flat.size
    if n == 0:
        return 0.0
    if n == 1:
        return float(flat[0])
    idx = (p / 100.0) * (n - 1)
    lo = int(idx)
    hi = min(n - 1, lo + 1)
    kth = [lo] if lo == hi else [lo, hi]
    part = np.partition(flat, kth)
    frac = idx - lo
    return float(part[lo]) * (1.0 - frac) + float(part[hi]) * frac


def _compute_signature(rgb_crop: np.ndarray, size_wh: tuple, gray: Optional[np.ndarray] = None) -> np.ndarray:
    if gray is None:
        gray = (
            0.299 * rgb_crop[:, :, 0].astype(np.float32)
            + 0.587 * rgb_crop[:, :, 1].astype(np.float32)
            + 0.114 * rgb_crop[:, :, 2].astype(np.float32)
        )
    # 白いチャージ扇形やハイライトの影響を和らげるため、
    # 局所勾配ではなくコントラスト圧縮（平方根トーン＋中央付近重視）で特徴を作る。
    # さらに上下端のフレーム・ワイプ境界を避けて内側を少しトリム。
    h, w = gray.shape
    my, mx = max(1, h // 8), max(1, w // 12)
    inner = gray[my : h - my, mx : w - mx]
    # チャージ中の白飛び領域（上位側）はクリップして同一カードの明暗差を抑える
    p85 = _fast_percentile(inner.ravel(), 85.0)
    cap = max(p85, 160.0)
    compressed = np.minimum(inner, cap)
    img = Image.fromarray(np.clip(compressed, 0, 255).astype(np.uint8), mode="L")
    small = np.asarray(img.resize(size_wh, Image.Resampling.BILINEAR), dtype=np.float32).reshape(-1)
    small = small - small.mean()
    norm = float(np.linalg.norm(small))
    if norm < 1e-5:
        return np.zeros_like(small, dtype=np.float32)
    return small / norm


def signature_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-5 or nb < 1e-5:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _fast_median_channel(ch: np.ndarray) -> float:
    """np.median(ch) と完全一致する高速中央値（uint8のままnp.partition使用）。"""
    flat = ch.ravel()
    n = flat.size
    if n == 0:
        return 0.0
    mid = n // 2
    if n & 1:
        return float(np.partition(flat, mid)[mid])
    part = np.partition(flat, (mid - 1, mid))
    return 0.5 * (float(part[mid - 1]) + float(part[mid]))


def _read_speed(rgb_crop: np.ndarray, th: dict) -> str:
    r = _fast_median_channel(rgb_crop[:, :, 0])
    g = _fast_median_channel(rgb_crop[:, :, 1])
    b = _fast_median_channel(rgb_crop[:, :, 2])
    if r >= th["speed_yellow_min_r"] and g >= th["speed_yellow_min_r"] * 0.72 and b < r * 0.55:
        return "fast"
    if r >= th["speed_white_min_b"] and g >= th["speed_white_min_b"] and b >= th["speed_white_min_b"]:
        return "normal"
    return "unknown"


def _max_shifted_corr(
    crop_rgb: np.ndarray,
    tmpl_norm: np.ndarray,
    shifts_y=(-6, -3, 0, 3, 6),
    shifts_x=(-14, -10, -6, -2, 0, 2, 6, 10, 14),
) -> float:
    """位置ズレ（選択アニメーション・スロット幅差）に耐える「キャンセル」文字の最大正規化相関。"""
    f = feature(luminance(crop_rgb))
    if f is None or f.shape != tmpl_norm.shape:
        return 0.0
    th, tw = tmpl_norm.shape
    best = -1.0
    for dy in shifts_y:
        y0_s = max(0, dy)
        y1_s = min(th, th + dy)
        y0_t = max(0, -dy)
        y1_t = min(th, th - dy)
        if y1_s <= y0_s:
            continue
        for dx in shifts_x:
            x0_s = max(0, dx)
            x1_s = min(tw, tw + dx)
            x0_t = max(0, -dx)
            x1_t = min(tw, tw - dx)
            if x1_s <= x0_s:
                continue
            sub_f = f[y0_s:y1_s, x0_s:x1_s]
            sub_t = tmpl_norm[y0_t:y1_t, x0_t:x1_t]
            sf = sub_f - sub_f.mean()
            nf = float(np.linalg.norm(sf))
            if nf < 1e-5:
                continue
            nt = float(np.linalg.norm(sub_t))
            if nt < 1e-5:
                continue
            val = float(np.sum(sf * sub_t) / (nf * nt))
            if val > best:
                best = val
    return best if best > -1.0 else 0.0


def read_cards_frame(frame: int, rgb: np.ndarray, profile: CardProfile) -> CardFrameObservation:
    profile.validate_rgb(rgb)
    th = profile.thresholds
    sig_size = tuple(th["art_signature_size"])
    slots = []
    for s in profile.slots:
        ax, ay, aX, aY = s["art"]
        art = rgb[ay:aY, ax:aX]
        cx, cy, cX, cY = s["cost_badge"]
        badge = rgb[cy:cY, cx:cX]
        kx, ky, kX, kY = s["cancel"]
        cancel = rgb[ky:kY, kx:kX]

        # 赤帯（「キャンセル」）画素率＋文字テンプレート照合
        # スマホ超横長（iPhone等）では選択時の浮き上がり位置が上方向へ約32pxズレるため上側帯域も確認
        def _cancel_metrics(patch: np.ndarray) -> tuple[float, float]:
            rm = (patch[:, :, 0] > 170) & (patch[:, :, 1] < 90) & (patch[:, :, 2] < 90)
            wm = (patch[:, :, 0] > 215) & (patch[:, :, 1] > 215) & (patch[:, :, 2] > 215)
            return float(rm.mean()), float(wm.mean())

        cancel_red_fraction, cancel_white_fraction = _cancel_metrics(cancel)
        if cancel_red_fraction < th["cancel_red_fraction"] and ky >= 32:
            up_patch = rgb[ky - 32 : kY - 32, kx:kX]
            up_red, up_white = _cancel_metrics(up_patch)
            if up_red > cancel_red_fraction:
                cancel = up_patch
                cancel_red_fraction, cancel_white_fraction = up_red, up_white

        # 絵柄の彩度・コントラスト・正規化シグネチャ（np.maximum/minimumでSIMD高速化＋gray再利用）
        ar, ag, ab = art[:, :, 0], art[:, :, 1], art[:, :, 2]
        sat = float((np.maximum(np.maximum(ar, ag), ab) - np.minimum(np.minimum(ar, ag), ab)).mean())
        gray = (
            0.299 * ar.astype(np.float32)
            + 0.587 * ag.astype(np.float32)
            + 0.114 * ab.astype(np.float32)
        )
        art_std = float(gray.std())
        sig = _compute_signature(art, sig_size, gray=gray)

        if cancel_red_fraction >= th["cancel_red_fraction"] and cancel_white_fraction >= th.get("cancel_white_fraction", 0.04):
            if profile.cancel_template is not None:
                text_score = _max_shifted_corr(cancel, profile.cancel_template)
                # 白い動画透かし（PowerDirector等）が「キャンセル」文字に被ると相関が落ちるため、
                # カード絵柄が正常に映っていて（フラッシュ暗転ではない）赤帯が十分濃い場合は救済する
                watermark_red = th.get("cancel_watermark_red_fraction", 0.50)
                selected = (text_score >= th.get("cancel_text_score", 0.35)) or (
                    art_std >= th["art_min_std"]
                    and cancel_red_fraction >= watermark_red
                    and cancel_white_fraction >= 0.08
                )
            else:
                selected = True
        else:
            selected = False

        # コスト丸の色（青=軽減あり / 黒系=通常）
        blue_mask = (
            (badge[:, :, 2] > 165)
            & (badge[:, :, 0] < 110)
            & (badge[:, :, 1] > 60)
            & (badge[:, :, 1] < 190)
        )
        dark_mask = (badge[:, :, 0] < 90) & (badge[:, :, 1] < 90) & (badge[:, :, 2] < 95)
        blue_frac = float(blue_mask.mean())
        dark_frac = float(dark_mask.mean())
        if blue_frac >= th["blue_badge_fraction"]:
            badge_color = "blue"
        elif dark_frac >= th["dark_badge_fraction"]:
            badge_color = "dark"
        else:
            badge_color = "unknown"

        if art_std < th["art_min_std"]:
            state = "unknown"
        elif selected:
            state = "selected"
        elif sat >= th["art_saturation_available"]:
            state = "available"
        else:
            state = "grey"

        slots.append(
            SlotObservation(
                slot_id=s["slot_id"],
                state=state,
                selected=selected,
                cancel_red_fraction=cancel_red_fraction,
                art_saturation=sat,
                art_std=art_std,
                cost_badge_color=badge_color,
                signature=sig,
            )
        )

    sx, sy, sX, sY = profile.speed_box
    speed = _read_speed(rgb[sy:sY, sx:sX], th)

    # ゲームUI上、同時に複数スロットが「キャンセル」選択状態になることはない。
    # また、赤い広範囲エフェクトが画面下部を覆った場合は他スロットにも赤が滲むため、
    # 最大赤率スロット以外が閾値に近い赤さを持っている場合も選択を無効化する。
    selected_count = sum(1 for s in slots if s.selected)
    red_fracs = sorted((s.cancel_red_fraction for s in slots), reverse=True)
    effect_bleed = selected_count == 1 and len(red_fracs) >= 2 and red_fracs[1] >= th.get("cancel_effect_bleed_second_max", 0.06)
    if selected_count >= 2 or effect_bleed:
        slots = [
            SlotObservation(
                slot_id=s.slot_id,
                state="unknown" if s.selected else s.state,
                selected=False,
                cancel_red_fraction=s.cancel_red_fraction,
                art_saturation=s.art_saturation,
                art_std=s.art_std,
                cost_badge_color=s.cost_badge_color,
                signature=s.signature,
            )
            for s in slots
        ]

    return CardFrameObservation(frame=frame, slots=tuple(slots), speed=speed)
