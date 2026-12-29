"""ボスHPバー直下のグロッキーゲージを監視し、グロッキー突入タイミングを自動検出する。

- 100%ローカルPython・全ボス共通。
- UIプロファイルの timer ROI 位置からグロッキーゲージ領域を自動算出するため、
  上下余白あり/なし・720p/1440p/iPad/スマホ横長すべてにそのまま対応する。
- 左端から連続して伸びる黄色〜オレンジの充填率を測り、背景の爆発や白ダイアログを除外する。
"""
import argparse
import csv
import json
from pathlib import Path
from typing import Optional
import av
import numpy as np

from .ex_candidates import load_ui_rows
from .frame_batch import get_video_fps, run_frame_callbacks
from .profile import load_profile
from .viewport import STANDARD_SIZE, crop_boss_hp_normalized, get_viewport_spec, normalize_frame

# full_1920x1080.json (timer=[1639, 35, 1799, 69]) 基準のグロッキーゲージ座標（実測 y=90..93）
BASE_TIMER_XY = (1639, 35)
BASE_GROGGY_BOX = (635, 90, 1365, 94)


def groggy_box_for_profile(ui_profile_path: Optional[Path] = None) -> tuple[int, int, int, int]:
    """UIプロファイルの timer 位置から、そのプロファイルに対応するグロッキーゲージ座標を返す。"""
    if ui_profile_path is None:
        return BASE_GROGGY_BOX
    prof = load_profile(ui_profile_path)
    tx, ty = prof.boxes["timer"][:2]
    dx = tx - BASE_TIMER_XY[0]
    dy = ty - BASE_TIMER_XY[1]
    x0, y0, x1, y1 = BASE_GROGGY_BOX
    w, h = prof.size
    return (
        max(0, min(w - 1, x0 + dx)),
        max(0, min(h - 1, y0 + dy)),
        max(1, min(w, x1 + dx)),
        max(1, min(h, y1 + dy)),
    )


def measure_groggy_fill(
    rgb: np.ndarray,
    bar_box: tuple[int, int, int, int] = BASE_GROGGY_BOX,
    *,
    max_gap_px: int = 10,
    active_bbox: Optional[tuple[int, int, int, int]] = None,
) -> Optional[float]:
    """1フレームのグロッキーゲージ充填率 (0.0〜1.0) を返す。白ダイアログ/爆発遮蔽時は None。"""
    # スマホ横長でも上部中央が途切れないよう crop_boss_hp_normalized と同じ中央基準で切り出す
    im = crop_boss_hp_normalized(rgb, bar_box, target_size=STANDARD_SIZE, active_bbox=active_bbox)
    roi = np.asarray(im, dtype=np.int16)
    if roi.size == 0:
        return None

    r, g, b = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    # 白ダイアログ・スキル説明バナー・PAUSE画面・白飛びフラッシュの遮蔽を除外
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    white_frac = float(((r > 195) & (g > 195) & (b > 195) & (sat < 45)).mean())
    if white_frac > 0.35:
        return None

    # 黄色〜オレンジのグロッキーゲージ画素
    yellow = (r > 180) & (g > 135) & (b < 105) & ((r - b) > 80)
    col_has_yellow = yellow.any(axis=0)
    width = int(col_has_yellow.shape[0])
    if width <= 0:
        return None

    # ゲージは左端から右へ伸びるため、左端20px以内に黄色が無ければ未充填(0.0)
    lead_window = min(20, width)
    if not col_has_yellow[:lead_window].any():
        return 0.0

    # 左端の最初の黄色列から、max_gap_px 以下の隙間を許容して連続長を計測
    start_x = int(np.argmax(col_has_yellow[:lead_window]))
    gap = 0
    last_y_x = start_x
    for x in range(start_x, width):
        if col_has_yellow[x]:
            last_y_x = x
            gap = 0
        else:
            gap += 1
            if gap > max_gap_px:
                break

    fill = (last_y_x + 1) / float(width)
    return max(0.0, min(1.0, fill))


def _median_smooth(values: list[float], radius: int = 1) -> list[float]:
    n = len(values)
    out: list[float] = []
    for i in range(n):
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        out.append(float(np.median(values[lo:hi])))
    return out


def detect_groggy_events(
    samples: list[dict],
    *,
    high_threshold: float = 0.80,
    low_threshold: float = 0.20,
    drop_window_frames: int = 360,
    cooldown_frames: int = 1500,
    min_low_samples: int = 3,
) -> list[dict]:
    """時系列サンプル [{"frame": int, "timer_text": str, "fill": float}, ...] からグロッキー突入を検出する。

    カットイン暗転による一瞬の 0.0 落ちを誤検出しないよう、min_low_samples 回連続で
    low_threshold 以下を維持した場合のみ本物のグロッキーリセットとして確定する。
    """
    valid = [s for s in samples if s.get("fill") is not None]
    if len(valid) < max(3, min_low_samples + 1):
        return []

    smooth = _median_smooth([float(s["fill"]) for s in valid], radius=1)
    events: list[dict] = []
    peak_fill = 0.0
    peak_frame = -10**9
    peak_timer = ""
    last_event_frame = -10**9
    low_streak = 0
    first_low_frame = -10**9
    first_low_timer = ""

    for idx, s in enumerate(valid):
        f = int(s["frame"])
        val = smooth[idx]
        if (f - last_event_frame) < cooldown_frames:
            low_streak = 0
            continue

        if val >= high_threshold:
            low_streak = 0
            if val >= peak_fill or (f - peak_frame) > drop_window_frames:
                peak_fill = val
                peak_frame = f
                peak_timer = s.get("timer_text") or ""
            else:
                peak_frame = f
                peak_timer = s.get("timer_text") or peak_timer
        elif peak_fill >= high_threshold:
            if (f - peak_frame) <= drop_window_frames and val <= low_threshold:
                if low_streak == 0:
                    first_low_frame = f
                    first_low_timer = s.get("timer_text") or ""
                low_streak += 1
                if low_streak >= min_low_samples:
                    events.append(
                        {
                            "frame": peak_frame,
                            "drop_frame": first_low_frame,
                            "timer_text": peak_timer or first_low_timer,
                            "peak_fill": round(peak_fill, 3),
                            "after_fill": round(val, 3),
                        }
                    )
                    last_event_frame = f
                    peak_fill = 0.0
                    peak_frame = -10**9
                    peak_timer = ""
                    low_streak = 0
            elif (f - peak_frame) > drop_window_frames:
                peak_fill = 0.0
                peak_frame = -10**9
                peak_timer = ""
                low_streak = 0
            else:
                low_streak = 0

    return events


def resolve_groggy_step(video_path: Path, step: Optional[int] = None) -> int:
    """FPSに応じて約0.33秒間隔（30fps=10f / 60fps=20f）のサンプリング間隔を返す。"""
    if step is not None and step > 0:
        return int(step)
    fps = get_video_fps(video_path, default=30.0)
    return max(1, int(round(fps / 3.0)))


class GroggyCollector:
    """1パス走査と単独実行の両方で使えるグロッキーゲージ収集器。"""

    def __init__(
        self,
        video_path: Path,
        segments_csv: Path,
        ui_csv: Path,
        out_json: Path,
        *,
        ui_profile_path: Optional[Path] = None,
        step: Optional[int] = None,
    ) -> None:
        self.video_path = video_path
        self.out_json = out_json
        self.step = resolve_groggy_step(video_path, step)
        with segments_csv.open("r", encoding="utf-8-sig", newline="") as f:
            segments = list(csv.DictReader(f))
        self.ui_rows = load_ui_rows(ui_csv)
        self.bar_box = groggy_box_for_profile(ui_profile_path)
        self.vp = get_viewport_spec(video_path)

        self.ranges: list[tuple[int, int, int]] = []
        self.needed: dict[int, int] = {}
        for seg in segments:
            bid = int(seg["battle"])
            s_f = int(seg["start_frame"])
            e_f = int(seg["end_frame"])
            self.ranges.append((bid, s_f, e_f))
            for fi in range(s_f, e_f + 1, self.step):
                row = self.ui_rows.get(fi, {})
                try:
                    p_score = float(row.get("pause_score") or 0.0)
                except (TypeError, ValueError):
                    p_score = 0.0
                if row.get("pause") == "visible" or p_score >= 0.65 or not row.get("timer_text"):
                    continue
                self.needed[fi] = bid

        self.needed_frames: set[int] = set(self.needed.keys())
        self.samples_by_battle: dict[int, list[dict]] = {bid: [] for bid, _, _ in self.ranges}

    def on_frame(self, i: int, raw_rgb: np.ndarray) -> None:
        bid = self.needed.get(i)
        if bid is None:
            return
        fill = measure_groggy_fill(raw_rgb, self.bar_box, active_bbox=self.vp["active_bbox"])
        if fill is not None:
            self.samples_by_battle[bid].append(
                {
                    "frame": i,
                    "timer_text": self.ui_rows.get(i, {}).get("timer_text", ""),
                    "fill": fill,
                }
            )

    def finalize(self) -> dict:
        result_battles: dict[str, dict] = {}
        for bid, s_f, e_f in self.ranges:
            samps = self.samples_by_battle.get(bid, [])
            evs = detect_groggy_events(samps)
            max_fill = max((s["fill"] for s in samps), default=0.0)
            result_battles[str(bid)] = {
                "start_frame": s_f,
                "end_frame": e_f,
                "samples": len(samps),
                "max_fill": round(max_fill, 3),
                "events": evs,
            }

        payload = {
            "video": self.video_path.name,
            "groggy_bar": list(self.bar_box),
            "step": self.step,
            "battles": result_battles,
        }
        self.out_json.parent.mkdir(parents=True, exist_ok=True)
        self.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return payload


def detect_groggy_for_video(
    video_path: Path,
    segments_csv: Path,
    ui_csv: Path,
    out_json: Path,
    *,
    ui_profile_path: Optional[Path] = None,
    step: Optional[int] = None,
) -> dict:
    """動画全体から各戦闘候補のグロッキー突入イベントを検出して JSON に保存する。"""
    collector = GroggyCollector(
        video_path,
        segments_csv,
        ui_csv,
        out_json,
        ui_profile_path=ui_profile_path,
        step=step,
    )
    run_frame_callbacks(video_path, {fi: [collector.on_frame] for fi in collector.needed_frames})
    return collector.finalize()


def main() -> None:
    ap = argparse.ArgumentParser(description="ボスHPバー直下のグロッキーゲージからグロッキー突入時刻を自動検出")
    ap.add_argument("video", type=Path)
    ap.add_argument("--segments-csv", type=Path, required=True)
    ap.add_argument("--ui-csv", type=Path, required=True)
    ap.add_argument("--ui-profile", type=Path, default=None)
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = detect_groggy_for_video(
        args.video,
        args.segments_csv,
        args.ui_csv,
        args.out,
        ui_profile_path=args.ui_profile,
        step=args.step,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
