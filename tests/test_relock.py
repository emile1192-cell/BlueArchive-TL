"""ROI 自動再ロック（relock.py / Profile.crop_shifted）のユニットテスト。"""
from pathlib import Path
import numpy as np
import pytest

from ba_tl.recognition.profile import Profile
from ba_tl.recognition.relock import ShiftTracker, find_timer_shift


def _dummy_profile() -> Profile:
    return Profile(
        name="dummy_200x100",
        size=(200, 100),
        boxes={
            "timer": [40, 20, 80, 40],
            "icon": [20, 20, 36, 36],
            "cost": [150, 70, 190, 95],
        },
        cells=(),
        timer_y=(0, 10),
        cell_width=8,
        thresholds={},
        templates={},
        files=(Path("dummy.json"),),
    )


class _DummyTimerReader:
    """特定の位置にある白い矩形パターンだけを高スコアで読むダミー読取器。"""

    def __init__(self, target_timer: np.ndarray, target_icon: np.ndarray):
        self.target_timer = target_timer.astype(np.float32)
        self.target_icon = target_icon.astype(np.float32)
        self.calls = 0

    def read(self, crops):
        self.calls += 1
        t_diff = float(np.mean(np.abs(crops["timer"].astype(np.float32) - self.target_timer)))
        i_diff = float(np.mean(np.abs(crops["icon"].astype(np.float32) - self.target_icon)))
        score = max(0.0, 1.0 - (t_diff + i_diff) / 255.0)
        if score >= 0.85:
            return 180000, score, "03:00.000"
        return None, score, ""


def _make_shifted_frame(profile: Profile, dx: int, dy: int):
    rgb = np.zeros((100, 200, 3), dtype=np.uint8)
    # 実際のUI文字に近い、数px幅の白いブロックパターンを作成
    tx, ty, tX, tY = profile.boxes["timer"]
    ix, iy, iX, iY = profile.boxes["icon"]
    t_pat = np.zeros((tY - ty, tX - tx, 3), dtype=np.uint8)
    t_pat[4:16, 4:14] = 240
    t_pat[4:16, 22:34] = 220
    i_pat = np.zeros((iY - iy, iX - ix, 3), dtype=np.uint8)
    i_pat[3:13, 3:13] = 240
    rgb[ty + dy : tY + dy, tx + dx : tX + dx] = t_pat
    rgb[iy + dy : iY + dy, ix + dx : iX + dx] = i_pat
    return rgb, t_pat, i_pat


def test_crop_shifted_identity_and_clamping():
    profile = _dummy_profile()
    rgb = np.arange(100 * 200 * 3, dtype=np.uint8).reshape((100, 200, 3))

    base = profile.crop(rgb)
    zero = profile.crop_shifted(rgb, 0, 0)
    for k in base:
        assert np.array_equal(base[k], zero[k])

    shifted = profile.crop_shifted(rgb, 4, -4)
    assert np.array_equal(shifted["timer"], rgb[16:36, 44:84])

    # 画面端を超える大きなシフトでもクランプされてROIサイズを維持する
    clamped = profile.crop_shifted(rgb, 500, 500)
    assert clamped["cost"].shape == (25, 40, 3)
    assert np.array_equal(clamped["cost"], rgb[75:100, 160:200])


def test_find_timer_shift_detects_exact_offset():
    profile = _dummy_profile()
    rgb, t_pat, i_pat = _make_shifted_frame(profile, dx=5, dy=-3)
    reader = _DummyTimerReader(t_pat, i_pat)

    found = find_timer_shift(rgb, profile, reader, max_shift=12, coarse_step=2)
    assert found is not None
    dx, dy, sc = found
    assert (dx, dy) == (5, -3)
    assert sc >= 0.99


def test_shift_tracker_triggers_only_after_streak_and_respects_retry_interval():
    profile = _dummy_profile()
    rgb, t_pat, i_pat = _make_shifted_frame(profile, dx=4, dy=-4)
    blank = np.zeros_like(rgb)
    reader = _DummyTimerReader(t_pat, i_pat)
    tracker = ShiftTracker(max_shift=12, trigger_unread_streak=3, retry_interval=5)

    # 読めている間は探索しない
    assert tracker.maybe_relock(0, rgb, profile, reader, 180000) is False
    assert reader.calls == 0

    # 未読2フレームではまだ発火しない
    assert tracker.maybe_relock(1, blank, profile, reader, None) is False
    assert tracker.maybe_relock(2, blank, profile, reader, None) is False
    assert reader.calls == 0

    # 未読3フレーム目で探索発火（blankなので失敗）
    assert tracker.maybe_relock(3, blank, profile, reader, None) is False
    calls_after_first = reader.calls
    assert calls_after_first > 0

    # retry_interval=5 未満（f=4..7）は再探索しない
    for f in range(4, 8):
        assert tracker.maybe_relock(f, rgb, profile, reader, None) is False
    assert reader.calls == calls_after_first

    # f=8 で再探索し、dx=+4, dy=-4 をロックする
    assert tracker.maybe_relock(8, rgb, profile, reader, None) is True
    assert (tracker.dx, tracker.dy) == (4, -4)
    assert len(tracker.relock_history) == 1
    assert tracker.relock_history[0]["frame"] == 8
    assert tracker.relock_history[0]["dx"] == 4
    assert tracker.relock_history[0]["dy"] == -4


class _DummyCostReader:
    def __init__(self, target_cost: np.ndarray):
        self.target = target_cost.astype(np.float32)

    def read(self, crops):
        diff = float(np.mean(np.abs(crops["cost"].astype(np.float32) - self.target)))
        score = max(0.0, 1.0 - diff / 255.0)
        if score >= 0.90:
            return 5, score
        return None, score


def test_shift_tracker_independent_cost_relock():
    profile = _dummy_profile()
    rgb, t_pat, i_pat = _make_shifted_frame(profile, dx=4, dy=-4)
    # コストだけ (+2, -1) ズレている状態を再現
    cx, cy, cX, cY = profile.boxes["cost"]
    c_pat = np.zeros((cY - cy, cX - cx, 3), dtype=np.uint8)
    c_pat[5:20, 8:28] = 230
    rgb[cy - 1 : cY - 1, cx + 2 : cX + 2] = c_pat

    t_reader = _DummyTimerReader(t_pat, i_pat)
    c_reader = _DummyCostReader(c_pat)
    tracker = ShiftTracker(max_shift=12, trigger_unread_streak=2, retry_interval=5, cost_radius=6, cost_trigger_streak=2)

    assert tracker.maybe_relock(0, rgb, profile, t_reader, None, c_reader, None) is False
    assert tracker.maybe_relock(1, rgb, profile, t_reader, None, c_reader, None) is True
    assert (tracker.dx, tracker.dy) == (4, -4)
    assert (tracker.cost_dx, tracker.cost_dy) == (2, -1)
    assert tracker.box_shifts == {"cost": (2, -1)}

    crops = profile.crop_shifted(rgb, tracker.dx, tracker.dy, tracker.box_shifts)
    val, sc = c_reader.read(crops)
    assert val == 5 and sc >= 0.99

