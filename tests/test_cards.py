from pathlib import Path
import numpy as np
from ba_tl.recognition.cards import (
    CardFrameObservation,
    SlotObservation,
    load_card_profile,
    read_cards_frame,
)
from ba_tl.recognition.card_tracker import CardTracker
from ba_tl.recognition.ex_candidates import build_ex_candidates

ROOT = Path(__file__).resolve().parent.parent


def _sig(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(16 * 12).astype(np.float32)
    v -= v.mean()
    return v / np.linalg.norm(v)


def _obs(frame: int, sigs: list[np.ndarray], selected: tuple = (False, False, False),
         badges: tuple = ("dark", "dark", "dark"), states: tuple = ("grey", "grey", "grey"),
         speed: str = "fast") -> CardFrameObservation:
    slots = []
    for i in range(3):
        slots.append(
            SlotObservation(
                slot_id=i,
                state="selected" if selected[i] else states[i],
                selected=selected[i],
                cancel_red_fraction=0.4 if selected[i] else 0.0,
                art_saturation=10.0,
                art_std=30.0,
                cost_badge_color=badges[i],
                signature=sigs[i],
            )
        )
    return CardFrameObservation(frame=frame, slots=tuple(slots), speed=speed)


def test_load_card_profile():
    p = load_card_profile(ROOT / "profiles" / "hodo_cards_1920x1080.json")
    assert p.size == (1920, 1080)
    assert len(p.slots) == 3


def test_blank_frame_is_unknown():
    p = load_card_profile(ROOT / "profiles" / "hodo_cards_1920x1080.json")
    rgb = np.zeros((1080, 1920, 3), dtype=np.uint8)
    obs = read_cards_frame(0, rgb, p)
    assert all(s.state == "unknown" for s in obs.slots)
    assert obs.speed == "unknown"


def test_cancel_red_marks_selected():
    from dataclasses import replace
    p = replace(load_card_profile(ROOT / "profiles" / "hodo_cards_1920x1080.json"), cancel_template=None)
    rgb = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # slot 0 の cancel 帯を赤背景＋白文字（「キャンセル」模擬）で塗る
    kx, ky, kX, kY = p.slots[0]["cancel"]
    rgb[ky:kY, kx:kX] = (220, 20, 20)
    mid_y = (ky + kY) // 2
    rgb[mid_y - 3 : mid_y + 3, kx + 20 : kX - 20] = (245, 245, 245)
    obs = read_cards_frame(10, rgb, p)
    assert obs.slots[0].selected is True
    assert obs.slots[1].selected is False
    assert obs.slots[2].selected is False


def test_tracker_ignores_selection_shift_and_tracks_events():
    s0, s1, s2 = _sig(1), _sig(2), _sig(3)
    s0_shift = _sig(99)
    tr = CardTracker(similarity_same=0.88, stable_frames_confirm=2)
    tr.update(_obs(1, [s0, s1, s2]))
    tr.update(_obs(2, [s0_shift, s1, s2], selected=(True, False, False)))
    tr.update(_obs(3, [s0_shift, s1, s2], selected=(True, False, False)))
    tr.update(_obs(4, [s0, s1, s2], selected=(False, False, False)))

    kinds = [e.observation_kind for e in tr.events]
    assert kinds == ["slot_selected_start", "slot_selected_end"]


def test_tracker_detects_card_change_and_pause_review():
    s0, s1, s2, s_new = _sig(10), _sig(11), _sig(12), _sig(13)
    tr = CardTracker(similarity_same=0.88, stable_frames_confirm=2)
    tr.update(_obs(1, [s0, s1, s2]))
    # 1フレームだけのノイズは無視
    tr.update(_obs(2, [s_new, s1, s2]))
    tr.update(_obs(3, [s0, s1, s2]))
    assert not tr.events

    # ポーズを挟んだカード入れ替わりには after_pause_or_unknown が付く
    tr.update(_obs(4, [s0, s1, s2]), pause_visible=True)
    tr.update(_obs(5, [s_new, s1, s2]))
    tr.update(_obs(6, [s_new, s1, s2]))
    assert len(tr.events) == 1
    ev = tr.events[0]
    assert ev.observation_kind == "slot_card_changed"
    assert ev.slot_id == 0
    assert ev.frame_first == 5
    assert ev.frame_last == 6
    assert "after_pause_or_unknown" in ev.review_reason


def test_ex_candidates_keep_unread_timer_none():
    s0, s1, s2, s_new = _sig(20), _sig(21), _sig(22), _sig(23)
    tr = CardTracker(similarity_same=0.88, stable_frames_confirm=2)
    tr.update(_obs(10, [s0, s1, s2]))
    tr.update(_obs(11, [s_new, s1, s2]))
    tr.update(_obs(12, [s_new, s1, s2]))
    ui_rows = {
        11: {"frame": "11", "elapsed_num": "11", "elapsed_den": "60", "timer_ms": "", "timer_text": "", "cost": "5"},
        12: {"frame": "12", "elapsed_num": "12", "elapsed_den": "60", "timer_ms": "", "timer_text": "", "cost": "2"},
    }
    recs = build_ex_candidates(tr.events, ui_rows, battle_candidate_id=1)
    assert len(recs) == 1
    assert recs[0]["observed_timer_ms"] is None
    assert recs[0]["cost_before"] == 5
    assert recs[0]["cost_after"] == 2
    assert recs[0]["cost_delta"] == -3
    assert "timer_unread" in recs[0]["review_reason"]


def test_flash_rejects_cancel_selection():
    p = load_card_profile(ROOT / "profiles" / "hodo_cards_1920x1080.json")
    rgb = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # cancel 帯は赤＋白文字だが、カード領域全体が赤爆発フラッシュしている
    kx, ky, kX, kY = p.slots[0]["cancel"]
    rgb[ky:kY, kx:kX] = (220, 20, 20)
    mid_y = (ky + kY) // 2
    rgb[mid_y - 3 : mid_y + 3, kx + 20 : kX - 20] = (245, 245, 245)
    ax, ay, aX, aY = p.slots[0]["art"]
    rgb[ay:aY, ax:aX] = (250, 40, 40)
    obs = read_cards_frame(20, rgb, p)
    assert obs.slots[0].selected is False


def test_pause_continuation_marks_review_reason():
    s0, s1, s2 = _sig(30), _sig(31), _sig(32)
    tr = CardTracker(similarity_same=0.88, stable_frames_confirm=2)
    tr.update(_obs(1, [s0, s1, s2], selected=(True, False, False)))
    tr.update(_obs(2, [s0, s1, s2]), pause_visible=True)
    # ポーズ中に一旦未選択になったあと、同じスロットが選択されたまま戻る
    tr.update(_obs(3, [s0, s1, s2], selected=(False, False, False)))
    tr.update(_obs(4, [s0, s1, s2], selected=(True, False, False)))
    starts = [e for e in tr.events if e.observation_kind == "slot_selected_start"]
    assert len(starts) == 2
    assert starts[1].review_reason == "continuation_after_pause"


def test_color_signature_separates_same_luminance_different_hue():
    """輝度が似ていても髪色・背景色（RGB）が異なるカードは別クラスタとして分離されること。"""
    from ba_tl.recognition.cards import _compute_signature
    from ba_tl.recognition.student_cards import _card_pair_similarity, _compute_color_signature, _mean_saturation

    # 同じ輝度勾配を持つ「赤系カード」と「青系カード」
    red_card = np.zeros((48, 64, 3), dtype=np.uint8)
    blue_card = np.zeros((48, 64, 3), dtype=np.uint8)
    red_card[:, :32] = (200, 50, 50)
    red_card[:, 32:] = (120, 40, 40)
    blue_card[:, :32] = (50, 50, 200)
    blue_card[:, 32:] = (40, 40, 120)

    g1, g2 = _compute_signature(red_card, (16, 12)), _compute_signature(blue_card, (16, 12))
    c1, c2 = _compute_color_signature(red_card, (16, 12)), _compute_color_signature(blue_card, (16, 12))
    s1, s2 = _mean_saturation(red_card), _mean_saturation(blue_card)
    sim, pen = _card_pair_similarity(g1, c1, s1, g2, c2, s2)
    assert pen == 0.0
    assert sim < 0.75


def test_pause_threshold_and_skip_during_pause_modal():
    """PAUSEモーダル表示中は選択・入れ替わりイベントを発生させず、プロファイル閾値が0.65であること。"""
    import json

    for prof_name in ("hodo_1920x1080.json", "full_1920x1080.json"):
        d = json.loads((ROOT / "profiles" / prof_name).read_text(encoding="utf-8-sig"))
        assert d["thresholds"]["pause"] <= 0.65

    s0, s1, s2 = _sig(40), _sig(41), _sig(42)
    tr = CardTracker(similarity_same=0.88, stable_frames_confirm=2)
    tr.update(_obs(1, [s0, s1, s2], selected=(True, False, False)), pause_visible=False)
    # ポーズ連打中に選択が明滅してもイベントが増えない
    for f in range(2, 10):
        tr.update(_obs(f, [s0, s1, s2], selected=(f % 2 == 0, False, False)), pause_visible=True)
    tr.update(_obs(10, [s0, s1, s2], selected=(True, False, False)), pause_visible=False)
    starts = [e for e in tr.events if e.observation_kind == "slot_selected_start"]
    assert len(starts) == 1


def test_clean_card_score_penalizes_emulator_blue_click_ripple():
    """エミュレータの青いクリック波紋が乗ったカードより波紋なしカードが高評価されること。"""
    from ba_tl.recognition.student_cards import _clean_card_score

    clean = np.full((80, 100, 3), (180, 140, 130), dtype=np.uint8)
    clean[:, :50] = (120, 90, 85)
    rippled = clean.copy()
    rippled[15:65, 25:75] = (75, 155, 245)  # 鮮やかな青クリック波紋
    assert _clean_card_score(clean) > _clean_card_score(rippled) + 50.0
