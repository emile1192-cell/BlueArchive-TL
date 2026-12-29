"""全フレームのカード状態追跡（選択・入れ替わり・コスト丸色変化・倍速変化）。

一律デバウンスで短い操作を消さない。暗転・ポーズ中の観測落ちはreview_reasonで区別する。
"""
from dataclasses import dataclass
from typing import Optional
import numpy as np
from .cards import CardFrameObservation, signature_similarity


@dataclass(frozen=True)
class CardEvent:
    observation_kind: str
    slot_id: Optional[int]
    frame_first: int
    frame_last: int
    value_before: str
    value_after: str
    similarity: Optional[float]
    review_reason: str


@dataclass
class _SlotState:
    selected: bool = False
    selected_start: Optional[int] = None
    selected_ended_before_pause: bool = False
    ref_sig: Optional[np.ndarray] = None
    ref_frame: Optional[int] = None
    pending_sig: Optional[np.ndarray] = None
    pending_first: Optional[int] = None
    pending_count: int = 0
    badge_color: str = "unknown"
    pending_badge: str = "unknown"
    pending_badge_count: int = 0
    saw_unknown_since_ref: bool = False


class CardTracker:
    def __init__(
        self,
        similarity_same: float = 0.88,
        stable_frames_confirm: int = 2,
        badge_stable_frames: int = 3,
    ):
        self.similarity_same = similarity_same
        self.stable_frames_confirm = stable_frames_confirm
        self.badge_stable_frames = badge_stable_frames
        self._slots: dict[int, _SlotState] = {}
        self._speed: str = "unknown"
        self.events: list[CardEvent] = []

    def update(self, obs: CardFrameObservation, pause_visible: bool = False) -> None:
        if obs.speed != "unknown" and obs.speed != self._speed:
            if self._speed != "unknown":
                self.events.append(
                    CardEvent(
                        observation_kind="speed_changed",
                        slot_id=None,
                        frame_first=obs.frame,
                        frame_last=obs.frame,
                        value_before=self._speed,
                        value_after=obs.speed,
                        similarity=None,
                        review_reason="after_pause" if pause_visible else "",
                    )
                )
            self._speed = obs.speed

        for s in obs.slots:
            st = self._slots.setdefault(s.slot_id, _SlotState())

            if pause_visible or s.state == "unknown":
                st.saw_unknown_since_ref = True
                if pause_visible and st.selected:
                    st.selected_ended_before_pause = True
                continue

            # 選択状態（「キャンセル」赤帯）の開始・終了
            if s.selected and not st.selected:
                reason = "continuation_after_pause" if st.selected_ended_before_pause else ""
                st.selected = True
                st.selected_start = obs.frame
                st.selected_ended_before_pause = False
                self.events.append(
                    CardEvent(
                        observation_kind="slot_selected_start",
                        slot_id=s.slot_id,
                        frame_first=obs.frame,
                        frame_last=obs.frame,
                        value_before="unselected",
                        value_after="selected",
                        similarity=None,
                        review_reason=reason,
                    )
                )
            elif not s.selected and st.selected:
                st.selected = False
                st.selected_ended_before_pause = st.saw_unknown_since_ref
                self.events.append(
                    CardEvent(
                        observation_kind="slot_selected_end",
                        slot_id=s.slot_id,
                        frame_first=st.selected_start if st.selected_start is not None else obs.frame,
                        frame_last=obs.frame,
                        value_before="selected",
                        value_after="unselected",
                        similarity=None,
                        review_reason="",
                    )
                )
                st.selected_start = None
            elif not s.selected and st.selected_ended_before_pause and not st.saw_unknown_since_ref:
                # ポーズ復帰後に未選択が観測されたら継続候補フラグを解除
                st.selected_ended_before_pause = False

            # コスト丸の色変化（黒=通常 <-> 青=軽減）を連続フレームで確定しチラつきを抑える
            if s.cost_badge_color != "unknown":
                if s.cost_badge_color == st.badge_color:
                    st.pending_badge = "unknown"
                    st.pending_badge_count = 0
                else:
                    if s.cost_badge_color == st.pending_badge:
                        st.pending_badge_count += 1
                    else:
                        st.pending_badge = s.cost_badge_color
                        st.pending_badge_count = 1
                    if st.pending_badge_count >= self.badge_stable_frames or st.badge_color == "unknown":
                        if st.badge_color != "unknown":
                            self.events.append(
                                CardEvent(
                                    observation_kind="cost_badge_color_changed",
                                    slot_id=s.slot_id,
                                    frame_first=obs.frame,
                                    frame_last=obs.frame,
                                    value_before=st.badge_color,
                                    value_after=s.cost_badge_color,
                                    similarity=None,
                                    review_reason="after_unknown" if st.saw_unknown_since_ref else "",
                                )
                            )
                        st.badge_color = s.cost_badge_color
                        st.pending_badge = "unknown"
                        st.pending_badge_count = 0

            # 選択中はカードが上にズレるため、絵柄入れ替わり判定の基準更新を保留
            if s.selected:
                continue

            if st.ref_sig is None:
                st.ref_sig = s.signature
                st.ref_frame = obs.frame
                st.saw_unknown_since_ref = False
                continue

            sim = signature_similarity(st.ref_sig, s.signature)
            if sim >= self.similarity_same:
                # 同一カード
                st.pending_sig = None
                st.pending_first = None
                st.pending_count = 0
                st.ref_frame = obs.frame
                st.saw_unknown_since_ref = False
            else:
                if st.pending_sig is None:
                    st.pending_sig = s.signature
                    st.pending_first = obs.frame
                    st.pending_count = 1
                else:
                    psim = signature_similarity(st.pending_sig, s.signature)
                    if psim >= self.similarity_same:
                        st.pending_count += 1
                    else:
                        st.pending_sig = s.signature
                        st.pending_first = obs.frame
                        st.pending_count = 1

                if st.pending_count >= self.stable_frames_confirm:
                    reasons = []
                    if st.saw_unknown_since_ref:
                        reasons.append("after_pause_or_unknown")
                    self.events.append(
                        CardEvent(
                            observation_kind="slot_card_changed",
                            slot_id=s.slot_id,
                            frame_first=st.pending_first if st.pending_first is not None else obs.frame,
                            frame_last=obs.frame,
                            value_before=f"ref_f{st.ref_frame}",
                            value_after=f"new_f{obs.frame}",
                            similarity=round(sim, 4),
                            review_reason=",".join(reasons),
                        )
                    )
                    st.ref_sig = st.pending_sig
                    st.ref_frame = obs.frame
                    st.pending_sig = None
                    st.pending_first = None
                    st.pending_count = 0
                    st.saw_unknown_since_ref = False
