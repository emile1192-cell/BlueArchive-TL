"""録画ウィンドウの数pxズレ・投稿者ごとの枠ズレを自動追従する ROI 再ロック機構。

通常時はオーバーヘッド 0。時計の連続未読が続いた場合のみ、粗探索→1px微調整で
最もスコアの高いオフセット (dx, dy) を検出し、ロックを更新する。
"""
from typing import Optional


def find_timer_shift(
    rgb,
    profile,
    timer_reader,
    *,
    max_shift: int = 16,
    coarse_step: int = 2,
) -> Optional[tuple[int, int, float]]:
    """±max_shift の範囲で戦闘時計が閾値以上で読める最適オフセット (dx, dy, score) を返す。"""
    w, h = profile.size
    tx, ty, tX, tY = profile.boxes["timer"]
    ix, iy, iX, iY = profile.boxes["icon"]

    def _eval(dx: int, dy: int) -> tuple[bool, float]:
        if (
            tx + dx < 0 or tX + dx > w or ty + dy < 0 or tY + dy > h
            or ix + dx < 0 or iX + dx > w or iy + dy < 0 or iY + dy > h
        ):
            return False, -1.0
        crops = {
            "timer": rgb[ty + dy : tY + dy, tx + dx : tX + dx],
            "icon": rgb[iy + dy : iY + dy, ix + dx : iX + dx],
        }
        ms, sc, _ = timer_reader.read(crops)
        return (ms is not None), float(sc)

    best_valid_sc = -1.0
    best_valid_xy: Optional[tuple[int, int]] = None
    best_raw_sc = -1.0
    best_raw_xy: Optional[tuple[int, int]] = None

    # 1) 粗探索（step=2）: 有効読取が無くても最高生スコア近傍を微調整候補に残す
    for dy in range(-max_shift, max_shift + 1, coarse_step):
        for dx in range(-max_shift, max_shift + 1, coarse_step):
            ok, sc = _eval(dx, dy)
            if ok and sc > best_valid_sc:
                best_valid_sc = sc
                best_valid_xy = (dx, dy)
            if sc > best_raw_sc:
                best_raw_sc = sc
                best_raw_xy = (dx, dy)

    seed = best_valid_xy if best_valid_xy is not None else (best_raw_xy if best_raw_sc >= 0.35 else None)
    if seed is None:
        return None

    # 2) ベスト周辺を 1px 単位で微調整（最終採用は有効読取のみ）
    bx, by = seed
    for dy in range(by - coarse_step, by + coarse_step + 1):
        for dx in range(bx - coarse_step, bx + coarse_step + 1):
            ok, sc = _eval(dx, dy)
            if ok and sc > best_valid_sc:
                best_valid_sc = sc
                best_valid_xy = (dx, dy)

    if best_valid_xy is None:
        return None
    return best_valid_xy[0], best_valid_xy[1], best_valid_sc


def find_cost_shift(
    rgb,
    profile,
    cost_reader,
    *,
    base_dx: int = 0,
    base_dy: int = 0,
    radius: int = 8,
    coarse_step: int = 1,
) -> Optional[tuple[int, int, float]]:
    """(base_dx, base_dy) の周辺 ±radius でコスト数字が最も高スコアで読める (dx, dy, score) を返す。"""
    w, h = profile.size
    cx, cy, cX, cY = profile.boxes["cost"]
    best_sc = -1.0
    best_xy: Optional[tuple[int, int]] = None

    step = max(1, coarse_step if radius > 10 else 1)
    for dy in range(base_dy - radius, base_dy + radius + 1, step):
        for dx in range(base_dx - radius, base_dx + radius + 1, step):
            if cx + dx < 0 or cX + dx > w or cy + dy < 0 or cY + dy > h:
                continue
            val, sc = cost_reader.read({"cost": rgb[cy + dy : cY + dy, cx + dx : cX + dx]})
            if val is not None and float(sc) > best_sc:
                best_sc = float(sc)
                best_xy = (dx, dy)

    if best_xy is not None and step > 1:
        bx, by = best_xy
        for dy in range(by - step, by + step + 1):
            for dx in range(bx - step, bx + step + 1):
                if cx + dx < 0 or cX + dx > w or cy + dy < 0 or cY + dy > h:
                    continue
                val, sc = cost_reader.read({"cost": rgb[cy + dy : cY + dy, cx + dx : cX + dx]})
                if val is not None and float(sc) > best_sc:
                    best_sc = float(sc)
                    best_xy = (dx, dy)

    if best_xy is None:
        return None
    return best_xy[0], best_xy[1], best_sc


class ShiftTracker:
    """連続未読時に時計およびコストの自動再ロックを行うステートフル追跡器。"""

    def __init__(
        self,
        max_shift: int = 16,
        trigger_unread_streak: int = 45,
        retry_interval: int = 90,
        cost_radius: int = 8,
        cost_trigger_streak: int = 30,
    ):
        self.max_shift = max_shift
        self.trigger_unread_streak = trigger_unread_streak
        self.retry_interval = retry_interval
        self.cost_radius = cost_radius
        self.cost_trigger_streak = cost_trigger_streak
        self.dx: int = 0
        self.dy: int = 0
        self.cost_dx: int = 0
        self.cost_dy: int = 0
        self.unread_streak: int = 0
        self.cost_unread_streak: int = 0
        self.last_search_frame: int = -10**9
        self.last_cost_search_frame: int = -10**9
        self.relock_history: list[dict] = []

    @property
    def box_shifts(self) -> Optional[dict[str, tuple[int, int]]]:
        if (self.cost_dx, self.cost_dy) == (self.dx, self.dy):
            return None
        shifts = {"cost": (self.cost_dx, self.cost_dy)}
        # iPad下部セーフエリア等でコストが上下に大きくズレた場合、下端のゲージ・AUTOも追従させる
        if abs(self.cost_dy - self.dy) >= 10:
            shifts["gauge"] = (self.cost_dx, self.cost_dy)
            shifts["auto"] = (self.dx, self.cost_dy)
        return shifts

    def maybe_relock(
        self,
        frame_num: int,
        rgb,
        profile,
        timer_reader,
        obs_timer_ms,
        cost_reader=None,
        obs_cost=None,
    ) -> bool:
        """時計が連続未読なら全体再ロック、時計読取中にコストが連続未読ならコスト個別再ロックを行う。"""
        changed = False

        if obs_timer_ms is not None:
            self.unread_streak = 0
        else:
            self.unread_streak += 1
            if (
                self.unread_streak >= self.trigger_unread_streak
                and (frame_num - self.last_search_frame) >= self.retry_interval
            ):
                self.last_search_frame = frame_num
                found = find_timer_shift(rgb, profile, timer_reader, max_shift=self.max_shift)
                if found is not None:
                    ndx, ndy, sc = found
                    if (ndx, ndy) != (self.dx, self.dy):
                        self.dx, self.dy = ndx, ndy
                        self.cost_dx, self.cost_dy = ndx, ndy
                        self.unread_streak = 0
                        self.cost_unread_streak = 0
                        entry = {"frame": frame_num, "target": "timer", "dx": ndx, "dy": ndy, "score": round(sc, 4)}
                        # 時計再ロック直後にコストも周辺探索して微差（拡大率差・iPad下部セーフエリア等）を吸収
                        if cost_reader is not None:
                            cf = find_cost_shift(
                                rgb, profile, cost_reader, base_dx=ndx, base_dy=ndy, radius=self.cost_radius
                            )
                            if cf is None:
                                cf = find_cost_shift(
                                    rgb, profile, cost_reader, base_dx=ndx, base_dy=ndy, radius=32, coarse_step=2
                                )
                            if cf is not None:
                                self.cost_dx, self.cost_dy, csc = cf
                                entry["cost_dx"] = self.cost_dx
                                entry["cost_dy"] = self.cost_dy
                                entry["cost_score"] = round(csc, 4)
                        self.relock_history.append(entry)
                        return True

        # 時計は読めているがコストだけ連続未読の場合（解像度・拡大率差への追従）
        if cost_reader is not None and obs_timer_ms is not None:
            if obs_cost is not None:
                self.cost_unread_streak = 0
            else:
                self.cost_unread_streak += 1
                if (
                    self.cost_unread_streak >= self.cost_trigger_streak
                    and (frame_num - self.last_cost_search_frame) >= self.retry_interval
                ):
                    self.last_cost_search_frame = frame_num
                    cf = find_cost_shift(
                        rgb, profile, cost_reader, base_dx=self.dx, base_dy=self.dy, radius=self.cost_radius
                    )
                    if cf is None:
                        cf = find_cost_shift(
                            rgb, profile, cost_reader, base_dx=self.dx, base_dy=self.dy, radius=32, coarse_step=2
                        )
                    if cf is not None:
                        cdx, cdy, csc = cf
                        if (cdx, cdy) != (self.cost_dx, self.cost_dy):
                            self.cost_dx, self.cost_dy = cdx, cdy
                            self.cost_unread_streak = 0
                            self.relock_history.append(
                                {
                                    "frame": frame_num,
                                    "target": "cost",
                                    "dx": cdx,
                                    "dy": cdy,
                                    "score": round(csc, 4),
                                }
                            )
                            changed = True

        return changed
