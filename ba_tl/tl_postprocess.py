"""TL出力層のイベント後処理（時計近接参照・小数コスト算出・分裂統合・AUTO/即判定・コスト急減救出・キャンセル除去）。

生観測CSVは一切変更せず、出力直前の純粋な後処理ロジックだけをここに集約する。
"""
from typing import Optional


def estimate_fps_scale(ui_rows: dict[int, dict]) -> float:
    """ui.csv の経過秒から動画FPSを推定し、30fps基準のフレーム窓倍率を返す（30fps以下は1.0固定）。"""
    if len(ui_rows) < 2:
        return 1.0
    keys = list(ui_rows.keys())
    step = max(1, len(keys) // 32)
    pts: list[tuple[int, float]] = []
    for k in keys[::step]:
        row = ui_rows[k]
        try:
            num = int(row.get("elapsed_num", ""))
            den = int(row.get("elapsed_den", ""))
        except (TypeError, ValueError):
            continue
        if den > 0:
            pts.append((int(k), num / den))
    if len(pts) < 2:
        return 1.0
    pts.sort(key=lambda x: x[0])
    rates: list[float] = []
    for i in range(len(pts) - 1):
        df = pts[i + 1][0] - pts[i][0]
        dt = pts[i + 1][1] - pts[i][1]
        if df > 0 and dt > 1e-6:
            r = df / dt
            if 10.0 <= r <= 240.0:
                rates.append(r)
    if not rates:
        return 1.0
    rates.sort()
    fps = rates[len(rates) // 2]
    if fps < 36.0:
        return 1.0
    return min(2.5, fps / 30.0)


def scale_frames(frames: int, fps_scale: float) -> int:
    """30fps基準のフレーム窓幅を実FPS倍率へスケーリングする（0以下はそのまま）。"""
    if frames <= 0 or fps_scale <= 1.0:
        return frames
    return max(1, int(round(frames * fps_scale)))


def _extract_valid_cost_drops(
    ui_rows: dict[int, dict],
    start_frame: int,
    end_frame: int,
    *,
    spike_window: int = 15,
    rebound_window: int = 2,
) -> list[tuple[int, int, int, int]]:
    """指定区間の実コスト減少を返す。1フレーム誤読の上向きスパイク(+3→即落)と下向き誤読(>=2落→即戻)を除外。

    戻り値: [(drop_frame, prev_frame, prev_cost, cur_cost), ...]
    """
    seq: list[tuple[int, int]] = []
    for f in range(max(0, start_frame), end_frame + 1):
        row = ui_rows.get(f)
        if not row or row.get("pause") == "visible":
            continue
        c_str = row.get("cost", "")
        if c_str == "":
            continue
        try:
            seq.append((f, int(c_str)))
        except ValueError:
            continue

    if len(seq) < 2:
        return []

    drops: list[tuple[int, int, int, int]] = []
    prev_distinct_f: Optional[int] = None
    prev_distinct_c: Optional[int] = None
    for i in range(1, len(seq)):
        prev_f, prev_c = seq[i - 1]
        cur_f, cur_c = seq[i]
        if cur_c < prev_c:
            # 1) 上向きスパイク誤読（直前に+3以上急増→直後に落ちる）を除外
            is_up_spike = (
                prev_distinct_c is not None
                and prev_distinct_f is not None
                and (prev_c - prev_distinct_c) >= 3
                and (prev_f - prev_distinct_f) <= spike_window
            )
            # 2) 下向き単発誤読（>=2急落した直後にrebound_window内で元の値以上に戻る）を除外
            is_down_glitch = False
            if (prev_c - cur_c) >= 2 and rebound_window > 0:
                for j in range(i + 1, len(seq)):
                    nf, nc = seq[j]
                    if (nf - cur_f) > rebound_window:
                        break
                    if nc >= prev_c:
                        is_down_glitch = True
                        break
            if not is_up_spike and not is_down_glitch:
                drops.append((cur_f, prev_f, prev_c, cur_c))
        if cur_c != prev_c:
            prev_distinct_f, prev_distinct_c = prev_f, prev_c
    return drops


def lookup_nearby_timer(ui_rows: dict[int, dict], frame: int, max_offset: int) -> tuple[str, bool]:
    """frame 自体で時計が未読のとき、max_offset 以内の直近実観測時計を返す（補間はしない）。"""
    exact = ui_rows.get(frame, {}).get("timer_text", "")
    if exact:
        return exact, False
    if max_offset <= 0:
        return "", False
    for d in range(1, max_offset + 1):
        for cand in (frame - d, frame + d):
            t = ui_rows.get(cand, {}).get("timer_text", "")
            if t:
                return t, True
    return "", False


def calibrate_cost_gauge(ui_rows: dict[int, dict]) -> tuple[float, float]:
    """ui.csv の全戦闘フレームから gauge_blue_fraction = slope * (cost + 0.5) + intercept を自動推定する。"""
    by_cost: dict[int, list[float]] = {}
    for row in ui_rows.values():
        if row.get("pause") == "visible":
            continue
        c_str = row.get("cost", "")
        g_str = row.get("gauge_blue_fraction", "")
        if c_str == "" or g_str == "":
            continue
        try:
            c = int(c_str)
            g = float(g_str)
        except ValueError:
            continue
        if 0 <= c <= 9 and 0.0 <= g <= 1.0:
            by_cost.setdefault(c, []).append(g)

    xs: list[float] = []
    ys: list[float] = []
    for c, vals in sorted(by_cost.items()):
        if len(vals) >= 10:
            vals_sorted = sorted(vals)
            med = vals_sorted[len(vals_sorted) // 2]
            xs.append(c + 0.5)
            ys.append(med)

    if len(xs) >= 3:
        n = float(len(xs))
        mx = sum(xs) / n
        my = sum(ys) / n
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = sum((x - mx) ** 2 for x in xs)
        if den > 1e-6:
            slope = num / den
            intercept = my - slope * mx
            if 0.04 <= slope <= 0.14:
                return slope, intercept

    return 0.090, 0.0


def format_decimal_cost(
    cost_str: Optional[str],
    ui_rows: dict[int, dict],
    ref_frame: int,
    slope: float,
    intercept: float,
) -> Optional[str]:
    """整数コストと gauge_blue_fraction から小数点第1位コスト（例: '9.9'）を返す。遮蔽時は整数維持。"""
    if cost_str is None or cost_str == "":
        return cost_str
    try:
        c = int(cost_str)
    except ValueError:
        return cost_str
    if c < 0:
        return str(c)
    if c >= 10:
        return f"{c}.0"

    g_str = ui_rows.get(ref_frame, {}).get("gauge_blue_fraction", "")
    if g_str == "":
        return str(c)
    try:
        g = float(g_str)
    except ValueError:
        return str(c)

    if slope <= 1e-6:
        return str(c)
    est = (g - intercept) / slope
    frac = est - c
    if frac < -0.25 or frac > 1.25:
        return str(c)
    tenths = max(0, min(9, int(round(frac * 10))))
    return f"{c}.{tenths}"


def lookup_cost_before_with_frame(
    ui_rows: dict[int, dict], frame: int, offset: int = 8, drop_window: int = 18
) -> tuple[Optional[str], int]:
    """選択開始直前の実観測所持コストとその参照フレームを返す。"""
    if drop_window > 0:
        seq: list[tuple[int, int]] = []
        start_f = max(0, frame - drop_window)
        for f in range(start_f, frame + 1):
            val = ui_rows.get(f, {}).get("cost", "")
            if val != "":
                try:
                    seq.append((f, int(val)))
                except ValueError:
                    pass
        for i in range(len(seq) - 1, 0, -1):
            prev_f, prev_c = seq[i - 1]
            cur_c = seq[i][1]
            if prev_c > cur_c:
                return str(prev_c), prev_f

    target = max(0, frame - offset)
    for d in (0, 1, -1, 2, -2, 3, -3, 4, -4):
        val = ui_rows.get(target + d, {}).get("cost", "")
        if val != "":
            return val, target + d
    return None, frame


def lookup_cost_before(ui_rows: dict[int, dict], frame: int, offset: int = 8, drop_window: int = 18) -> Optional[str]:
    """選択開始直前の実観測所持コストを返す。"""
    val, _ = lookup_cost_before_with_frame(ui_rows, frame, offset=offset, drop_window=drop_window)
    return val


def merge_split_selections(
    events: list[dict],
    event_labels: dict[str, str],
    ui_rows: dict[int, dict],
    cost_pre_offset: int,
    merge_gap_frames: int = 90,
    label_overrides: Optional[dict[str, str]] = None,
    timer_search_frames: int = 0,
) -> list[dict]:
    """演出・一時認識落ちで分裂した同一選択を生CSVに触れず出力層だけで安全に統合する。"""
    label_overrides = label_overrides or {}

    def _resolve_label(ev: dict, frame: int) -> str:
        ev_id = ev.get("event_id", "")
        return label_overrides.get(ev_id) or label_overrides.get(f"f{frame}") or event_labels.get(ev_id, "")

    def _resolve_timer(ev: dict, frame: int) -> tuple[str, bool]:
        t = ev.get("timer_text") or ""
        if t:
            return t, False
        return lookup_nearby_timer(ui_rows, frame, timer_search_frames)

    if merge_gap_frames <= 0:
        out_list = []
        for ev in events:
            fi = int(ev["frame_first"])
            t_text, t_near = _resolve_timer(ev, fi)
            out_list.append(
                {
                    "ev": ev,
                    "student": _resolve_label(ev, fi),
                    "frames": [fi],
                    "timer_text": t_text,
                    "timer_nearby": t_near,
                    "pre_cost": lookup_cost_before(ui_rows, fi, offset=cost_pre_offset),
                    "now_cost": ev.get("cost_before") or ui_rows.get(fi, {}).get("cost") or "",
                    "review": ev.get("review_reason", ""),
                }
            )
        return out_list

    groups: list[dict] = []
    for ev in events:
        frame = int(ev["frame_first"])
        student = _resolve_label(ev, frame)
        slot_id = ev.get("slot_id", "?")
        pre_cost = lookup_cost_before(ui_rows, frame, offset=cost_pre_offset)
        now_cost = ev.get("cost_before") or ui_rows.get(frame, {}).get("cost") or ""
        t_text, t_near = _resolve_timer(ev, frame)

        if groups:
            prev = groups[-1]
            prev_frame = prev["frames"][-1]
            same_slot = slot_id == prev["ev"].get("slot_id", "?")
            same_student = bool(student) and student == prev["student"]
            close = (frame - prev_frame) <= merge_gap_frames
            same_cost = False
            if pre_cost is not None and prev["pre_cost"] is not None:
                same_cost = pre_cost == prev["pre_cost"]
            elif now_cost != "" and prev["now_cost"] != "":
                same_cost = now_cost == prev["now_cost"]

            if (same_slot and same_student and close and same_cost
                    and not has_cost_drop_around(ui_rows, prev_frame, frame, before_pad=0, after_pad=0)):
                prev["frames"].append(frame)
                if (not prev["timer_text"] or prev["timer_nearby"]) and t_text and not t_near:
                    prev["timer_text"] = t_text
                    prev["timer_nearby"] = False
                elif not prev["timer_text"] and t_text:
                    prev["timer_text"] = t_text
                    prev["timer_nearby"] = t_near
                continue

        groups.append(
            {
                "ev": ev,
                "student": student,
                "frames": [frame],
                "timer_text": t_text,
                "timer_nearby": t_near,
                "pre_cost": pre_cost,
                "now_cost": now_cost,
                "review": ev.get("review_reason", ""),
            }
        )
    return groups


def lookup_auto_state(ui_rows: dict[int, dict], frame: int) -> str:
    """指定フレーム付近の観測 AUTO 状態（on / off / unknown）を返す。"""
    for d in (0, -1, 1, -2, 2, -4, 4):
        val = ui_rows.get(frame + d, {}).get("auto", "")
        if val in ("on", "off"):
            return val
    return "unknown"


def collect_auto_transitions(
    ui_rows: dict[int, dict],
    start_frame: int,
    end_frame: int,
    stable_frames: int = 3,
) -> list[dict]:
    """指定区間内の AUTO ON/OFF 変化を ui.csv から抽出する（3フレーム連続確定でチラつき抑止）。"""
    transitions: list[dict] = []
    cur = "unknown"
    pending = "unknown"
    pending_count = 0
    pending_frame = start_frame
    for f in range(start_frame, end_frame + 1):
        row = ui_rows.get(f)
        if not row:
            continue
        a = row.get("auto", "unknown")
        if a not in ("on", "off"):
            continue
        if cur == "unknown":
            cur = a
            transitions.append({"frame": f, "state": a, "timer_text": row.get("timer_text") or ""})
            continue
        if a == cur:
            pending = "unknown"
            pending_count = 0
            continue
        if a == pending:
            pending_count += 1
        else:
            pending = a
            pending_count = 1
            pending_frame = f
        if pending_count >= stable_frames:
            cur = a
            t_row = ui_rows.get(pending_frame, {})
            transitions.append(
                {"frame": pending_frame, "state": a, "timer_text": t_row.get("timer_text") or ""}
            )
            pending = "unknown"
            pending_count = 0
    return transitions


def parse_timer_ms(timer_text: str) -> Optional[int]:
    """MM:SS.mmm を整数ミリ秒に変換。未読なら None。"""
    if not timer_text or ":" not in timer_text:
        return None
    try:
        mm, rest = timer_text.split(":", 1)
        ss, ms = rest.split(".", 1)
        return (int(mm) * 60 + int(ss)) * 1000 + int(ms)
    except ValueError:
        return None


def is_immediate_after(prev_g: Optional[dict], cur_g: dict, soku_ms: int = 1500, soku_frames: int = 60) -> bool:
    """直前のスキル選択からゲーム時計で soku_ms 以内（時計未読時はフレーム差 soku_frames 以内）か判定。"""
    if prev_g is None or soku_ms <= 0:
        return False
    prev_ms = parse_timer_ms(prev_g.get("timer_text", ""))
    cur_ms = parse_timer_ms(cur_g.get("timer_text", ""))
    if prev_ms is not None and cur_ms is not None:
        diff = prev_ms - cur_ms
        return 0 <= diff <= soku_ms
    if "anchor_frame" in cur_g or "anchor_frame" in prev_g:
        # An unread game clock cannot establish 1.5s during pauses or speed changes.
        return False
    return 0 <= (cur_g["frames"][0] - prev_g["frames"][-1]) <= soku_frames


def _changed_slots_around(
    card_changes: Optional[list[dict]],
    drop_frame: int,
    *,
    window_before: int = 10,
    window_after: int = 45,
    max_sim: float = 0.35,
) -> set[str]:
    """コスト急減周辺で強いカード入替が観測された全スロット集合を返す。"""
    if not card_changes:
        return set()
    slots: set[str] = set()
    for r in card_changes:
        try:
            f = int(r["frame_first"])
            sim_raw = r.get("similarity")
            if sim_raw in (None, ""):
                sim_raw = r.get("art_similarity")
            sim = float(sim_raw) if sim_raw not in (None, "") else 1.0
        except (KeyError, ValueError, TypeError):
            continue
        if drop_frame - window_before <= f <= drop_frame + window_after and sim < max_sim:
            s = str(r.get("slot_id") or "").strip()
            if s:
                slots.add(s)
    return slots


def _has_gauge_drop(ui_rows: dict[int, dict], prev_f: int, cur_f: int, min_drop: float = 0.04) -> bool:
    """ゲージ青色率の実測減少があれば True を返す（1コスト減少の誤読切り分け用）。"""
    try:
        g0 = float(ui_rows.get(prev_f, {}).get("gauge_blue_fraction", ""))
        g1 = float(ui_rows.get(cur_f, {}).get("gauge_blue_fraction", ""))
    except (TypeError, ValueError):
        return False
    return (g0 - g1) >= min_drop


def detect_missed_cost_drops(
    ui_rows: dict[int, dict],
    battle_id: int,
    sel_ranges: list[tuple[int, int]],
    match_window_frames: int = 120,
    after_window_frames: int = 36,
    min_drop: int = 2,
    cooldown_frames: int = 8,
    sel_slots: Optional[list[str]] = None,
    card_changes: Optional[list[dict]] = None,
    fps_scale: Optional[float] = None,
) -> list[dict]:
    """選択区間と 1 対 1 で対応付かないコスト急減（即(裏)連打・ポーズ裏発動・開幕AUTO・1コスト裏発動等）を返す。"""
    battle_frames = [
        int(f) for f, r in ui_rows.items() if str(r.get("battle", "")) == str(battle_id)
    ]
    if not battle_frames:
        return []
    scale = estimate_fps_scale(ui_rows) if fps_scale is None else fps_scale
    s_f, e_f = min(battle_frames), max(battle_frames)
    s_match_win = match_window_frames
    s_after_win = after_window_frames
    s_cooldown = cooldown_frames
    s_spike_win = scale_frames(15, scale)
    s_rebound_win = scale_frames(2, scale)
    s_card_before = 10
    s_card_after = 45
    s_one_before = 3

    def _dist(f: int, r0: int, r1: int) -> int:
        if r0 <= f <= r1:
            return 0
        return min(abs(f - r0), abs(f - r1))

    # 全有効フレームのコスト列を取得（上向きスパイク・下向き単発誤読を除外）
    seq: list[tuple[int, int, dict]] = []
    for f in range(s_f, e_f + 1):
        row = ui_rows.get(f)
        if not row or row.get("pause") == "visible":
            continue
        c_str = row.get("cost", "")
        if c_str == "":
            continue
        try:
            seq.append((f, int(c_str), row))
        except ValueError:
            continue

    all_drops: list[dict] = []
    prev_cost: Optional[int] = None
    prev_cost_frame: int = -10**9
    last_drop_frame = -10**9
    for idx, (f, c, row) in enumerate(seq):
        if prev_cost is not None and (c - prev_cost) >= 3 and (f - prev_cost_frame) <= s_spike_win:
            continue
        diff = (prev_cost - c) if prev_cost is not None else 0
        is_auto_zero_drop = row.get("auto") == "on" and prev_cost is not None and prev_cost >= 1 and c == 0
        is_down_glitch = False
        if diff >= 2 and s_rebound_win > 0:
            for j in range(idx + 1, len(seq)):
                nf, nc, _ = seq[j]
                if (nf - f) > s_rebound_win:
                    break
                if nc >= prev_cost:
                    is_down_glitch = True
                    break

        is_verified_one_drop = False
        if diff == 1 and not is_auto_zero_drop and card_changes:
            # 1コスト軽減・高回復時の裏発動は「直後に強いカード入替＋(継続低下またはゲージ低下)」時のみ安全救出
            stays_down = (idx + 1 >= len(seq)) or (seq[idx + 1][1] <= c)
            if stays_down or _has_gauge_drop(ui_rows, prev_cost_frame, f):
                if _changed_slots_around(
                    card_changes,
                    f,
                    window_before=s_one_before,
                    window_after=s_card_after,
                ):
                    is_verified_one_drop = True

        if (
            prev_cost is not None
            and not is_down_glitch
            and (diff >= min_drop or is_auto_zero_drop or is_verified_one_drop)
        ):
            if (f - last_drop_frame) > s_cooldown:
                all_drops.append(
                    {
                        "frame": f,
                        "timer_text": row.get("timer_text") or "",
                        "cost_before": str(prev_cost),
                        "cost_after": str(c),
                    }
                )
                last_drop_frame = f
        prev_cost = c
        prev_cost_frame = f

    pairs: list[tuple[int, int, int]] = []
    max_after = min(s_match_win, s_after_win) if s_after_win > 0 else s_match_win
    for di, d in enumerate(all_drops):
        df = d["frame"]
        changed_slots = _changed_slots_around(
            card_changes, df, window_before=s_card_before, window_after=s_card_after
        )
        for si, (r0, r1) in enumerate(sel_ranges):
            if df > r1 and (df - r1) > max_after:
                continue
            if changed_slots and sel_slots and si < len(sel_slots):
                s_slot = str(sel_slots[si] or "").strip()
                if s_slot and s_slot != "?" and s_slot not in changed_slots:
                    continue
            dist = _dist(df, r0, r1)
            if dist <= s_match_win:
                pairs.append((dist, di, si))
    pairs.sort(key=lambda x: x[0])

    matched_drops: set[int] = set()
    matched_sels: set[int] = set()
    for _, di, si in pairs:
        if di not in matched_drops and si not in matched_sels:
            matched_drops.add(di)
            matched_sels.add(si)

    return [d for di, d in enumerate(all_drops) if di not in matched_drops]


def has_cost_drop_around(
    ui_rows: dict[int, dict],
    frame_first: int,
    frame_last: int,
    *,
    before_pad: int = 12,
    after_pad: int = 24,
    fps_scale: Optional[float] = None,
) -> bool:
    """選択区間 [frame_first, frame_last] の周辺で実際にコストが減少（消費）したか判定する（誤読スパイク除外）。"""
    scale = estimate_fps_scale(ui_rows) if fps_scale is None else fps_scale
    s_spike = scale_frames(15, scale)
    lo = max(0, frame_first - before_pad)
    hi = frame_last + after_pad
    valid_count = 0
    for f in range(lo, hi + 1):
        row = ui_rows.get(f)
        if not row or row.get("pause") == "visible":
            continue
        c_str = row.get("cost", "")
        if c_str != "":
            try:
                int(c_str)
                valid_count += 1
            except ValueError:
                continue
    if valid_count < 2:
        return True
    return bool(
        _extract_valid_cost_drops(
            ui_rows,
            lo,
            hi,
            spike_window=s_spike,
            rebound_window=0,
        )
    )


def filter_cancel_duplicates(
    groups: list[dict],
    end_by_start: dict[int, int],
    ui_rows: dict[int, dict],
    *,
    max_gap_frames: int = 300,
    fps_scale: Optional[float] = None,
) -> list[dict]:
    """同生徒が短間隔で連続し、1回目がコスト未消費（選択キャンセル）・2回目が本発動なら1回目を除外する。"""
    if len(groups) < 2:
        return groups
    scale = estimate_fps_scale(ui_rows) if fps_scale is None else fps_scale
    kept: list[dict] = []
    for i, g in enumerate(groups):
        if i + 1 < len(groups):
            nxt = groups[i + 1]
            same_student = bool(g["student"]) and g["student"] == nxt["student"]
            gap = nxt["frames"][0] - g["frames"][-1]
            if same_student and 0 <= gap <= max_gap_frames:
                g_end = max(end_by_start.get(f, f) for f in g["frames"])
                n_end = max(end_by_start.get(f, f) for f in nxt["frames"])
                after_pad_g = max(0, min(20, nxt["frames"][0] - g_end - 1))
                g_dropped = has_cost_drop_around(
                    ui_rows, g["frames"][0], g_end, before_pad=6, after_pad=after_pad_g, fps_scale=scale
                )
                n_dropped = has_cost_drop_around(
                    ui_rows, nxt["frames"][0], n_end, before_pad=6, after_pad=24, fps_scale=scale
                )
                if (not g_dropped) and n_dropped:
                    continue
        kept.append(g)
    return kept


def resolve_activation_frame(
    ui_rows: dict[int, dict],
    start_frame: int,
    end_frame: int,
    *,
    before_pad: int = 12,
    after_pad: int = 3,
    fps_scale: Optional[float] = None,
) -> tuple[int, Optional[int], Optional[int]]:
    """選択区間 [start_frame, end_frame + after_pad] 内で実際にコストが減少した発動瞬間フレームを返す。

    長押し時に直前スキルの残り減少へ誤吸着しないよう、区間内の複数減少からはリリース（end_frame）に
    最も近い減少を優先採用する。区間内に減少が無い場合のみ直前 before_pad 内（start_frame に最も近い減少）を遡る。
    戻り値: (activation_frame, pre_cost_frame, pre_cost_int)
    """
    scale = estimate_fps_scale(ui_rows) if fps_scale is None else fps_scale
    s_before = before_pad
    s_after = scale_frames(after_pad, scale)
    s_spike = scale_frames(15, scale)
    s_rebound = scale_frames(2, scale)

    primary = _extract_valid_cost_drops(
        ui_rows,
        start_frame,
        end_frame + s_after,
        spike_window=s_spike,
        rebound_window=s_rebound,
    )
    if primary:
        # リリース(end_frame)に最も近いコスト減少を採用（同距離なら end_frame 以前/後ろ寄りを優先）
        best = min(primary, key=lambda d: (abs(d[0] - end_frame), 0 if d[0] <= end_frame else 1, -d[0]))
        return best[0], best[1], best[2]

    if s_before > 0:
        pre_drops = _extract_valid_cost_drops(
            ui_rows,
            start_frame - s_before,
            start_frame,
            spike_window=s_spike,
            rebound_window=s_rebound,
        )
        if pre_drops:
            best_pre = pre_drops[-1]
            return best_pre[0], best_pre[1], best_pre[2]
    return end_frame, None, None
