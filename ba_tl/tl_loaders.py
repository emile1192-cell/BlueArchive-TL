"""TL出力で参照する各種ローカル JSON（生徒ラベル・対象・開始スキル・ボスHP・グロッキー・略称）の読み込み。"""
import json
import re
from pathlib import Path
from typing import Optional

_PAREN_RE = re.compile(r"^(.+?)[（(]([^）)]+)[）)]$")
_STATE_RE = re.compile(r"\[[^\]]+\]$")


def strip_student_state(name: str) -> str:
    """末尾の状態サフィックス（例: 臨戦リオ[C] -> 臨戦リオ）を除去する。"""
    s = (name or "").strip()
    while True:
        nxt = _STATE_RE.sub("", s).strip()
        if nxt == s:
            return s
        s = nxt


def student_name_aliases(name: str) -> list[str]:
    """生徒名から表記揺れ候補（全角/半角カッコ、衣装前置形式）を重複なく返す。"""
    raw = (name or "").strip()
    if not raw:
        return []
    out: list[str] = []
    for cand in (raw, strip_student_state(raw)):
        if cand and cand not in out:
            out.append(cand)
        m = _PAREN_RE.match(cand)
        if m:
            base, costume = m.group(1).strip(), m.group(2).strip()
            for alt in (f"{base}（{costume}）", f"{base}({costume})", f"{costume}{base}"):
                if alt not in out:
                    out.append(alt)
    return out


def resolve_student_spec(student_specs: dict[str, dict], name: str) -> Optional[dict]:
    """表記揺れ・状態付き名（例: 水着ホシノ / ホシノ(水着) / 臨戦リオ[C] / 略称）から生徒仕様を引く。"""
    if not student_specs or not name:
        return None
    for cand in student_name_aliases(name):
        if cand in student_specs:
            return student_specs[cand]
    # 略称一致フォールバック
    base = strip_student_state(name)
    for spec in student_specs.values():
        if spec.get("short_name") and spec["short_name"] == base:
            return spec
    return None


def load_event_labels(cards_db_json: Optional[Path]) -> dict[str, str]:
    """cards_b{N}.json（label設定済み）から event_id -> 生徒名 の対応表を返す。"""
    if not cards_db_json or not cards_db_json.exists():
        return {}
    data = json.loads(cards_db_json.read_text(encoding="utf-8-sig"))
    mapping: dict[str, str] = {}
    for entry in data.get("cards", []):
        label = (entry.get("label") or "").strip()
        if not label:
            continue
        for ev_id in entry.get("members", []):
            mapping[ev_id] = label
    return mapping


def load_targets_map(targets_json: Optional[Path]) -> dict[str, str]:
    """targets.json から event_id / 'f<frame>' -> 対象表示名 の対応表を返す。"""
    if not targets_json or not targets_json.exists():
        return {}
    data = json.loads(targets_json.read_text(encoding="utf-8-sig"))
    raw = data.get("targets", data) if isinstance(data, dict) else {}
    out: dict[str, str] = {}
    for k, v in raw.items():
        if isinstance(v, str) and v.strip():
            out[str(k)] = v.strip()
        elif isinstance(v, dict):
            t = str(v.get("target") or "").strip()
            part = str(v.get("part") or "").strip()
            if t and part:
                out[str(k)] = f"{t}:{part}"
            elif t:
                out[str(k)] = t
    return out


def load_boss_hp(boss_hp_json: Optional[Path]) -> dict[int, dict]:
    """boss_hp.json から battle_id -> {start_hp, end_hp, max_hp, note} を返す。"""
    if not boss_hp_json or not boss_hp_json.exists():
        return {}
    data = json.loads(boss_hp_json.read_text(encoding="utf-8-sig"))
    raw = data.get("battles", data) if isinstance(data, dict) else {}
    out: dict[int, dict] = {}
    for k, v in raw.items():
        if isinstance(v, dict):
            try:
                out[int(k)] = v
            except ValueError:
                pass
    return out


def load_groggy_events(groggy_json: Optional[Path]) -> dict[int, list[dict]]:
    """groggy.json から battle_id -> [{"frame": int, "timer_text": str, ...}] を返す。"""
    if not groggy_json or not groggy_json.exists():
        return {}
    data = json.loads(groggy_json.read_text(encoding="utf-8-sig"))
    raw = data.get("battles", data) if isinstance(data, dict) else {}
    out: dict[int, list[dict]] = {}
    for k, v in raw.items():
        try:
            bid = int(k)
        except ValueError:
            continue
        if isinstance(v, dict) and isinstance(v.get("events"), list):
            out[bid] = sorted(v["events"], key=lambda e: int(e.get("frame", 0)))
        elif isinstance(v, list):
            out[bid] = sorted(v, key=lambda e: int(e.get("frame", 0)))
    return out


def load_opening_skills(opening_json: Optional[Path]) -> list[str]:
    """opening_bN.json から開始スキル名リストを返す（未確定は '?'）。"""
    if not opening_json or not opening_json.exists():
        return []
    data = json.loads(opening_json.read_text(encoding="utf-8-sig"))
    out: list[str] = []
    for entry in data.get("opening_skills", []):
        lbl = (entry.get("label") or "").strip()
        out.append(lbl if lbl else "?")
    return out


def load_label_overrides(overrides_json: Optional[Path]) -> dict[str, str]:
    """label_overrides.json から event_id / 'f<frame>' -> 生徒名 の上書き表を返す。"""
    if not overrides_json or not overrides_json.exists():
        return {}
    data = json.loads(overrides_json.read_text(encoding="utf-8-sig"))
    raw = data.get("labels", data) if isinstance(data, dict) else {}
    return {str(k): str(v).strip() for k, v in raw.items() if isinstance(v, str) and v.strip()}


def load_student_specs(students_json: Optional[Path]) -> dict[str, dict]:
    """ローカルの students.json から 生徒名 -> 仕様dict を返す（SchaleDB形式 / 最小形式 / 略称辞書両対応）。"""
    if not students_json or not students_json.exists():
        return {}
    data = json.loads(students_json.read_text(encoding="utf-8-sig"))
    specs: dict[str, dict] = {}
    items = data.get("students", []) if isinstance(data, dict) else data
    if isinstance(data, dict) and not items and all(isinstance(v, dict) for v in data.values()):
        items = list(data.values())
    for item in items:
        if not isinstance(item, dict):
            continue
        name = (item.get("name") or item.get("Name") or "").strip()
        if not name:
            continue
        role_raw = (item.get("role") or item.get("SquadType") or "").lower()
        if role_raw == "main":
            role = "striker"
        elif role_raw == "support":
            role = "special"
        else:
            role = role_raw
        ex_cost = item.get("ex_cost")
        if ex_cost is None and isinstance(item.get("Skills"), dict):
            ex_skill = item["Skills"].get("Ex") or {}
            costs = ex_skill.get("Cost")
            if isinstance(costs, list) and costs:
                ex_cost = costs[-1]
        spec = {
            "id": item.get("Id") if item.get("Id") is not None else item.get("id"),
            "name": name,
            "short_name": (item.get("short_name") or "").strip(),
            "role": role,
            "ex_cost": ex_cost,
            "target_kind": item.get("target_kind", "unknown"),
            "special_type": item.get("special_type", "normal"),
        }
        aliases = student_name_aliases(name)
        if name in specs:
            existing = specs[name]
            variants = existing.setdefault("variants", [dict(existing)])
            if not any(v.get("id") == spec["id"] and v.get("ex_cost") == spec["ex_cost"] for v in variants):
                variants.append(spec)
        else:
            for key in aliases:
                specs.setdefault(key, spec)
    if isinstance(data, dict) and isinstance(data.get("short_names"), dict):
        for full_name, short_name in data["short_names"].items():
            fn = str(full_name).strip()
            sn = str(short_name).strip()
            if not fn or not sn:
                continue
            existing = resolve_student_spec(specs, fn)
            if existing is not None:
                existing["short_name"] = sn
                for key in student_name_aliases(fn):
                    specs.setdefault(key, existing)
            else:
                new_spec = {
                    "id": None,
                    "name": fn,
                    "short_name": sn,
                    "role": "",
                    "ex_cost": None,
                    "target_kind": "unknown",
                    "special_type": "normal",
                }
                for key in student_name_aliases(fn):
                    specs.setdefault(key, new_spec)
    return specs


def load_boss_presets(bosses_json: Optional[Path] = None) -> list[dict]:
    """全ボスプリセット辞書（database/bosses.json）を読み込む。"""
    p = bosses_json or (Path(__file__).resolve().parents[1] / "database" / "bosses.json")
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8-sig"))
    items = data.get("bosses", []) if isinstance(data, dict) else data
    return [b for b in items if isinstance(b, dict) and b.get("name")]


def find_boss_preset(
    name_or_text: str,
    bosses: Optional[list[dict]] = None,
) -> Optional[dict]:
    """ボス名または動画ファイル名から該当ボスプリセットを返す（見つからなければ None）。"""
    text = (name_or_text or "").strip()
    if not text:
        return None
    catalog = bosses if bosses is not None else load_boss_presets()
    low = text.lower()
    # 1) 完全一致（name / id / alias）
    for b in catalog:
        if text == b.get("name") or low == str(b.get("id", "")).lower():
            return b
        for al in b.get("aliases", []):
            if low == str(al).lower():
                return b
    # 2) 部分一致（動画ファイル名からの自動判定・長いエイリアス優先）
    hits: list[tuple[int, dict]] = []
    for b in catalog:
        for al in [b.get("name", "")] + list(b.get("aliases", [])):
            al_s = str(al).strip()
            if al_s and al_s.lower() in low:
                hits.append((len(al_s), b))
    if not hits:
        return None
    hits.sort(key=lambda x: x[0], reverse=True)
    return hits[0][1]


def build_short_name_map(student_specs: dict[str, dict]) -> dict[str, str]:
    return {
        name: str(spec["short_name"]).strip()
        for name, spec in student_specs.items()
        if str(spec.get("short_name") or "").strip()
    }


def apply_short_name(text: str, short_map: dict[str, str]) -> str:
    """生徒名・状態付き名（例: トキ[アビ・エシュフ]）・対象名を略称へ変換する。"""
    if not text or not short_map:
        return text
    if text in short_map:
        return short_map[text]
    if "[" in text and text.endswith("]"):
        base, suffix = text.split("[", 1)
        for cand in student_name_aliases(base):
            if cand in short_map:
                return f"{short_map[cand]}[{suffix}"
    for cand in student_name_aliases(text):
        if cand in short_map:
            return short_map[cand]
    out = text
    for full_name in sorted(short_map, key=len, reverse=True):
        if full_name in out:
            out = out.replace(full_name, short_map[full_name])
    return out
