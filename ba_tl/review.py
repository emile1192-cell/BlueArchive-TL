"""Tie exports to one successful run. Never select caches by timestamp."""
import json
from pathlib import Path
from collections import Counter
from .cache import sha256_file, valid_cache


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def begin(detail, rec, db, stem):
    identity = read(rec / "manifest.json")["identity"]
    digest = identity["source_sha256"]
    marker = db / (stem + "_source.sha256")
    if marker.exists() and marker.read_text().strip() != digest:
        raise ValueError("同名の別動画です。動画名を変更してください。")
    marker.write_text(digest, encoding="ascii")
    path = detail / "analysis.json"
    path.write_text("{}", encoding="utf-8")
    return path, digest


def complete(path, digest, rec, battles):
    data = dict(source=digest, job=rec.parent.parent.name, run=rec.name,
                battles=[b for b, _ in battles],
                csv={p.name: sha256_file(p) for _, p in battles})
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temp.replace(path)


def lookup(video, detail, work):
    try:
        data = read(detail / "analysis.json")
        rec = (work / data["job"] / "recognition" / data["run"]).resolve()
        if rec.parents[2] != work.resolve():
            return None, []
        identity = read(rec / "manifest.json")["identity"]
        if data["source"] != identity["source_sha256"] or sha256_file(video) != data["source"]:
            return None, []
        if not valid_cache(rec, identity):
            return None, []
        for b in data["battles"]:
            p = detail / f"{video.stem}_b{b}_ex_candidates.csv"
            if sha256_file(p) != data["csv"][p.name]:
                return None, []
        return rec / "ui.csv", data["battles"]
    except (IndexError, KeyError, TypeError, ValueError, OSError):
        return None, []


def restore(path, old):
    """Only exact, unique image signatures. Keep previous labels for manual review."""
    if not old:
        return 0
    data = read(path)
    def key(row):
        return (tuple(row.get("sig_size", [])), tuple(row.get("signature", [])))
    counts = Counter(map(key, old))
    new = Counter(map(key, data["cards"]))
    labels = {key(r): r["label"] for r in old if r.get("label")}
    total = 0
    for row in data["cards"]:
        k = key(row)
        if any(k[1]) and counts[k] == new[k] == 1 and k in labels:
            row["label"] = labels[k]
            total += 1
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return total
