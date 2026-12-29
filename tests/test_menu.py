"""対話式メニュー（menu.py）の探索ヘルパーテスト（rc2 analysis.json 紐付け対応）。"""
import json
from pathlib import Path
from ba_tl.cache import finish_cache, sha256_file
from ba_tl.menu import find_video_artifacts, list_input_videos, resolve_project_root
from ba_tl.review import complete


def test_list_input_videos_finds_nested_videos(tmp_path: Path):
    (tmp_path / "a.mp4").write_bytes(b"x")
    sub = tmp_path / "boss"
    sub.mkdir()
    (sub / "b.mkv").write_bytes(b"y")
    (sub / "readme.txt").write_text("ignore", encoding="utf-8")

    vids = list_input_videos(tmp_path)
    assert [v.name for v in vids] == ["a.mp4", "b.mkv"]


def _setup_valid_run(tmp_path: Path, stem: str, detail_dir: Path) -> tuple[Path, Path, Path]:
    vid = tmp_path / f"{stem}.mp4"
    vid.write_bytes(b"video-bytes-" + stem.encode("utf-8"))
    digest = sha256_file(vid)

    detail_dir.mkdir(parents=True, exist_ok=True)
    cand = detail_dir / f"{stem}_b1_ex_candidates.csv"
    cand.write_text("h\n", encoding="utf-8")

    work = tmp_path / "work"
    rec = work / "job1" / "recognition" / "k1"
    rec.mkdir(parents=True, exist_ok=True)
    ui_p = rec / "ui.csv"
    ui_p.write_text("frame\n", encoding="utf-8")
    finish_cache(rec, {"source_sha256": digest}, ["ui.csv"])
    complete(detail_dir / "analysis.json", digest, rec, [(1, cand)])
    return vid, ui_p, work


def test_find_video_artifacts_discovers_per_video_dir(tmp_path: Path):
    out_root = tmp_path / "output"
    vid, ui_p, work = _setup_valid_run(tmp_path, "boss_run", out_root / "boss_run" / "02_詳細版")

    db = tmp_path / "db"
    db.mkdir()
    (db / "boss_run_cards_b1.json").write_text("{}", encoding="utf-8")
    (db / "boss_run_groggy.json").write_text("{}", encoding="utf-8")
    (db / "students_short_names.json").write_text("{}", encoding="utf-8")

    art = find_video_artifacts(vid, out_root, db, work)
    assert len(art["battle_csvs"]) == 1
    assert 1 in art["cards_dbs"]
    assert art["groggy_json"] is not None
    assert art["short_names_json"] is not None
    assert art["ui_csv"] == ui_p


def test_find_video_artifacts_rejects_unverified_cache_without_analysis_json(tmp_path: Path):
    vid = tmp_path / "unverified.mp4"
    vid.write_bytes(b"v")
    out_root = tmp_path / "output"
    (out_root / "unverified" / "02_詳細版").mkdir(parents=True)
    (out_root / "unverified" / "02_詳細版" / "unverified_b1_ex_candidates.csv").write_text("h\n", encoding="utf-8")
    db = tmp_path / "db"
    db.mkdir()
    work = tmp_path / "work"
    work.mkdir()

    art = find_video_artifacts(vid, out_root, db, work)
    assert art["battle_csvs"] == []
    assert art["ui_csv"] is None


def test_resolve_project_root_supports_standalone_and_parent_layout(tmp_path: Path):
    # 1) Standalone GitHub clone: BlueArchive-TL/input exists, parent has no input
    repo = tmp_path / "BlueArchive-TL"
    (repo / "input").mkdir(parents=True)
    assert resolve_project_root(repo) == repo

    # 2) Parent workspace with video in ../input
    parent_in = tmp_path / "input"
    parent_in.mkdir()
    (parent_in / "sample.mp4").write_bytes(b"v")
    assert resolve_project_root(repo) == tmp_path
