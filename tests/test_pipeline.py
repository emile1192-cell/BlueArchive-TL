from fractions import Fraction
import csv
import json
from PIL import Image
import pytest
from ba_tl.config import Config
from ba_tl.pipeline import run_stage
from ba_tl.frame_index import read_index
from ba_tl.video import iter_frames
from ba_tl.cli import main

def test_vfr_all_frames(tmp_path, make_video):
    pts = [0, 40, 100, 140, 250]
    source = make_video(pts)
    cfg = Config(tmp_path / "work")
    result = run_stage("all", source, cfg)
    index = result.parents[1] / "index" / "frames.csv"
    times = list(read_index(index))
    assert [s.media_time for s in times] == [Fraction(t,1000) for t in pts]
    assert [s.number for s in times] == list(range(len(pts)))
    images = sorted(result.glob("*.png"))
    assert len(images) == len(pts)
    for i, (_, frame) in enumerate(iter_frames(source, 0)):
        with Image.open(images[i]) as png:
            assert png.size == (64,48)
            assert png.tobytes() == frame.to_image().tobytes()

def test_cache_hit_and_corruption_repair(tmp_path, make_video):
    src = make_video([0,40,80])
    cfg = Config(tmp_path / "work")
    p = run_stage("frames", src, cfg, start=1, end=2)
    img = p / "frame_000000001.png"
    old = img.read_bytes()
    mtime = img.stat().st_mtime_ns
    assert run_stage("frames", src, cfg, start=1, end=2) == p
    assert img.stat().st_mtime_ns == mtime
    img.write_bytes(b"broken")
    run_stage("frames", src, cfg, start=1, end=2)
    assert img.read_bytes() == old

def test_source_content_changes_key(tmp_path, make_video):
    source = make_video([0,40])
    cfg = Config(tmp_path / "work")
    a = run_stage("index", source, cfg)
    make_video([0,40,80])
    b = run_stage("index", source, cfg)
    assert a != b and a.is_file() and b.is_file()

def test_index_only_and_bounds(tmp_path, make_video):
    src = make_video([0,40])
    cfg = Config(tmp_path / "work")
    index = run_stage("all", src, cfg, index_only=True)
    assert index.is_file()
    assert not list(cfg.work_dir.rglob("*.png"))
    with pytest.raises(ValueError, match="フレーム範囲"):
        run_stage("frames", src, cfg, end=2)

def test_cli(tmp_path, make_video, capsys):
    src = make_video([0,40])
    config = tmp_path / "config.json"
    config.write_text('{"work_dir":"work"}')
    assert main(["--config", str(config), "inspect", str(src)]) == 0
    assert json.loads(capsys.readouterr().out)["width"] == 64
    assert main(["--config", str(config), "index", str(src)]) == 0
    assert (tmp_path / "work" / "logs").is_dir()
    assert main(["--config", str(config), "inspect", str(tmp_path / "missing.mp4")]) == 1
