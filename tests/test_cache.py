import pytest
from ba_tl.cache import sha256_file, finish_cache, valid_cache, staging_folder

def test_content_and_manifest(tmp_path):
    d = tmp_path / "cache"
    with staging_folder(d) as tmp:
        (tmp / "a").write_bytes(b"abc")
        finish_cache(tmp, {"source":"1"}, ["a"])
    assert valid_cache(d, {"source":"1"})
    assert not valid_cache(d, {"source":"2"})
    (d / "a").write_bytes(b"bad")
    assert not valid_cache(d, {"source":"1"})

def test_failed_rebuild_keeps_original(tmp_path):
    d = tmp_path / "cache"
    d.mkdir()
    (d / "a").write_text("original")
    with pytest.raises(RuntimeError):
        with staging_folder(d) as temp:
            (temp / "a").write_text("new")
            raise RuntimeError("abort")
    assert (d / "a").read_text() == "original"
    assert not list(tmp_path.glob(".building-*"))
