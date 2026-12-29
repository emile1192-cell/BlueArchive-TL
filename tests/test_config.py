import json
import pytest
from ba_tl.config import load_config

def test_relative_path(tmp_path):
    f = tmp_path / "config.json"
    f.write_text('{"work_dir":"別 フォルダ","video_stream":1}', encoding="utf-8")
    c = load_config(f)
    assert c.work_dir == tmp_path / "別 フォルダ"
    assert c.video_stream == 1

@pytest.mark.parametrize("obj", [{"bad":1}, {"video_stream":True}, {"video_stream":-1},
                                 {"png_compression":10}, {"work_dir":""}, []])
def test_invalid(tmp_path, obj):
    f = tmp_path / "config.json"
    f.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        load_config(f)
