"""設定の読み込みと検証。相対パスは設定ファイル基準。"""
import json
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Config:
    work_dir: Path
    video_stream: int = 0
    png_compression: int = 6

def load_config(path: Path) -> Config:
    path = path.resolve()
    obj = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(obj, dict):
        raise ValueError("設定はJSONオブジェクトにしてください")
    unknown = set(obj) - {"work_dir", "video_stream", "png_compression"}
    if unknown:
        raise ValueError(f"不明な設定項目: {sorted(unknown)}")
    stream = obj.get("video_stream", 0)
    level = obj.get("png_compression", 6)
    work = obj.get("work_dir", "work")
    if type(stream) is not int or stream < 0:
        raise ValueError("video_stream は0以上の整数")
    if type(level) is not int or not 0 <= level <= 9:
        raise ValueError("png_compression は0～9の整数")
    if not isinstance(work, str) or not work.strip():
        raise ValueError("work_dir は空でないパス")
    return Config((path.parent / work).resolve(), stream, level)
