"""各段階を結ぶ。認識機能は将来ここに追加する。"""
from pathlib import Path
import logging
from .cache import sha256_file, cache_key
from .video import inspect_video
from .frame_index import build_index
from .frame_cache import extract_frames
from .config import Config

def run_stage(command: str, path: Path, cfg: Config, *, start=0, end=None,
              force=False, index_only=False, profile=None):
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ValueError("動画ファイルを指定してください")
    info = inspect_video(path, cfg.video_stream)
    if command == "inspect":
        return info
    source_hash = sha256_file(path)
    job = cfg.work_dir / cache_key(source_hash, info, cfg.png_compression)
    logging.info("動画: %s / SHA256: %s", path, source_hash)
    index = build_index(path, job, source_hash, info, force=force)
    if command == "index" or (command == "all" and index_only):
        return index
    if command == "recognize":
        from .recognition.run import recognition, DEFAULT_PROFILE
        from .recognition.viewport import auto_select_profiles
        if profile is None:
            try:
                profile, _, _ = auto_select_profiles(path, DEFAULT_PROFILE.parent)
            except Exception:
                profile = DEFAULT_PROFILE
        return recognition(path,job,index,source_hash,cfg.video_stream,profile,start,end,force)
    return extract_frames(path, job, index, source_hash, cfg.video_stream,
                          cfg.png_compression, start, end, force=force)
