"""内容ハッシュ単位のキャッシュ。生成途中を完成済みにしない。"""
import hashlib
import json
import logging
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def cache_key(source_hash: str, info: dict, compression: int) -> str:
    import PIL
    # 基盤キャッシュ互換性はリリース番号と分離する。
    __version__ = "0.1.0"
    data = {
        "schema": 1, "version": __version__, "source_sha256": source_hash,
        "stream": info["video_stream"], "pyav": info["pyav_version"],
        "ffmpeg": info["ffmpeg_libraries"], "pillow": PIL.__version__,
        "compression": compression,
    }
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

def valid_cache(folder: Path, identity: dict) -> bool:
    try:
        manifest = read_json(folder / "manifest.json")
        if manifest["identity"] != identity:
            return False
        files = manifest["files"]
        if not isinstance(files, dict) or not files:
            return False
        if any(Path(name).name != name or name in {".", ".."} for name in files):
            return False
        return all((folder / name).is_file() and sha256_file(folder / name) == digest for name, digest in files.items())
    except (OSError, ValueError, KeyError, TypeError):
        return False

@contextmanager
def staging_folder(final: Path):
    """同一ファイルシステム内の一時フォルダに生成してから公開。"""
    final.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".building-", dir=final.parent))
    try:
        yield temp
        if final.exists():
            quarantine = Path(tempfile.mkdtemp(prefix=".old-", dir=final.parent))
            quarantine.rmdir()
            final.rename(quarantine)
            try:
                temp.rename(final)
            except BaseException:
                quarantine.rename(final)
                raise
            # 以前のキャッシュは自動削除しない
            logging.info("以前のキャッシュを退避: %s", quarantine)
        else:
            temp.rename(final)
    finally:
        if temp.exists():
            shutil.rmtree(temp)

def finish_cache(folder: Path, identity: dict, filenames) -> None:
    write_json(folder / "manifest.json", {
        "identity": identity,
        "files": {name: sha256_file(folder / name) for name in filenames},
    })
