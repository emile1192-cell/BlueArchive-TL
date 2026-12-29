"""指定範囲の全フレームを元寸法のRGB PNGとして保存する。"""
import csv
import logging
from pathlib import Path
from .cache import valid_cache, staging_folder, finish_cache, sha256_file
from .frame_index import read_index
from .video import iter_frames

def extract_frames(path: Path, job: Path, index_path: Path, source_hash: str,
                   stream: int, compression: int, start=0, end=None, force=False) -> Path:
    stamps = list(read_index(index_path))
    total = len(stamps)
    end = total - 1 if end is None else end
    if not 0 <= start <= end < total:
        raise ValueError(f"フレーム範囲は0～{total-1}。start <= end が必要です")
    final = job / "frames" / f"{start:09d}-{end:09d}"
    identity = {"stage": "png", "source_sha256": source_hash, "stream": stream,
                "index_sha256": sha256_file(index_path), "start": start,
                "end": end, "compression": compression}
    if not force and valid_cache(final, identity):
        logging.info("画像キャッシュ再利用: %s", final)
        return final
    # 範囲外も先頭からデコードして表示順を維持。途中のシーク誤差を避ける。
    with staging_folder(final) as temp:
        exported = 0
        names = ["images.csv"]
        with (temp / "images.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame_number", "filename"])
            for stamp, frame in iter_frames(path, stream):
                n = stamp.number
                if n >= total or stamp != stamps[n]:
                    raise ValueError(f"再デコードのPTS/連番不一致: {n}")
                if n >= start:
                    name = f"frame_{n:09d}.png"
                    frame.to_image().save(temp / name, format="PNG", compress_level=compression)
                    w.writerow([n, name])
                    names.append(name)
                    exported += 1
                    if exported % 500 == 0:
                        logging.info("画像保存: %d/%d", exported, end-start+1)
                if n == end and end < total-1:
                    break
        if exported != end-start+1:
            raise ValueError("画像枚数が時刻インデックスと一致しません")
        if sha256_file(path) != source_hash:
            raise ValueError("画像保存中に元動画が変更されました")
        finish_cache(temp, identity, names)
    logging.info("画像保存完了: %d枚", exported)
    return final
