"""全デコードフレームの時刻インデックスをCSVに保存。"""
import csv
import logging
from fractions import Fraction
from pathlib import Path
from .cache import valid_cache, staging_folder, finish_cache, sha256_file, write_json
from .timing import decimal_seconds, FrameTime
from .video import iter_frames

FIELDS = ["frame_number", "pts", "time_base_num", "time_base_den",
          "media_time_num", "media_time_den", "elapsed_num", "elapsed_den",
          "elapsed_seconds", "width", "height", "key_frame"]

def build_index(path: Path, job: Path, source_hash: str, info: dict, force=False) -> Path:
    final = job / "index"
    identity = {"stage": "index", "source_sha256": source_hash, "stream": info["video_stream"]}
    if not force and valid_cache(final, identity):
        logging.info("時刻インデックス再利用: %s", final)
        return final / "frames.csv"
    with staging_folder(final) as temp:
        first = previous = None
        count = duplicates = 0
        with (temp / "frames.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            for stamp, frame in iter_frames(path, info["video_stream"]):
                t = stamp.media_time
                if first is None:
                    first = t
                if previous is not None:
                    if t < previous:
                        raise ValueError(f"PTSが逆行しました: フレーム {stamp.number}")
                    duplicates += t == previous
                elapsed = t - first
                writer.writerow(dict(zip(FIELDS, [
                    stamp.number, stamp.pts, stamp.time_base.numerator, stamp.time_base.denominator,
                    t.numerator, t.denominator, elapsed.numerator, elapsed.denominator,
                    decimal_seconds(elapsed), frame.width, frame.height, int(frame.key_frame),
                ])))
                previous = t
                count += 1
                if count % 1000 == 0:
                    logging.info("時刻取得: %d フレーム", count)
        if count == 0:
            raise ValueError("デコード可能な映像フレームがありません")
        if sha256_file(path) != source_hash:
            raise ValueError("解析中に元動画が変更されました")
        metadata = {**info, "source_sha256": source_hash, "decoded_frame_count": count,
                    "first_media_time": str(first), "last_media_time": str(previous),
                    "duplicate_timestamp_count": duplicates}
        if info["reported_frame_count"] is not None and info["reported_frame_count"] != count:
            logging.warning("コンテナ報告フレーム数とデコード数が異なります")
        write_json(temp / "video.json", metadata)
        finish_cache(temp, identity, ["frames.csv", "video.json"])
    logging.info("全フレームの時刻取得完了: %d", count)
    return final / "frames.csv"

def read_index(csv_path: Path):
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            yield FrameTime(int(row["frame_number"]), int(row["pts"]),
                            Fraction(int(row["time_base_num"]), int(row["time_base_den"])))
