"""複数の認識処理が必要とするフレームを、動画1回のマルチスレッド走査でストリーミング供給する。

全RGBフレームをメモリに溜め込まず、各コレクタのコールバックで即座に切り出し・計測して破棄するため、
長尺60fps動画でも低メモリ（数十MB以下）かつ高速に動作する。
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable
import av
import numpy as np


def get_video_fps(video_path: Path, default: float = 30.0) -> float:
    """動画をデコードせずヘッダから平均FPSを取得する。"""
    try:
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            rate = stream.average_rate or stream.guessed_rate
            if rate and float(rate) > 0:
                return float(rate)
    except Exception:
        pass
    return default


def run_frame_callbacks(
    video_path: Path,
    callbacks_by_frame: dict[int, list[Callable[[int, np.ndarray], None]]],
) -> None:
    """指定フレームのみRGB変換してコールバックへ渡す（1パス・マルチスレッドデコード）。"""
    if not callbacks_by_frame:
        return
    max_f = max(callbacks_by_frame)
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        for i, frame in enumerate(container.decode(stream)):
            cbs = callbacks_by_frame.get(i)
            if cbs:
                rgb = frame.to_ndarray(format="rgb24")
                for cb in cbs:
                    cb(i, rgb)
            if i >= max_f:
                break
