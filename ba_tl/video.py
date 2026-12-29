"""PyAV（FFmpeg）で元動画を順次デコード。間引き・FPS変換なし。"""
from pathlib import Path
import av
from .timing import frame_time

def select_stream(container, stream_number: int):
    if stream_number >= len(container.streams.video):
        raise ValueError(f"動画ストリーム {stream_number} がありません")
    return container.streams.video[stream_number]

def inspect_video(path: Path, stream_number: int) -> dict:
    with av.open(str(path), mode="r") as container:
        stream = select_stream(container, stream_number)
        return {
            "path": str(path.resolve()),
            "video_stream": stream_number,
            "stream_index": stream.index,
            "codec": stream.codec_context.name,
            "width": stream.codec_context.width, "height": stream.codec_context.height,
            "average_rate": str(stream.average_rate) if stream.average_rate else None,
            "stream_time_base": str(stream.time_base),
            "stream_start_pts": stream.start_time,
            "stream_duration_pts": stream.duration,
            "reported_frame_count": stream.frames or None,
            "stream_metadata": dict(stream.metadata),
            "container_metadata": dict(container.metadata),
            "pyav_version": av.__version__,
            "ffmpeg_libraries": {k: list(v) for k, v in av.library_versions.items()},
        }

def iter_frames(path: Path, stream_number: int):
    """表示順の連番（0始まり）、正確なPTS、デコード画像を返す。"""
    with av.open(str(path), mode="r") as container:
        stream = select_stream(container, stream_number)
        stream.codec_context.thread_type = "AUTO"
        for number, frame in enumerate(container.decode(stream)):
            if frame.is_corrupt:
                raise ValueError(f"破損フレームが検出されました: {number}")
            yield frame_time(number, frame), frame
