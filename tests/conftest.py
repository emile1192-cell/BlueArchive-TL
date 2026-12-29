from fractions import Fraction
import av
from PIL import Image
import pytest

@pytest.fixture
def make_video(tmp_path):
    def make(pts, name="試験 video.mp4"):
        path = tmp_path / name
        with av.open(str(path), "w") as output:
            stream = output.add_stream("mpeg4", rate=25)
            stream.codec_context.width = 64
            stream.codec_context.height = 48
            stream.codec_context.pix_fmt = "yuv420p"
            stream.codec_context.time_base = Fraction(1, 1000)
            stream.time_base = Fraction(1, 1000)
            for i, p in enumerate(pts):
                image = Image.new("RGB", (64, 48), (i*31 % 255, 60, 110))
                frame = av.VideoFrame.from_image(image)
                frame.time_base = Fraction(1, 1000)
                frame.pts = p
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
        return path
    return make
