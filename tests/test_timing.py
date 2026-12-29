from fractions import Fraction
from types import SimpleNamespace
import pytest
from ba_tl.timing import frame_time, decimal_seconds

def test_exact_ntsc():
    t = frame_time(999, SimpleNamespace(pts=1001, time_base=Fraction(1, 30000)))
    assert t.media_time == Fraction(1001, 30000)
    assert decimal_seconds(t.media_time) == "0.033366667"

def test_missing_pts():
    with pytest.raises(ValueError, match="PTS"):
        frame_time(1, SimpleNamespace(pts=None, time_base=Fraction(1, 1000)))

def test_negative_pts():
    t = frame_time(0, SimpleNamespace(pts=-5, time_base=Fraction(1, 1000)))
    assert t.media_time == Fraction(-1, 200)
