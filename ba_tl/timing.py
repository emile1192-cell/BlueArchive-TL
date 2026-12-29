"""映像時刻を整数PTSと有理数で保持。ゲーム時計は将来別途認識する。"""
from fractions import Fraction
from dataclasses import dataclass

@dataclass(frozen=True)
class FrameTime:
    number: int
    pts: int
    time_base: Fraction

    @property
    def media_time(self) -> Fraction:
        return self.pts * self.time_base

def frame_time(number, frame) -> FrameTime:
    if frame.pts is None or frame.time_base is None:
        raise ValueError(f"フレーム {number}: PTSまたはtime_baseがありません。時刻を推測せず中断します。")
    tb = Fraction(frame.time_base)
    if tb <= 0:
        raise ValueError(f"フレーム {number}: 不正なtime_base")
    return FrameTime(number, int(frame.pts), tb)

def decimal_seconds(value: Fraction) -> str:
    # 表示用に小数9桁へ丸める。正確な値は分子・分母を参照。
    from decimal import Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec = max(40, len(str(abs(value.numerator))) + 15)
        return f"{Decimal(value.numerator) / Decimal(value.denominator):.9f}"
