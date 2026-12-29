"""異解像度・iPad(4:3)・スマホ横長(20:9)の正規化とボスHP切り出しのユニットテスト。"""
import numpy as np
from ba_tl.recognition.viewport import (
    classify_aspect,
    crop_boss_hp_normalized,
    detect_active_bbox,
    normalize_frame,
)


def test_classify_aspect():
    assert classify_aspect(1280, 720) == "standard_16_9"
    assert classify_aspect(1920, 1080) == "standard_16_9"
    assert classify_aspect(2560, 1440) == "standard_16_9"
    assert classify_aspect(3840, 2160) == "standard_16_9"
    assert classify_aspect(1440, 1080) == "tall_ipad"
    assert classify_aspect(2048, 1536) == "tall_ipad"
    assert classify_aspect(2400, 1080) == "wide_phone"
    assert classify_aspect(2532, 1170) == "wide_phone"


def test_normalize_frame_zero_copy_for_1080p():
    rgb = np.zeros((1080, 1920, 3), dtype=np.uint8)
    out = normalize_frame(rgb)
    assert out is rgb


def test_normalize_frame_720p_to_1080p():
    rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
    # 720p の右上 (x=1000..1200, y=20..80) -> 1080p の (x=1500..1800, y=30..120)
    rgb[20:80, 1000:1200] = (200, 100, 50)
    out = normalize_frame(rgb)
    assert out.shape == (1080, 1920, 3)
    patch = out[40:110, 1520:1780]
    assert patch[:, :, 0].mean() > 190


def test_normalize_frame_ipad_4_3_anchors_top_and_bottom():
    # iPad 4:3 (1440x1080) -> 横幅1920基準だと高さ1440。
    # 上端の時計マーカー(y=15..45 in 1080 -> y=20..60 in 1440) と
    # 下端のコストマーカー(y=1020..1065 in 1080 -> 下端から15..60px) を配置
    rgb = np.zeros((1080, 1440, 3), dtype=np.uint8)
    # 上端から 15..45px (scale 4/3 -> 20..60px)
    rgb[15:45, 1200:1350] = (250, 0, 0)
    # 下端から 15..45px (scale 4/3 -> 下端から 20..60px)
    rgb[1035:1065, 1050:1200] = (0, 250, 0)

    out = normalize_frame(rgb)
    assert out.shape == (1080, 1920, 3)
    # 上端赤マーカーが 1080p 上端 (y=25..55, x=1620..1780) に来る
    assert out[25:55, 1620:1780, 0].mean() > 230
    # 下端緑マーカーが 1080p 下端 (y=1025..1055, x=1420..1580) に来る
    assert out[1025:1055, 1420:1580, 1].mean() > 230


def test_normalize_frame_wide_phone_anchors_right_and_boss_hp_centers():
    # スマホ横長 20:9 (2400x1080): 高さ1080そのまま、幅2400
    rgb = np.zeros((1080, 2400, 3), dtype=np.uint8)
    # 右端から 100..200px に時計・コストマーカー
    rgb[30:70, 2200:2300] = (0, 0, 250)
    rgb[950:1020, 2200:2300] = (250, 250, 0)
    # 上部中央 (x=1200 周辺: 1000..1400, y=50..120) にボスHPバー
    rgb[50:120, 1000:1400] = (240, 30, 30)

    out = normalize_frame(rgb)
    assert out.shape == (1080, 1920, 3)
    # 右端から 100..200px -> 1920p の x=1720..1820 に来る
    assert out[30:70, 1720:1820, 2].mean() > 240
    assert out[950:1020, 1720:1820, 0].mean() > 240

    # ボスHP切り出しは中央基準で赤バーを丸ごと拾える
    hp_im = crop_boss_hp_normalized(rgb, (540, 20, 1460, 180))
    hp_arr = np.asarray(hp_im)
    # 中央 (960) に対する 540..1460 は幅920、赤バーは中央付近 (x=220..620) に来る
    assert hp_arr[40:90, 250:550, 0].mean() > 220


def test_detect_active_bbox_strips_pillarbox_and_ignores_bottom_watermark():
    # 1920x1080 内に左右180pxの黒帯（有効領域 x=180..1740）＋右下に白い透かし文字がある動画
    rgb = np.zeros((1080, 1920, 3), dtype=np.uint8)
    rgb[:, 180:1740] = (60, 80, 120)
    # 右下の黒帯領域に透かし文字（y=950..1020, x=1740..1860）
    rgb[950:1020, 1740:1860] = (255, 255, 255)

    bbox = detect_active_bbox([rgb])
    assert bbox == (180, 0, 1740, 1080)

    # 黒帯が無い標準16:9は None を返す
    full = np.full((1080, 1920, 3), 60, dtype=np.uint8)
    assert detect_active_bbox([full]) is None


def test_normalize_frame_with_pillarbox_and_ui_scale():
    rgb = np.zeros((1080, 1920, 3), dtype=np.uint8)
    rgb[:, 180:1740] = (30, 40, 50)
    # 有効領域の右上端に赤マーカー
    rgb[20:60, 1640:1720] = (250, 0, 0)
    out = normalize_frame(rgb, active_bbox=(180, 0, 1740, 1080), ui_scale=1.03)
    assert out.shape == (1080, 1920, 3)
    assert out[25:75, 1800:1895, 0].mean() > 200
