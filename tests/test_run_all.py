import json
from pathlib import Path
from ba_tl.review import restore
from ba_tl.run_all import load_segments


def test_restore_exact_unique_signature_labels(tmp_path: Path):
    old_cards = [
        {"card_id": "card_01", "sig_size": [2, 2], "signature": [0.1, 0.2, 0.3, 0.4], "label": "ミカ"},
    ]
    db = tmp_path / "cards_b1.json"
    # 再生成でcard_idが変わっても一意な特徴量が完全一致すればラベルを復元する
    db.write_text(
        json.dumps(
            {"cards": [{"card_id": "card_02", "sig_size": [2, 2], "signature": [0.1, 0.2, 0.3, 0.4], "label": ""}]}
        ),
        encoding="utf-8",
    )
    restored = restore(db, old_cards)
    assert restored == 1
    data = json.loads(db.read_text(encoding="utf-8"))
    assert data["cards"][0]["label"] == "ミカ"


def test_load_segments(tmp_path: Path):
    seg = tmp_path / "segments.csv"
    seg.write_text(
        "battle,start_frame,end_frame,start_elapsed,end_elapsed,first_timer_ms,last_timer_ms,status\n"
        "1,200,3000,3.3,50.0,238000,180000,candidate\n",
        encoding="utf-8",
    )
    rows = load_segments(seg)
    assert len(rows) == 1
    assert rows[0]["battle"] == "1"
