import numpy as np
from ba_tl.recognition.opening_skills import match_card_label


def test_match_card_label_threshold():
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    templates = [("生徒A", v1), ("生徒B", v2)]

    label, sim = match_card_label(v1, templates, min_similarity=0.65)
    assert label == "生徒A"
    assert sim >= 0.99

    v_other = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    label2, sim2 = match_card_label(v_other, templates, min_similarity=0.65)
    assert label2 == ""
    assert sim2 == 0.0
