import json

import pytest

from benchmark.microlens_wide_orbit import load_non_test, rate


def test_test_rows_are_dropped_unparsed(tmp_path):
    p = tmp_path / "rows.jsonl"
    p.write_text('{"event_id": "a", "split": "dev"}\n{"event_id": "b", "split": "test", bozuk}\n', encoding="utf-8")
    assert [r["event_id"] for r in load_non_test(p)] == ["a"]


def test_changed_row_layout_is_refused(tmp_path):
    p = tmp_path / "rows.jsonl"
    p.write_text(json.dumps({"event_id": "x" * 200, "split": "test"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="test satırı"):
        load_non_test(p)


def test_weighted_rate():
    value, lo, hi = rate([1, 0, 0, 0], [3, 1, 1, 1])
    assert value == pytest.approx(0.5)
    assert 0 <= lo <= value <= hi <= 1
