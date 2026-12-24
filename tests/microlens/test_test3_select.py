import pandas as pd

from benchmark.microlens_test3_select import N, OUT, USED


def test_frozen_targets_share_nothing_with_earlier_tables():
    t = pd.read_csv(OUT)
    used = set().union(*(pd.read_csv(p).event_id for p in USED))
    assert not set(t.event_id) & used and t.event_id.is_unique
    assert t.cls.value_counts().to_dict() == {"single_lens": N, "planetary_anomaly": N}
    assert set(t.split) == {"test3"}
