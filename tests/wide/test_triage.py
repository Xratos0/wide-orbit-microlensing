import numpy as np
import pandas as pd
import pytest

from astrai.microlens.vetting import MLStatus
from astrai.wide import triage as T


def test_old_anomaly_is_kept_or_marked_as_binary_source():
    assert T.tier(MLStatus.ANOMALY.tr, 0.5, 0.9, 0.4, False) == T.BOUND
    assert T.tier(MLStatus.ANOMALY.tr, 0.3, 0.9, 0.4, True) == T.SOURCE
    assert T.SOURCE not in T.CANDIDATES


def test_physical_comparison_overrides_low_score():
    a = MLStatus.ANOMALY.tr
    assert T.tier(a, 0.1, 0.9, 0.4, True, 10.0) == T.BOUND
    for x in (9.9, float("nan"), None):
        assert T.tier(a, 0.1, 0.9, 0.4, True, x) == T.SOURCE


@pytest.mark.parametrize("status", [MLStatus.NO_EVENT.tr, MLStatus.VARIABLE.tr])
def test_variable_and_no_event_never_become_candidates(status):
    assert T.tier(status, 1.0, 0.9, 0.4, True) == T.NONE


def test_short_event_needs_score_and_points():
    s = MLStatus.SHORT_EVENT.tr
    assert T.tier(s, 0.95, 0.9, 0.4, True) == T.SIGNAL
    assert T.tier(s, 0.85, 0.9, 0.4, True) == T.NONE
    assert T.tier(s, 0.95, 0.9, 0.4, False) == T.NONE
    assert T.tier(s, float("nan"), 0.9, 0.4, True) == T.NONE


def test_measurable_limits():
    assert T.measurable([50, 49, 50], [3, 3, 2]).tolist() == [True, False, False]


def test_kind_uses_lens_mass():
    assert T.kind_of("single_lens", 0.001) == "free"
    assert T.kind_of("single_lens", 0.3) == "stellar"
    assert T.kind_of("planetary_anomaly", 0.3) == "planet"
    with pytest.raises(ValueError):
        T.kind_of("single_lens", float("nan"))


def test_threshold_respects_false_alarm_limits():
    rng = np.random.default_rng(0)
    kind = np.array(["stellar"] * 1000 + ["variable"] * 1000)
    score = rng.uniform(0, 1, 2000)
    t = T.pick_threshold(score, kind, np.ones(2000, bool))
    assert (score[:1000] >= t).mean() <= T.STELLAR_FLAG_MAX
    assert (score[1000:] >= t).mean() <= T.VARIABLE_FLAG_MAX


def test_truth_columns_are_not_features():
    assert not {"Lens_Mass", "Planet_s", "final_weight", "kind", "truth_cls"} & set(T.FEATURES)


def test_group_ci_contains_mean():
    m, lo, hi = T.group_ci(pd.Series([1, 0, 1, 1, 0, 1]), list("aabbcc"))
    assert lo <= m <= hi


def test_threshold_uses_binary_source_limit():
    kind = np.array(["stellar"] * 100 + ["variable"] * 100 + ["source"] * 1000)
    score = np.r_[np.zeros(200), np.linspace(0, 1, 1000)]
    t = T.pick_threshold(score, kind, np.ones(1200, bool))
    assert (score[200:] >= t).mean() <= T.SOURCE_FLAG_MAX
