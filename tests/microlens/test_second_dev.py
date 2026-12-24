import pandas as pd
import pytest

from astrai.core.verdict import CheckResult
from astrai.microlens.fit import PSPLFit
from astrai.microlens.vetting import MLStatus, _second_check
from benchmark.microlens_second_dev import TABLE, gain, rule


def test_table_rule_equals_the_decision_code():
    f = pd.read_csv(TABLE)
    f = f[~f.status_before.isin([MLStatus.NO_EVENT.tr, MLStatus.VARIABLE.tr])].reset_index(drop=True)
    hit = rule(f)
    assert 50 < hit.sum() < len(f)
    for i, r in f.iterrows():
        fit = PSPLFit(r.t0_1, 0.1, r.tE_1, 1.0, 0.0, 0.0, r.dchi2_1, 100, True)
        second = dict(dchi2=r.dchi2_2, tE=r.tE_2, separation=1.0, peak_points=r.peak_points_2,
                      planet_vs_source=r.planet_vs_source)
        check = _second_check(fit, {"n_event_points": r.n_event_points_1}, second)
        assert (check.result is CheckResult.FAIL) == hit[i], r.event_id


def test_paired_gain():
    b, a, d, lo, hi = gain([0, 0, 1, 1], [1, 0, 1, 1])
    assert (b, a, d) == pytest.approx((0.5, 0.75, 0.25))
    assert lo <= d <= hi
