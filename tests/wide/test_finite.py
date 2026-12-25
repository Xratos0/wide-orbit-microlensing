import math

import numpy as np
import pytest

from astrai.wide import finite as F
from astrai.wide import triage as T

GOOD = dict(n=10000, fin_chi2=10050.0, fin_pspl=20000.0, fin_tE=20.0)


def test_rule_needs_every_condition():
    assert F.is_finite_source(GOOD)
    assert not F.is_finite_source({**GOOD, "fin_tE": 0.5})
    assert not F.is_finite_source({**GOOD, "fin_chi2": 11000.0})
    assert not F.is_finite_source({**GOOD, "fin_pspl": 10150.0})
    assert not F.is_finite_source({**GOOD, "fin_chi2": math.nan})


def test_only_bound_label_changes():
    out = F.apply([T.BOUND, T.SIGNAL, T.NONE, T.BOUND], [GOOD, GOOD, GOOD, None])
    assert list(out) == [F.FINITE, T.SIGNAL, T.NONE, T.BOUND]


def test_recovers_source_size():
    vbm = pytest.importorskip("VBMicrolensing").VBMicrolensing()
    t = np.arange(0, 72, 0.02)
    a = np.array(vbm.ESPLLightCurve([math.log(0.1), math.log(15.0), 36.0, math.log(0.12)], t)[0])
    e = np.full(len(t), 0.005)
    m = 20 - 2.5 * np.log10(0.6 * a + 0.4) + np.random.default_rng(0).normal(0, 0.005, len(t))
    r = F.espl_fit(t, m, e, dict(t0=36.02, u0=0.13, tE=15.5))
    assert abs(r["fin_rho"] / 0.12 - 1) < 0.05 and F.is_finite_source(r)
