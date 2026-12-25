import numpy as np
import pandas as pd

from astrai.microlens.fit import MAG_ZP, PSPLFit, _magnification
from astrai.wide import triage as T
from astrai.wide import vet as V
from astrai.wide.shape import NAMES, shape_features


class _Clf:
    def __init__(self, p):
        self.p = np.array(p)

    def predict_proba(self, _):
        return np.column_stack([1 - self.p, self.p])


def test_apply_only_rejects_candidates():
    m = V.VetModel(_Clf([0.1, 0.9, 0.1, 0.9]), 0.5, ["x"])
    t = V.apply(m, pd.DataFrame({"x": [0, 0, 0, 0]}), [T.BOUND, T.SIGNAL, T.NONE, T.NONE])[1]
    assert t.tolist() == [V.REJECTED, T.SIGNAL, T.NONE, T.NONE]


def _curve(sig):
    t = np.arange(0.0, 72.0, 12.1 / 1440)
    f = 1.0 + sig(t)
    return t, MAG_ZP - 2.5 * np.log10(f * (1 + np.random.default_rng(0).normal(0, 0.005, len(t)))), np.full(len(t), 0.0054)


def _fit(**k):
    d = dict(t0=30.0, u0=0.3, tE=5.0, fs=1.0, fb=0.0, chi2=6000.0, chi2_flat=1e6, dof=5995, converged=True, at_bound=False)
    return PSPLFit(**{**d, **k})


def test_single_lens_has_no_residual_and_is_symmetric():
    t, m, e = _curve(lambda t: _magnification(t, 30.0, 0.3, 5.0) - 1)
    s = shape_features(t, m, e, _fit(), None)
    assert set(s) == set(NAMES)
    assert s["max_resid_amp"] < 0.05 and abs(s["log_rise_fall"]) < 0.1 and s["n_peaks"] == 1


def test_repeated_fast_rise_outbursts_are_seen():
    def burst(t):
        return sum(np.where(t < c, np.exp((t - c) / 0.3), np.exp(-(t - c) / 3)) for c in (10.0, 35.0, 60.0))
    t, m, e = _curve(burst)
    s = shape_features(t, m, e, _fit(t0=10.0), None)
    assert s["n_outburst"] == 2 and s["log_rise_fall"] < -0.3


def test_features_do_not_depend_on_brightness():
    t, m, e = _curve(lambda t: _magnification(t, 30.0, 0.3, 5.0) - 1)
    a, b = shape_features(t, m, e, _fit(), None), shape_features(t, m + 2.5, e, _fit(fs=0.1), None)
    assert all(abs(a[k] - b[k]) < 1e-6 for k in NAMES)
