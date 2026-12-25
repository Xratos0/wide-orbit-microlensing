import numpy as np
import pandas as pd

from astrai.wide import flare as F
from astrai.wide import heavy as H
from astrai.wide import triage as T
from astrai.wide import vet as V
from astrai.wide.flare_fit import NAMES, flare_features

T_ = np.arange(0.0, 72.0, 12.1 / 1440)


def _obs(signal, sig=0.005, seed=0):
    f = 1.0 + signal
    return T_, 22 - 2.5 * np.log10(f * (1 + np.random.default_rng(seed).normal(0, sig, len(T_)))), np.full(len(T_), sig * 1.0857)


def _flare(t0=30.0):
    d = T_ - t0
    return 0.3 * np.where(d < 0, np.exp(-0.5 * np.minimum((d / 0.01) ** 2, 100)), np.exp(-np.minimum(np.maximum(d, 0) / 0.08, 60)))


def _lens(t0=30.0, u0=0.5, te=0.1):
    u2 = u0 ** 2 + ((T_ - t0) / te) ** 2
    return (u2 + 2) / np.sqrt(u2 * (u2 + 4)) - 1


def test_flare_prefers_flare_shape_and_lens_does_not():
    a, b = flare_features(*_obs(_flare())), flare_features(*_obs(_lens()))
    assert set(a) == set(NAMES)
    assert a["fl_dchi2"] > 1.5 and a["fl_direction"] > 1.0
    assert b["fl_dchi2"] < 0


def test_time_reversed_flare_is_not_called_a_flare():
    t, m, e = _obs(_flare())
    r = flare_features(t, m[::-1], e[::-1])
    assert r["fl_direction"] < -1.0


def test_flat_curve_gives_finite_values():
    assert all(np.isfinite(v) for v in flare_features(*_obs(np.zeros(len(T_)))).values())


class _Clf:
    def predict_proba(self, X):
        return np.tile([0.0, 1.0], (len(X), 1))


def test_apply_only_touches_planet_candidates():
    t = F.apply(F.FlareModel(_Clf(), 0.5, ["x"]), pd.DataFrame({"x": [0] * 5}), [T.BOUND, T.SIGNAL, H.HEAVY, V.REJECTED, T.NONE])[1]
    assert t.tolist() == [F.FLARE, F.FLARE, H.HEAVY, V.REJECTED, T.NONE]
