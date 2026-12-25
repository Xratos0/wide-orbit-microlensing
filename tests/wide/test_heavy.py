import numpy as np
import pandas as pd

from astrai.wide import heavy as H
from astrai.wide import triage as T
from astrai.wide import vet as V


class _Clf:
    def __init__(self, p):
        self.p = np.array(p)

    def predict_proba(self, _):
        return np.column_stack([1 - self.p, self.p])


def test_apply_keeps_planet_candidates_and_only_promotes_the_rest():
    m = H.HeavyModel(_Clf([0.99, 0.99, 0.99, 0.10]), 0.5, ["x"])
    t = H.apply(m, pd.DataFrame({"x": [0] * 4}), [T.BOUND, V.REJECTED, T.NONE, T.NONE])[1]
    assert t.tolist() == [T.BOUND, H.HEAVY, H.HEAVY, T.NONE]
    assert H.HEAVY not in T.CANDIDATES


def test_threshold_respects_every_class_limit():
    rg = np.random.default_rng(0)
    d = pd.DataFrame({"kind": ["single"] * 1000 + ["flare"] * 1000, "src": "a", "final_cand": False})
    p = np.r_[rg.uniform(0, 0.6, 1000), rg.uniform(0, 0.9, 1000)]
    th = H.pick_threshold(d, p)
    assert (p[:1000] >= th).mean() <= H.LIMITS["single"] and 0.01 <= (p[1000:] >= th).mean() <= H.LIMITS["flare"]


def test_threshold_ignores_events_that_are_already_candidates():
    d = pd.DataFrame({"kind": ["single"] * 200, "src": "a", "final_cand": [True] * 100 + [False] * 100})
    assert H.pick_threshold(d, np.r_[np.ones(100), np.zeros(100)]) == 0.5
