import json

import numpy as np
import pandas as pd

from astrai.wide import triage as T
from astrai.wide import v2_0 as W


def golden() -> pd.DataFrame:
    g = json.loads(W.GOLDEN.read_text(encoding="utf-8"))
    return pd.DataFrame(g["X"], columns=g["columns"])


def test_frozen_and_models_open():
    assert W.changed() == [] and W.self_test() == []


def test_labels_and_batch_equals_single():
    d = golden()
    t = W.tiers(d)
    assert set(t) == {T.BOUND, T.SIGNAL, T.NONE}
    assert all(W.tiers(d.iloc[[i]])[0] == t[i] for i in range(len(d)))


def test_unmeasurable_event_is_never_a_candidate():
    d = golden().assign(n_event_points=0)
    assert set(W.tiers(d)) == {T.NONE}


def test_flat_star_is_not_a_candidate():
    r = np.random.default_rng(1)
    t = np.arange(0, 60, 0.0084)
    f = W.features(t, 20 + 0.02 * r.normal(size=len(t)), np.full(len(t), 0.02))
    assert f is None or W.tiers(pd.DataFrame([f]))[0] == T.NONE
