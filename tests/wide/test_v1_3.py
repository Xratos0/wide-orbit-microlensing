import numpy as np

from astrai.wide import flare, heavy, triage, v1, v1_3, vet
from astrai.wide.prepare2 import prepare


def curve(tails=False, seed=0):
    r = np.random.default_rng(seed)
    t = np.arange(0, 60, 0.0084)
    z = r.normal(0, 1, len(t))
    if tails:
        g = r.random(len(t)) < 0.06
        z[g] *= 3
    return t, 20 + 0.02 * z, np.full(len(t), 0.02)


def test_gauss_noise_is_left_alone():
    assert prepare(*curve())[3]["kuyruk_olcegi"] < 1.02


def test_heavy_tails_raise_errors():
    assert 1.03 < prepare(*curve(True))[3]["kuyruk_olcegi"] < 1.2


def test_old_model_paths_are_restored(monkeypatch):
    seen = {}
    monkeypatch.setattr(v1, "analyze", lambda *a: seen.update(m=triage.MODEL) or {"aday": "x"})
    old = [s.MODEL for s in (triage, vet, heavy, flare)]
    assert v1_3.analyze("p", "e")["surum"] == "v1.3 adayı"
    assert seen["m"] == v1_3.MODELS["triage"] and old == [s.MODEL for s in (triage, vet, heavy, flare)]


def test_frozen_and_models_open():
    assert v1_3.changed() == [] and v1_3.self_test() == []
