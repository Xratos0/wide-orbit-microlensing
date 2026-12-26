from astrai.wide import finite as FI
from astrai.wide import lensfit as L
from astrai.wide import triage as T
from astrai.wide import v1

FIT = {"t0": 10.0, "u0": 0.2, "tE": 12.0}
LENS = {"q_planet": 1e-3, "q_star": 0.2, "dchi": 40.0, "red": 1.0, "fit_ok": True}


def patch(mp, finite, lens):
    mp.setattr(FI, "espl_fit", lambda *a: {})
    mp.setattr(FI, "is_finite_source", lambda r: finite)
    mp.setattr(L, "classify", lambda *a: lens)


def test_flag_never_changes_the_label(monkeypatch):
    patch(monkeypatch, False, LENS)
    r = v1.followup([], [], [], T.BOUND, FIT, None)
    assert r["aday"] == T.BOUND and r["cift_yildiz_olabilir"] is True


def test_bad_model_gives_no_verdict(monkeypatch):
    patch(monkeypatch, False, {**LENS, "fit_ok": False})
    r = v1.followup([], [], [], T.BOUND, FIT, None)
    assert r["aday"] == T.BOUND and r["cift_yildiz_olabilir"] is None


def test_finite_source_leaves_the_list(monkeypatch):
    patch(monkeypatch, True, None)
    assert v1.followup([], [], [], T.BOUND, FIT, None)["aday"] == FI.FINITE


def test_other_labels_untouched():
    assert v1.followup([], [], [], T.SIGNAL, FIT, None) == {"aday": T.SIGNAL, "cift_yildiz_olabilir": None}


def test_version_is_frozen():
    assert v1.changed() == []


def test_models_load_and_score_here():
    assert v1.self_test() == []
