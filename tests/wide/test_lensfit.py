import math

import numpy as np
import pytest

from astrai.wide import lensfit as L


def test_star_rule_needs_good_fit_and_clear_margin():
    assert L.is_star(dict(fit_ok=True, dchi=20.0))
    assert not L.is_star(dict(fit_ok=False, dchi=20.0))
    assert not L.is_star(dict(fit_ok=True, dchi=5.0))
    assert not L.is_star(dict(fit_ok=True, dchi=-500.0))


def test_bins_keep_weighted_mean_and_limit():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 70, 5000))
    s = np.full(5000, 0.01)
    f = 1 + np.exp(-((t - 30) ** 2) / 2) + rng.normal(0, s)
    b, fb, sb = L.adaptive_bins(t, f, s)
    assert 20 < len(b) <= L.MAX_BINS + 30
    assert np.isclose((fb / sb ** 2).sum() / (1 / sb ** 2).sum(), f.mean())


def test_true_model_has_unit_chi2():
    vbm = pytest.importorskip("VBMicrolensing").VBMicrolensing()
    vbm.RelTol, vbm.Tol = 1e-3, 1e-2
    t = np.arange(0, 70, 0.02)
    p = [math.log(1.3), math.log(0.2), 0.2, 1.0, math.log(1e-3), math.log(12.0), 35.0]
    a = np.array(vbm.BinaryLightCurve(p, t)[0])
    f = (0.7 * a + 0.3) * (1 + np.random.default_rng(1).normal(0, 0.005, len(t)))
    fit = L.Fitter(t, -2.5 * np.log10(f), np.full(len(t), 0.005 / 0.921034))
    fit.t, fit.f, fit.s = fit.raw
    assert 0.9 < (fit.residual(p) ** 2).mean() < 1.1


def test_fine_bins_follow_short_bump():
    t = np.arange(0, 70, 0.0104)
    f, s = np.ones(len(t)), np.full(len(t), 0.02)
    b = L.adaptive_bins(t, f, s, 700, [(40.0, 0.12)])[0]
    near = np.sort(b[np.abs(b - 40) < 0.1])
    assert len(near) > 8 and np.diff(near).max() < 0.03
    assert len(L.adaptive_bins(t, f, s)[0]) < len(b) < 700


def test_short_wide_planet_bump_is_not_called_star():
    vbm = pytest.importorskip("VBMicrolensing").VBMicrolensing()
    vbm.RelTol, vbm.Tol = 1e-3, 1e-2
    t = np.arange(0, 70, 0.0104)
    p = [math.log(4.0), math.log(3e-4), 0.35, 0.09, math.log(3e-3), math.log(10.0), 25.0]
    a = np.array(vbm.BinaryLightCurve(p, t)[0])
    f = (0.8 * a + 0.2) * (1 + np.random.default_rng(2).normal(0, 0.01, len(t)))
    r = L.classify(t, -2.5 * np.log10(f), np.full(len(t), 0.01 / 0.921034), [(25.0, 0.35, 10.0)])
    assert r["fit_ok"] and not L.is_star(r)
