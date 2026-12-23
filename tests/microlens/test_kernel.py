"""Derlenmiş PSPL çekirdekleri (numba) ile NumPy yolunun eşdeğerliği."""
import importlib.util
import sys

import numpy as np
import pytest

from astrai.microlens import _kernel
from astrai.microlens import fit as F
from astrai.microlens.features import extract, is_event
from astrai.microlens.schema import MLLightCurve
from tests.microlens.synth_ml import make_flat, make_pspl, make_variable

needs_numba = pytest.mark.skipif(_kernel.njit is None, reason="numba kurulu değil")


def _cut(lc, hi):
    m = lc.t <= hi
    return MLLightCurve(lc.event_id, lc.t[m], lc.mag[m], lc.mag_err[m], lc.band[m])


CURVES = {
    "pspl": lambda: make_pspl(u0=0.1, tE=20.0, fs=0.7),
    "kisa": lambda: make_pspl(u0=0.05, tE=0.3, seed=1),
    "negatif_harman": lambda: make_pspl(u0=0.3, tE=10.0, fs=1.3, seed=2),
    "duz": lambda: make_flat(seed=3),
    "degisen": lambda: make_variable(period=3.0, amp_mag=0.3, cadence_min=12.1, seed=4),
    "yukselen_kol": lambda: _cut(make_pspl(u0=0.2, tE=15.0, seed=5), 30.0),
    "dar_kesit": lambda: _cut(make_pspl(u0=0.2, tE=15.0, seed=6), 2.0),
}


def _data(lc):
    d = F._Data().load(lc, None)
    assert d.ok
    return d


def _both(monkeypatch, fn):
    """(derlenmiş, NumPy) sonuçları."""
    monkeypatch.setattr(_kernel, "USE_NUMBA", True)
    a = fn()
    monkeypatch.setattr(_kernel, "USE_NUMBA", False)
    assert not _kernel.active()
    return a, fn()


@needs_numba
@pytest.mark.parametrize("name", CURVES)
def test_solve_matches_numpy(monkeypatch, name):
    """Tüm ızgara + sınır noktaları; dar kesitte tE = 500 A'yı neredeyse sabit yapar."""
    d = _data(CURVES[name]())
    pts = [np.array([tc, np.log10(u), np.log10(te)]) for tc in (float(d.t[0]), 36.0)
           for u in (1e-4, 0.05, 0.4, 3.0) for te in (0.05, 1.0, 30.0, 500.0)]
    a, b = _both(monkeypatch, lambda: [F._chi2_closed_form(d)[0](x) for x in pts])
    a, b = np.array(a), np.array(b)
    np.testing.assert_allclose(a[:, 0], b[:, 0], rtol=1e-9, atol=1e-6)
    ok = b[:, 0] < d.chi2_flat - 1.0        # fs/fb yalnız modelin bağlandığı noktada anlamlı
    np.testing.assert_allclose(a[ok, 1:], b[ok, 1:], rtol=1e-6, atol=1e-9)
    assert ((a[:, 2] == 0.0) == (b[:, 2] == 0.0))[ok].all()


@needs_numba
def test_solve_near_constant_magnification_is_not_a_false_minimum():
    """A pencerede neredeyse sabit: ikinci geçiş olmadan Σw(A − Ā)² yuvarlamada kaybolur."""
    lc = _cut(make_flat(seed=7), 0.5)
    d = _data(lc)
    solve = F._chi2_closed_form(d)[0]
    for t0 in (0.25, 400.0, 5000.0):
        c, fs, fb = solve(np.array([t0, np.log10(3.0), np.log10(500.0)]))
        assert np.isfinite(c) and 0.0 <= c <= d.chi2_flat + 1e-6
        a = F._magnification(d.t, t0, 3.0, 500.0)
        r = (d.flux - fs * a - fb) * np.sqrt(d.w)
        assert abs(float(r @ r) - c) < 1e-3


@needs_numba
@pytest.mark.parametrize("name", CURVES)
def test_grid_starts_match_numpy(monkeypatch, name):
    d = _data(CURVES[name]())
    a, b = _both(monkeypatch, lambda: F._grid_only(d))
    assert [s[1:] for s in a] == [s[1:] for s in b]                     # aynı sıra, aynı başlangıçlar
    np.testing.assert_allclose([s[0] for s in a], [s[0] for s in b], rtol=1e-9, atol=1e-6)


@needs_numba
@pytest.mark.parametrize("name", CURVES)
def test_fit_and_features_match_numpy(monkeypatch, name):
    lc = CURVES[name]()

    def run():
        std, rob = F.fit_pspl_pair(lc)
        return std, rob, extract(lc, std, robust=rob)

    (s1, r1, f1), (s2, r2, f2) = _both(monkeypatch, run)
    for x, y in ((s1, s2), (r1, r2)):
        assert abs(x.chi2 - y.chi2) < 1e-3 * max(1.0, y.chi2 * 1e-3)
        assert (x.converged, x.at_bound, x.dof) == (y.converged, y.at_bound, y.dof)
    assert s1.chi2_flat == s2.chi2_flat
    if is_event(s2):
        assert abs(np.log10(s1.tE / s2.tE)) < 1e-3 and abs(s1.t0 - s2.t0) < 1e-3 * max(1.0, s2.tE)
        for k in ("max_resid_run", "binned_run_1h", "n_event_points", "near_edge", "robust_at_bound"):
            assert f1[k] == f2[k], k
        np.testing.assert_allclose([f1[k] for k in f1], [f2[k] for k in f2], rtol=5e-3, atol=1e-5)


@needs_numba
def test_nonfinite_model_is_rejected():
    d = _data(CURVES["pspl"]())
    chi2 = F._chi2_closed_form(d)[1]
    assert chi2(np.array([np.nan, -1.0, 1.0])) == 1e300


def test_numpy_path_works_without_numba(monkeypatch):
    """numba içe aktarılamıyorsa modül yüklenir ve active() False döner."""
    monkeypatch.setitem(sys.modules, "numba", None)
    spec = importlib.util.spec_from_file_location("_kernel_nonumba", _kernel.__file__)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.njit is None and m.active() is False
    monkeypatch.setattr(F, "_kernel", m)
    f = F.fit_pspl(CURVES["pspl"]())
    assert f.converged and abs(f.tE / 20.0 - 1.0) < 0.05


@needs_numba
@pytest.mark.parametrize("n", [7, 300, 1024, 1027, 5000])
def test_robust_step_is_the_full_weighted_system(n):
    """R ve Qᵀf, ağırlıklı n × 5 sistemle aynı JᵀJ ve Jᵀf'i verir; kayıp scipy'nin soft_l1'i."""
    lc = CURVES["pspl"]()
    i0 = max(0, int(np.argmin(lc.mag)) - n // 2)
    s = slice(i0, i0 + n)
    d = _data(MLLightCurve("e", lc.t[s], lc.mag[s], lc.mag_err[s], lc.band[s]))
    assert d.n == n
    isig = np.sqrt(d.w)
    t0, u0, tE, fs, fb = 36.02, 0.12, 18.0, 0.6, 0.4
    R, qf, cost = _kernel.robust_step(d.t, d.flux, isig, t0, u0, tE, fs, fb, F.ROBUST_F_SCALE)

    tau = (d.t - t0) / tE
    u2 = u0 * u0 + tau * tau
    dadu_u = -8.0 / (u2 * (u2 + 4.0)) ** 1.5
    a = F._magnification(d.t, t0, u0, tE)
    ln10 = np.log(10.0)
    J = -isig[:, None] * np.column_stack([fs * dadu_u * (-tau / tE), fs * dadu_u * u0 * u0 * ln10,
                                          fs * dadu_u * (-tau * tau) * ln10, a, np.ones(n)])
    r = (d.flux - fs * a - fb) * isig
    z = (r / F.ROBUST_F_SCALE) ** 2
    rho1 = (1.0 + z) ** -0.5                                   # scipy scale_for_robust_loss_function
    js = np.sqrt(rho1 - z * (1.0 + z) ** -1.5)
    Jw, fw = J * js[:, None], r * rho1 / js
    assert np.allclose(np.tril(R, -1), 0.0)
    scale = np.linalg.norm(Jw, axis=0)
    np.testing.assert_allclose(R.T @ R / np.outer(scale, scale), Jw.T @ Jw / np.outer(scale, scale),
                               atol=1e-11)
    np.testing.assert_allclose(R.T @ qf / scale, Jw.T @ fw / scale, atol=1e-9 * np.linalg.norm(fw))
    want = 0.5 * F.ROBUST_F_SCALE ** 2 * float(np.sum(2.0 * (np.sqrt(1.0 + z) - 1.0)))
    assert cost == pytest.approx(want, rel=1e-10)


@needs_numba
def test_order_in_bins_equals_lexsort():
    rng = np.random.default_rng(0)
    for n, k in ((1, 1), (50, 7), (5000, 400), (900, 3)):
        idx = np.sort(rng.integers(0, k, n))
        mag = np.round(rng.normal(20.0, 0.5, n), 1)                  # çok sayıda eşitlik: kararlılık
        assert np.array_equal(_kernel.order_in_bins(idx, mag), np.lexsort((mag, idx)))


@needs_numba
def test_crowded_bins_fall_back_to_lexsort(monkeypatch):
    lc = make_pspl(cadence_min=1.0, season_days=3.0, t0=1.5, tE=0.5)     # 1 günlük kutuda 1440 nokta
    assert _kernel.order_in_bins(np.zeros(1440, dtype=np.int64), lc.mag[:1440]).size == 0
    a, b = _both(monkeypatch, lambda: F._brightest_bins(lc.t, lc.mag, 1.0))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
