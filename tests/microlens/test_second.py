"""İkinci olay araması: iki ayrı PSPL'i olan eğride bulur, tek olayda ve düz eğride anlamlı bir şey bulmaz."""
import numpy as np
import pytest

from astrai.microlens import _kernel, second
from astrai.microlens.fit import PSPLFit, fit_pspl
from astrai.microlens.schema import MLLightCurve

ZP = 22.0


def _curve(events, seasons=((0, 72), (180, 252), (360, 432)), cadence=0.02, noise=0.01, seed=0, base=1.0):
    """events: (t0, u0, tE, fs). Akı = base + Σ fs·(A − 1)."""
    rng = np.random.default_rng(seed)
    t = np.concatenate([np.arange(a, b, cadence) for a, b in seasons])
    flux = np.full(t.size, base)
    for t0, u0, tE, fs in events:
        u2 = u0**2 + ((t - t0) / tE) ** 2
        flux = flux + fs * ((u2 + 2) / np.sqrt(u2 * (u2 + 4)) - 1)
    flux = flux + rng.normal(0, noise, t.size)
    return MLLightCurve("ev-x", t, ZP - 2.5 * np.log10(flux), np.full(t.size, noise * 2.5 / np.log(10)) / flux,
                        np.full(t.size, "F146"))


def _first(t0, u0, tE, fs):
    return PSPLFit(t0, u0, tE, fs, 1.0 - fs, 1000.0, 5000.0, 1000, True)


PLANET, HOST = (30.0, 0.3, 0.4, 0.6), (215.0, 0.5, 18.0, 0.6)  # 185 gün = 10 tE uzakta, başka sezonda


def test_host_is_found_in_another_season():
    lc = _curve([PLANET, HOST])
    r = second.find_second(lc, _first(*PLANET))
    assert r.dchi2 > 500 and r.peak_observed
    assert r.fit.t0 == pytest.approx(HOST[0], abs=1.0)
    assert r.fit.tE == pytest.approx(HOST[2], rel=0.3)
    assert r.separation == pytest.approx(185.0, abs=1.0)


def test_short_planet_is_found_far_from_the_host():
    r = second.find_second(_curve([PLANET, HOST]), _first(*HOST))
    assert r.dchi2 > 500 and r.peak_points >= 5
    assert r.fit.t0 == pytest.approx(PLANET[0], abs=0.1)
    assert r.fit.tE < 1.0


def test_host_peaking_inside_a_gap_is_found_from_its_wing():
    r = second.find_second(_curve([PLANET, (265.0, 0.3, 25.0, 0.6)]), _first(*PLANET))
    assert r.dchi2 > 200 and not r.peak_observed


@pytest.mark.parametrize("seed", range(4))
def test_nothing_significant_beside_a_single_event_or_in_noise(seed):
    r = second.find_second(_curve([HOST], seed=seed), _first(*HOST))
    assert r is None or r.dchi2 < 40


def test_finite_source_wings_of_the_first_event_are_masked():
    """İlk olayın çevresindeki model uyumsuzluğu (ör. sonlu kaynak) ikinci olay sayılmaz."""
    lc = _curve([PLANET])
    flux = 10 ** (-0.4 * (lc.mag - ZP))
    flux = np.where(np.abs(lc.t - 30.0) < 0.8, flux + 0.3, flux)
    bad = MLLightCurve("ev-x", lc.t, ZP - 2.5 * np.log10(flux), lc.mag_err, lc.band)
    r = second.find_second(bad, _first(*PLANET))
    assert r is None or r.dchi2 < 40


def test_unusable_first_fit_gives_none():
    lc = _curve([PLANET, HOST])
    assert second.find_second(lc, PSPLFit(30.0, 0.3, 0.4, -1.0, 1.0, 1.0, 2.0, 10, True)) is None
    assert second.find_second(lc, PSPLFit(*[float("nan")] * 5, 1.0, 1.0, 10, False)) is None


@pytest.mark.skipif(_kernel.njit is None, reason="numba yok")
def test_numpy_path_finds_the_same_event(monkeypatch):
    lc = _curve([PLANET, HOST])
    fast = second.find_second(lc, _first(*PLANET))
    monkeypatch.setattr(_kernel, "USE_NUMBA", False)
    slow = second.find_second(lc, _first(*PLANET))
    assert slow.fit.t0 == pytest.approx(fast.fit.t0, abs=1e-3)
    assert slow.dchi2 == pytest.approx(fast.dchi2, rel=1e-6)


def test_first_fit_really_locks_onto_the_planet():
    """Sorunun kendisi: PSPL fiti parlak kısa zirveye oturur; ikinci arama olmadan ana yıldız görülmez."""
    lc = _curve([(30.0, 0.05, 0.4, 0.6), (215.0, 1.5, 18.0, 0.6)])
    first = fit_pspl(lc)
    assert first.t0 == pytest.approx(30.0, abs=0.2)
    assert second.find_second(lc, first).fit.t0 == pytest.approx(215.0, abs=3.0)


# --- Gezegen mi, çift kaynak mı ---

def _compare(events, first=None):
    lc = _curve(events)
    first = first or fit_pspl(lc)
    return second.compare_models(lc, first, second.find_second(lc, first))


def test_common_source_with_two_timescales_prefers_the_planet():
    assert _compare([PLANET, HOST]) > 100


@pytest.mark.parametrize("weak", [(30.0, 0.02, 18.0, 0.05), (30.0, 0.3, 18.0, 0.02)])
def test_common_timescale_with_two_fluxes_prefers_the_binary_source(weak):
    assert _compare([weak, HOST]) < 0


def test_two_equal_bumps_cannot_be_told_apart():
    """Aynı kaynak akısı ve aynı tE iki modelin de özel hâlidir: fark sıfıra yakındır."""
    assert abs(_compare([(20.0, 0.3, 10.0, 0.3), (215.0, 0.5, 10.0, 0.3)])) < 10


def test_shape_conversions_keep_peak_and_width():
    f = _first(0.0, 0.3, 5.0, 0.6)
    h, w = second._peak_and_width(f)
    u, tE = second._with_flux(f, 0.2)
    assert second._peak_and_width(_first(0.0, u, tE, 0.2)) == pytest.approx((h, w), rel=1e-6)
    u, fs = second._with_time(f, 9.0)
    assert second._peak_and_width(_first(0.0, u, 9.0, fs)) == pytest.approx((h, w), rel=1e-6)


@pytest.mark.skipif(_kernel.njit is None, reason="numba yok")
def test_numpy_path_gives_the_same_comparison(monkeypatch):
    fast = _compare([PLANET, HOST], _first(*PLANET))
    monkeypatch.setattr(_kernel, "USE_NUMBA", False)
    assert _compare([PLANET, HOST], _first(*PLANET)) == pytest.approx(fast, rel=1e-3)


def test_blended_binary_source_is_not_a_planet_when_the_second_event_is_unrelated():
    """İlk fit iki kaynağın tümseklerini birden örter; "ikinci olay" uzaktaki yapay bir fittir."""
    lc = _curve([(28.0, 0.35, 8.0, 0.4), (40.0, 0.3, 8.0, 0.25)])
    first = fit_pspl(lc)
    far = second.SecondEvent(_first(230.0, 3.0, 300.0, 0.3), 200.0, 0, True)
    assert second.compare_models(lc, first, far) < -100
