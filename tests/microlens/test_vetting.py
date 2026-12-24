"""Mikromercek statü kuralları: sahte fit/öznitelik/olasılıklarla, fit ya da veri yok."""
import math

import pytest

from astrai.core.verdict import CheckResult
from astrai.microlens.fit import PSPLFit
from astrai.microlens.schema import MLClass
from astrai.microlens.vetting import (ANOMALY_MIN_RUN, ANOMALY_PROB, EVENT_DCHI2, MLStatus,
                                      decide_microlens, microlens_checks)

FORBIDDEN = ("gezegen bulundu", "onay", "confirmed")


def mkfit(tE=10.0, fs=1.0, dchi2=500.0, converged=True):
    return PSPLFit(t0=100.0, u0=0.1, tE=tE, fs=fs, fb=0.0, chi2=1000.0,
                   chi2_flat=1000.0 + dchi2, dof=990, converged=converged)


def mkfeats(**kw):
    f = {"peak_coverage": 1.0, "near_edge": False, "max_resid_run": 0,
         "n_event_points": 50, "chi2_dof": 1.0}
    f.update(kw)
    return f


def mkprobs(single=0.9, planet=0.0, variable=0.0, binary=None):
    p = {MLClass.SINGLE_LENS: single, MLClass.PLANETARY_ANOMALY: planet,
         MLClass.VARIABLE_OR_ARTIFACT: variable}
    if binary is not None:
        p[MLClass.BINARY_STAR] = binary
    return p


def status(fit=None, feats=None, probs=None):
    return decide_microlens(fit or mkfit(), feats or mkfeats(), probs or mkprobs())["status"]


def test_no_event_small_delta_chi2():
    assert status(fit=mkfit(dchi2=EVENT_DCHI2 - 1)) is MLStatus.NO_EVENT


def test_no_event_not_converged():
    assert status(fit=mkfit(converged=False)) is MLStatus.NO_EVENT


def test_gate_is_absolute_not_per_dof():
    big = mkfit(dchi2=EVENT_DCHI2 + 1)
    assert status(fit=big) is not MLStatus.NO_EVENT


def test_non_positive_source_flux_is_no_event_with_reason():
    out = decide_microlens(mkfit(fs=-0.5), mkfeats(), mkprobs(planet=0.9))
    assert out["status"] is MLStatus.NO_EVENT
    assert any("kaynak akısı" in r for r in out["reasons"])


def test_no_event_beats_variable():
    assert status(fit=mkfit(dchi2=1.0), probs=mkprobs(variable=0.9)) is MLStatus.NO_EVENT


def test_variable():
    assert status(probs=mkprobs(single=0.3, variable=0.6)) is MLStatus.VARIABLE


def test_variable_beats_artifact():
    s = status(feats=mkfeats(peak_coverage=0.1), probs=mkprobs(variable=0.7))
    assert s is MLStatus.VARIABLE


def test_low_coverage_artifact():
    assert status(feats=mkfeats(peak_coverage=0.1)) is MLStatus.ARTIFACT_SUSPECT


def test_season_edge_artifact():
    assert status(feats=mkfeats(near_edge=True)) is MLStatus.ARTIFACT_SUSPECT


def test_few_event_points_artifact():
    assert status(feats=mkfeats(n_event_points=4)) is MLStatus.ARTIFACT_SUSPECT


def test_gap_over_peak_never_anomaly():
    out = decide_microlens(mkfit(), mkfeats(peak_coverage=0.1, max_resid_run=10),
                           mkprobs(single=0.05, planet=0.9))
    assert out["status"] is MLStatus.ARTIFACT_SUSPECT
    assert any("Zirve kapsaması 0.10 < 0.3" in r for r in out["reasons"])


def test_single_cosmic_ray_never_anomaly():
    out = decide_microlens(mkfit(), mkfeats(n_event_points=1, max_resid_run=1),
                           mkprobs(single=0.05, planet=0.95))
    assert out["status"] is MLStatus.ARTIFACT_SUSPECT


def test_t0_outside_span_artifact():
    out = decide_microlens(mkfit(), mkfeats(near_edge=True, peak_coverage=0.0),
                           mkprobs(planet=0.9))
    assert out["status"] is MLStatus.ARTIFACT_SUSPECT


def test_anomaly_planet():
    s = status(feats=mkfeats(max_resid_run=ANOMALY_MIN_RUN), probs=mkprobs(single=0.2, planet=0.7))
    assert s is MLStatus.ANOMALY


def test_anomaly_sums_planet_and_binary():
    s = status(feats=mkfeats(max_resid_run=5), probs=mkprobs(single=0.2, planet=0.35, binary=0.35))
    assert s is MLStatus.ANOMALY


def test_high_prob_short_run_not_anomaly():
    p = mkprobs(single=0.1, planet=0.9)
    assert status(feats=mkfeats(max_resid_run=ANOMALY_MIN_RUN - 1), probs=p) is MLStatus.SINGLE_LENS
    assert status(fit=mkfit(tE=0.5), feats=mkfeats(max_resid_run=1), probs=p) is MLStatus.SHORT_EVENT


def test_tuned_anomaly_thresholds():
    assert (ANOMALY_MIN_RUN, ANOMALY_PROB) == (2, 0.68)


def test_run_two_with_high_prob_is_anomaly():
    s = status(feats=mkfeats(max_resid_run=2), probs=mkprobs(single=0.1, planet=0.9))
    assert s is MLStatus.ANOMALY


def test_run_one_never_anomaly_even_with_high_prob():
    # Tek aykırı nokta (kozmik ışın) max_resid_run = 1 üretir: olasılık ne olursa olsun anomali yok.
    out = decide_microlens(mkfit(), mkfeats(max_resid_run=1), mkprobs(single=0.01, planet=0.99))
    assert out["status"] is MLStatus.SINGLE_LENS
    assert any("ardışık artık 1 < 2" in r for r in out["reasons"])


def test_prob_below_threshold_not_anomaly():
    s = status(feats=mkfeats(max_resid_run=10), probs=mkprobs(single=0.45, planet=0.55))
    assert s is MLStatus.SINGLE_LENS


def test_low_coverage_beats_anomaly_at_run_two():
    s = status(feats=mkfeats(peak_coverage=0.2, max_resid_run=2), probs=mkprobs(single=0.05, planet=0.95))
    assert s is MLStatus.ARTIFACT_SUSPECT


def test_probs_without_binary_key():
    out = decide_microlens(mkfit(), mkfeats(max_resid_run=5), mkprobs(planet=0.7))
    assert set(out["probs"]) == {c.value for c in MLClass}
    assert out["probs"][MLClass.BINARY_STAR.value] == 0.0
    assert out["status"] is MLStatus.ANOMALY


def test_short_event():
    assert status(fit=mkfit(tE=0.8)) is MLStatus.SHORT_EVENT


def test_anomaly_beats_short():
    s = status(fit=mkfit(tE=0.8), feats=mkfeats(max_resid_run=6), probs=mkprobs(single=0.1, planet=0.8))
    assert s is MLStatus.ANOMALY


def test_single_lens():
    assert status() is MLStatus.SINGLE_LENS


def test_output_shape():
    out = decide_microlens(mkfit(), mkfeats(), mkprobs())
    assert out["status_tr"] == out["status"].tr and out["status_code"] == out["status"].code
    assert out["reasons"] and all(isinstance(r, str) for r in out["reasons"])
    assert [c["code"] for c in out["checks"]][:1] == ["event"]
    assert {"event", "variable", "coverage", "edge", "anomaly", "short"} <= {c["code"] for c in out["checks"]}


def test_nan_coverage_is_not_a_pass():
    s = status(feats=mkfeats(peak_coverage=math.nan))
    assert s is MLStatus.ARTIFACT_SUSPECT


def test_checks_event_fail_result():
    ch = {c.code: c for c in microlens_checks(mkfit(dchi2=1.0), mkfeats(), mkprobs())}
    assert ch["event"].result is CheckResult.FAIL


CASES = [
    dict(fit=mkfit(dchi2=1.0)),
    dict(fit=mkfit(fs=-1.0)),
    dict(probs=mkprobs(variable=0.9)),
    dict(feats=mkfeats(peak_coverage=0.1)),
    dict(feats=mkfeats(near_edge=True)),
    dict(feats=mkfeats(n_event_points=1, max_resid_run=1)),
    dict(feats=mkfeats(max_resid_run=6), probs=mkprobs(single=0.1, planet=0.8)),
    dict(fit=mkfit(tE=0.5)),
    dict(),
]


@pytest.mark.parametrize("kw", CASES)
def test_never_says_confirmed(kw):
    out = decide_microlens(kw.get("fit") or mkfit(), kw.get("feats") or mkfeats(),
                           kw.get("probs") or mkprobs())
    # Check.to_dict reason_tr taşımaz; gerekçe metinlerinin kaynağı Check nesneleri, hepsi taranır.
    checks = microlens_checks(kw.get("fit") or mkfit(), kw.get("feats") or mkfeats(),
                              kw.get("probs") or mkprobs())
    texts = [out["status_tr"], *out["reasons"], *(c.reason_tr for c in checks)]
    assert len(checks) == 7 and all(c.reason_tr for c in checks)
    for t in texts:
        assert not any(w in t.lower() for w in FORBIDDEN), t


# --- Tur 2: binned anomali kapısı -------------------------------------------------------------

def test_binned_gate_constant():
    from astrai.microlens.vetting import ANOMALY_MIN_BINNED_RUN

    assert ANOMALY_MIN_BINNED_RUN == 3


def test_binned_run_opens_rule_four_when_point_run_is_one():
    out = decide_microlens(mkfit(), mkfeats(max_resid_run=1, binned_run_1h=3),
                           mkprobs(single=0.1, planet=0.9))
    assert out["status"] is MLStatus.ANOMALY
    assert any("1 saatlik kutu" in r and "3 ≥ 3" in r for r in out["reasons"])


def test_binned_run_below_threshold_does_not_open():
    out = decide_microlens(mkfit(), mkfeats(max_resid_run=1, binned_run_1h=2),
                           mkprobs(single=0.1, planet=0.9))
    assert out["status"] is MLStatus.SINGLE_LENS
    assert any("ardışık artık 1 < 2" in r and "2 < 3" in r for r in out["reasons"])


def test_binned_run_needs_probability():
    s = status(feats=mkfeats(max_resid_run=0, binned_run_1h=10), probs=mkprobs(single=0.5, planet=0.5))
    assert s is MLStatus.SINGLE_LENS


@pytest.mark.parametrize("value", [None, math.nan, math.inf])
def test_missing_binned_feature_turns_branch_off(value):
    # v1 satırlarında alan yok: dal kapalı, eski davranış ve gerekçe metni aynen.
    feats = mkfeats(max_resid_run=1)
    if value is not None:
        feats["binned_run_1h"] = value
    out = decide_microlens(mkfit(), feats, mkprobs(single=0.01, planet=0.99))
    assert out["status"] is MLStatus.SINGLE_LENS


def test_artifact_gates_still_beat_binned_anomaly():
    out = decide_microlens(mkfit(), mkfeats(peak_coverage=0.1, max_resid_run=1, binned_run_1h=8),
                           mkprobs(single=0.05, planet=0.95))
    assert out["status"] is MLStatus.ARTIFACT_SUSPECT


def _flux_inject(lc, mask, k):
    import numpy as np

    from astrai.microlens.fit import MAG_ZP
    from astrai.microlens.schema import MLLightCurve

    flux = 10.0 ** (-0.4 * (lc.mag - MAG_ZP))
    sig = flux * lc.mag_err * 0.4 * np.log(10.0)
    return MLLightCurve(lc.event_id, lc.t, MAG_ZP - 2.5 * np.log10(flux + k * sig * mask),
                        lc.mag_err, lc.band)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cosmic_ray_cannot_pass_rule_four_end_to_end(seed):
    # Brief D: 100σ tek nokta, olasılık 0,99 olsa bile kural 4'ü geçemez.
    import numpy as np

    from astrai.microlens.features import extract
    from astrai.microlens.fit import fit_pspl
    from tests.microlens.synth_ml import make_pspl

    lc = make_pspl(u0=0.1, tE=20.0, seed=seed)
    one = np.zeros(len(lc.t))
    one[int(np.argmin(np.abs(lc.t - 41.7)))] = 1.0
    lc = _flux_inject(lc, one, 100.0)
    fit = fit_pspl(lc)
    feats = extract(lc, fit)
    assert feats["max_resid_run"] < ANOMALY_MIN_RUN and feats["binned_run_1h"] < 3
    out = decide_microlens(fit, feats, mkprobs(single=0.01, planet=0.99))
    assert out["status"] is not MLStatus.ANOMALY


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_four_hour_two_sigma_bump_passes_rule_four_end_to_end(seed):
    # Nokta başına +2σ, 4 saatlik tümsek: nokta dizisi kapısı kapalı kalabilir, binned dal açar.
    # (2 saatlik tümsek 1 saatlik kutularda en çok 2 tam kutu kaplar; bkz. test_features.)
    import numpy as np

    from astrai.microlens.features import extract
    from astrai.microlens.fit import fit_pspl
    from tests.microlens.synth_ml import make_pspl

    lc = make_pspl(u0=0.1, tE=20.0, seed=seed)
    box = ((lc.t >= 40.013) & (lc.t < 40.013 + 4 / 24)).astype(float)
    lc = _flux_inject(lc, box, 2.0)
    fit = fit_pspl(lc)
    feats = extract(lc, fit)
    out = decide_microlens(fit, feats, mkprobs(single=0.01, planet=0.99))
    assert feats["binned_run_1h"] >= 3
    assert out["status"] is MLStatus.ANOMALY


@pytest.mark.parametrize("binned", [2, 3])
def test_binned_reasons_never_say_confirmed(binned):
    out = decide_microlens(mkfit(), mkfeats(max_resid_run=1, binned_run_1h=binned),
                           mkprobs(single=0.1, planet=0.9))
    for t in [out["status_tr"], *out["reasons"]]:
        assert not any(w in t.lower() for w in FORBIDDEN), t


def test_planet_prob_between_old_and_new_threshold_not_anomaly():
    # 0,6 ≤ p < 0,68 bandı: Tur 3 öncesi ANOMALY olurdu, artık olmamalı.
    s = status(feats=mkfeats(max_resid_run=2), probs=mkprobs(single=0.35, planet=0.65))
    assert s is not MLStatus.ANOMALY


@pytest.mark.parametrize("run,binned", [(None, None), (None, 5.0), (math.nan, None), (3, None)])
def test_anomaly_reason_handles_missing_run(run, binned):
    """`max_resid_run` / `binned_run_1h` None ya da NaN: gerekçe metni hata vermeden yazılır."""
    feats = mkfeats(max_resid_run=run)
    if binned is not None:
        feats["binned_run_1h"] = binned
    reason = next(c.reason_tr for c in microlens_checks(mkfit(), feats, mkprobs(single=0.05, planet=0.95))
                  if c.code == "anomaly")
    if run is None or (isinstance(run, float) and math.isnan(run)):
        assert "ardışık artık hesaplanamadı" in reason
    else:
        assert "ardışık artık 3 ≥ 2" in reason


# --- İki ayrı olay kuralı (second.py) ---

SECOND = dict(t0=300.0, u0=0.5, tE=20.0, fs=0.6, dchi2=400.0, separation=200.0, peak_points=800, peak_observed=True,
              planet_vs_source=300.0)


def two(fit=None, feats=None, probs=None, **second):
    return decide_microlens(fit or mkfit(tE=0.5), feats or mkfeats(), probs or mkprobs(), {**SECOND, **second})


def test_short_event_with_a_separate_long_one_is_an_anomaly_candidate():
    out = two()
    assert out["status"] is MLStatus.ANOMALY
    assert "ikinci olay: Δχ² 400.0 ≥ 50" in out["reasons"][0]
    assert not any(w in out["reasons"][0].lower() for w in FORBIDDEN)


def test_without_a_search_the_old_rules_are_unchanged():
    out = decide_microlens(mkfit(tE=0.5), mkfeats(), mkprobs())
    assert out["status"] is MLStatus.SHORT_EVENT
    assert "second_event" not in [c["code"] for c in out["checks"]]


@pytest.mark.parametrize("value", [9.9, -500.0, None])
def test_binary_source_that_fits_as_well_is_not_a_planet(value):
    out = two(planet_vs_source=value)
    assert out["status"] is MLStatus.SHORT_EVENT
    assert "çift kaynak dışlanmadı" in out["reasons"][-1]


@pytest.mark.parametrize("change", [dict(dchi2=49.9), dict(tE=2.8), dict(dchi2=None), dict(tE=float("nan"))])
def test_weak_or_similar_second_event_changes_nothing(change):
    assert two(**change)["status"] is MLStatus.SHORT_EVENT


def test_short_event_seen_in_too_few_points_does_not_count():
    """Kısa "olay" birkaç parlak noktaysa (kozmik ışın) uzun tek mercek gezegen sayılmaz."""
    assert two(feats=mkfeats(n_event_points=4))["status"] is MLStatus.ARTIFACT_SUSPECT
    long_first = dict(fit=mkfit(tE=20.0), tE=0.3)
    assert two(**long_first, peak_points=4)["status"] is MLStatus.SINGLE_LENS
    assert two(**long_first, peak_points=5)["status"] is MLStatus.ANOMALY


def test_poorly_covered_long_event_does_not_hide_the_second_one():
    feats = mkfeats(peak_coverage=0.1)
    assert two(fit=mkfit(tE=20.0), feats=feats, tE=0.3)["status"] is MLStatus.ANOMALY


def test_variable_star_and_missing_event_come_first():
    assert two(probs=mkprobs(single=0.1, variable=0.9))["status"] is MLStatus.VARIABLE
    assert two(fit=mkfit(tE=0.5, dchi2=10.0))["status"] is MLStatus.NO_EVENT
