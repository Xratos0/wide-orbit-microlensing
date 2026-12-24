"""Kural tabanlı mikromercek statüsü (`core.Check` tabanlı).

Öncelik `decide_microlens` içinde uygulanır: olay yok > değişen yıldız > iki ayrı olay (anomali adayı) >
artefakt şüphesi > anomali adayı > kısa olay > tek mercek. Metinler nesneldir: ölçüm + eşik + kural.
"""
import math
from enum import Enum

from astrai.core.verdict import Check, CheckResult, Effect
from astrai.microlens.fit import PSPLFit
from astrai.microlens.schema import MLClass

# Başlangıç eşikleri: yalnızca dev'de ayarlanır.
EVENT_DCHI2 = 50.0
VARIABLE_PROB = 0.5
# ANOMALY_PROB / ANOMALY_MIN_RUN dev'de ayarlandı (gerekçe ve ölçümler:
# benchmark/microlens_dev_log.md, "Tur 1" ve "Tur 3"). run = 1 (tek aykırı nokta / kozmik ışın) anomali olmaz.
ANOMALY_PROB = 0.68
ANOMALY_MIN_RUN = 2
# Tur 2: kural 4'ün ikinci kapı dalı — 1 saatlik kutularda ardışık |z| > 3 dizisi (özniteliğin
# tanımı features._v2_features). Başlangıç değeri; yalnız yeni ağır geçişten sonra dev'de
# ayarlanır. Öznitelik yoksa (sürüm 1 satırları) ya da sonlu değilse dal kapalıdır.
ANOMALY_MIN_BINNED_RUN = 3
SHORT_TE_DAYS = 2.0
# İki ayrı olay kuralı (second.py): eğride iki anlamlı mercek olayı varsa ve sürelerinin karesi oranı (tE ∝ √kütle)
# gezegen kütle oranı düzeyindeyse anomali adayıdır. Eşikler bu kural için ayarlanmadı: Δχ² ve nokta sınırı
# yukarıdakiler, 0,03 ise RTModel'in gezegen tanımı (Bozza 2024). Ölçümler: benchmark/microlens_dev_log.md, "İkinci olay".
SECOND_MAX_MASS_RATIO = 0.03
# Çift kaynak (tek mercek, iki yıldız) aynı görünümü verir: gezegen modeli en az bu kadar daha iyi uymalı.
SECOND_MIN_DCHI2_VS_SOURCE = 10.0
MIN_PEAK_COVERAGE = 0.3
MIN_EVENT_POINTS = 5


class MLStatus(Enum):
    NO_EVENT = ("no_event", "OLAY YOK")
    VARIABLE = ("variable", "DEĞİŞEN YILDIZ")
    ARTIFACT_SUSPECT = ("artifact_suspect", "ARTEFAKT ŞÜPHESİ")
    SINGLE_LENS = ("single_lens", "TEK MERCEK")
    SHORT_EVENT = ("short_event", "KISA OLAY ADAYI")
    ANOMALY = ("anomaly", "ANOMALİ ADAYI")

    @property
    def code(self) -> str:
        return self.value[0]

    @property
    def tr(self) -> str:
        return self.value[1]


def _finite(x) -> bool:
    return x is not None and math.isfinite(float(x))


def _event_state(fit: PSPLFit) -> tuple[bool, str]:
    """(olay var mı, gerekçe)."""
    if not fit.converged:
        return False, "Fit yakınsamadı: olay yok kabul edildi."
    d = fit.delta_chi2
    if not _finite(d) or d < EVENT_DCHI2:
        return False, f"Δχ² {d:.1f} < {EVENT_DCHI2:g}: düz eğriden ayırt edilebilir olay yok."
    if not _finite(fit.fs) or fit.fs <= 0:
        return False, (f"Fitin kaynak akısı {fit.fs:.3g} ≤ 0 (sönümlenme): "
                       "pozitif büyütülmüş akı yok, olay değil.")
    return True, f"Δχ² {d:.1f} ≥ {EVENT_DCHI2:g}: olay var."


def _probs(probs: dict[MLClass, float]) -> dict[MLClass, float]:
    return {c: float(probs.get(c, 0.0)) for c in MLClass}


def _second_check(fit: PSPLFit, feats: dict, second: dict) -> Check:
    """İki ayrı olay kuralı. FAIL = koşul sağlandı (anomali kuralındaki gibi; kusur değildir)."""
    d, te2 = second.get("dchi2"), second.get("tE")
    if not (_finite(d) and _finite(te2) and _finite(fit.tE) and te2 > 0 and fit.tE > 0):
        return Check("second_event", CheckResult.PASS, Effect.INFO, value=None, threshold=SECOND_MAX_MASS_RATIO,
                     unit="oran", reason_tr="Ayrı ikinci olay hesaplanamadı.")
    ratio = (min(fit.tE, te2) / max(fit.tE, te2)) ** 2
    n_short = feats.get("n_event_points") if fit.tE < te2 else second.get("peak_points")
    n_short = float(n_short) if _finite(n_short) else 0.0
    head = f"İlk olaydan {second['separation']:.1f} gün uzakta ikinci olay: Δχ² {d:.1f}"
    if d < EVENT_DCHI2:
        hit, why = False, f"{head} < {EVENT_DCHI2:g}, anlamlı değil."
    elif ratio >= SECOND_MAX_MASS_RATIO:
        hit, why = False, f"{head}; süre oranının karesi {ratio:.3f} ≥ {SECOND_MAX_MASS_RATIO:g}, gezegen ölçütü sağlanmadı."
    elif n_short < MIN_EVENT_POINTS:
        hit, why = False, (f"{head}; kısa olayda {n_short:g} nokta < {MIN_EVENT_POINTS}, gezegen ölçütü "
                           "değerlendirilmedi.")
    elif not (_finite(second.get("planet_vs_source")) and second["planet_vs_source"] >= SECOND_MIN_DCHI2_VS_SOURCE):
        c = second.get("planet_vs_source")
        hit, why = False, (f"{head}; gezegen modelinin çift kaynak modeline üstünlüğü Δχ² "
                           f"{f'{c:.1f}' if _finite(c) else 'hesaplanamadı'} (sınır ≥ {SECOND_MIN_DCHI2_VS_SOURCE:g}): "
                           "çift kaynak dışlanmadı.")
    else:
        hit, why = True, (f"{head} ≥ {EVENT_DCHI2:g}; çift kaynak modeline üstünlük Δχ² "
                          f"{second['planet_vs_source']:.1f} ≥ {SECOND_MIN_DCHI2_VS_SOURCE:g}; süre oranının karesi {ratio:.2g} < {SECOND_MAX_MASS_RATIO:g} ve "
                          f"kısa olayda {n_short:g} nokta ≥ {MIN_EVENT_POINTS}: anomali adayı.")
    return Check("second_event", CheckResult.FAIL if hit else CheckResult.PASS, Effect.INFO, value=ratio,
                 threshold=SECOND_MAX_MASS_RATIO, unit="oran", reason_tr=why)


def microlens_checks(fit: PSPLFit, feats: dict, probs: dict[MLClass, float], second: dict | None = None) -> list[Check]:
    """second: SecondEvent.to_dict(); None ise (eski satırlar, aranmamış) iki olay kuralı hiç uygulanmaz."""
    p = _probs(probs)
    P, F = CheckResult.PASS, CheckResult.FAIL
    ok, ev_reason = _event_state(fit)
    d = fit.delta_chi2

    p_var = p[MLClass.VARIABLE_OR_ARTIFACT]
    var_fail = p_var >= VARIABLE_PROB

    cov = feats.get("peak_coverage", math.nan)
    cov_fail = not (_finite(cov) and cov >= MIN_PEAK_COVERAGE)

    edge = bool(feats.get("near_edge", False))

    n_ev = feats.get("n_event_points", math.nan)
    pts_fail = not (_finite(n_ev) and n_ev >= MIN_EVENT_POINTS)

    p_anom = p[MLClass.PLANETARY_ANOMALY] + p[MLClass.BINARY_STAR]
    run = feats.get("max_resid_run", 0)
    run_ok = _finite(run) and run >= ANOMALY_MIN_RUN
    binned = feats.get("binned_run_1h")
    has_binned = _finite(binned)
    binned_ok = has_binned and binned >= ANOMALY_MIN_BINNED_RUN
    # Gerekçe metinleri için: None / sonlu olmayan değer biçimlendirmede hata vermesin.
    run_txt = f"{float(run):g}" if _finite(run) else "hesaplanamadı"
    binned_txt = f"{float(binned):g}" if has_binned else "hesaplanamadı"
    anom_fail = p_anom >= ANOMALY_PROB and (run_ok or binned_ok)
    if anom_fail and run_ok:
        anom_reason = (f"Anomali olasılığı {p_anom:.2f} ≥ {ANOMALY_PROB:g} ve ardışık artık "
                       f"{run_txt} ≥ {ANOMALY_MIN_RUN}: anomali adayı.")
    elif anom_fail:
        anom_reason = (f"Anomali olasılığı {p_anom:.2f} ≥ {ANOMALY_PROB:g} ve 1 saatlik kutularda "
                       f"ardışık sapma dizisi {binned_txt} ≥ {ANOMALY_MIN_BINNED_RUN} (ardışık artık "
                       f"{run_txt}): anomali adayı.")
    elif p_anom >= ANOMALY_PROB and has_binned:
        anom_reason = (f"Anomali olasılığı {p_anom:.2f} ≥ {ANOMALY_PROB:g} ama ardışık artık "
                       f"{run_txt} < {ANOMALY_MIN_RUN} ve 1 saatlik kutularda ardışık sapma dizisi "
                       f"{binned_txt} < {ANOMALY_MIN_BINNED_RUN}: anomali koşulu sağlanmadı.")
    elif p_anom >= ANOMALY_PROB:
        anom_reason = (f"Anomali olasılığı {p_anom:.2f} ≥ {ANOMALY_PROB:g} ama ardışık artık "
                       f"{run_txt} < {ANOMALY_MIN_RUN}: anomali koşulu sağlanmadı.")
    else:
        anom_reason = f"Anomali olasılığı {p_anom:.2f} < {ANOMALY_PROB:g}: anomali koşulu sağlanmadı."

    short_fail = _finite(fit.tE) and fit.tE < SHORT_TE_DAYS

    checks = [
        Check("event", P if ok else F, Effect.FP, value=d, threshold=EVENT_DCHI2, unit="Δχ²",
              reason_tr=ev_reason),
        Check("variable", F if var_fail else P, Effect.FP, value=p_var, threshold=VARIABLE_PROB,
              unit="olasılık",
              reason_tr=(f"Değişen yıldız/artefakt olasılığı {p_var:.2f} "
                         f"{'≥' if var_fail else '<'} {VARIABLE_PROB:g}.")),
        Check("coverage", F if cov_fail else P, Effect.SUSPECT,
              value=float(cov) if _finite(cov) else None, threshold=MIN_PEAK_COVERAGE, unit="oran",
              reason_tr=(f"Zirve kapsaması {cov:.2f} < {MIN_PEAK_COVERAGE:g}: zirve gözlenmemiş, "
                         "anomali değerlendirilmedi." if cov_fail and _finite(cov) else
                         "Zirve kapsaması hesaplanamadı: anomali değerlendirilmedi." if cov_fail else
                         f"Zirve kapsaması {cov:.2f} ≥ {MIN_PEAK_COVERAGE:g}.")),
        Check("edge", F if edge else P, Effect.SUSPECT, value=float(edge), threshold=0, unit="bayrak",
              reason_tr=("Olay sezon kenarında: zirve zamanı veri aralığının ucunda ya da dışında."
                         if edge else "Olay sezon kenarında değil.")),
        Check("event_points", F if pts_fail else P, Effect.SUSPECT,
              value=float(n_ev) if _finite(n_ev) else None, threshold=MIN_EVENT_POINTS, unit="nokta",
              reason_tr=(f"Olay içi nokta sayısı {n_ev:g} < {MIN_EVENT_POINTS}: olay tek ya da birkaç "
                         "noktaya dayanıyor." if pts_fail and _finite(n_ev) else
                         "Olay içi nokta sayısı hesaplanamadı." if pts_fail else
                         f"Olay içi nokta sayısı {n_ev:g} ≥ {MIN_EVENT_POINTS}.")),
        Check("anomaly", F if anom_fail else P, Effect.INFO, value=p_anom, threshold=ANOMALY_PROB,
              unit="olasılık", reason_tr=anom_reason),
        Check("short", F if short_fail else P, Effect.INFO,
              value=float(fit.tE) if _finite(fit.tE) else None, threshold=SHORT_TE_DAYS, unit="gün",
              reason_tr=(f"tE {fit.tE:.2f} gün < {SHORT_TE_DAYS:g} gün: kısa olay." if short_fail
                         else f"tE {fit.tE:.2f} gün ≥ {SHORT_TE_DAYS:g} gün.")),
    ]
    if second is not None:
        checks.append(_second_check(fit, feats, second))
    return checks


def decide_microlens(fit: PSPLFit, feats: dict, probs: dict[MLClass, float], second: dict | None = None) -> dict:
    checks = microlens_checks(fit, feats, probs, second)
    by = {c.code: c for c in checks}
    failed = lambda code: by[code].result is CheckResult.FAIL  # noqa: E731

    if failed("event"):
        status, reasons = MLStatus.NO_EVENT, [by["event"].reason_tr]
    elif failed("variable"):
        status = MLStatus.VARIABLE
        reasons = [by["variable"].reason_tr + " Kural: değişen yıldız."]
    elif "second_event" in by and failed("second_event"):
        # Kapsama ve sezon kenarı kapılarından önce: kanıt ilk zirvenin biçimi değil, iki olayın ayrı ayrı varlığıdır.
        status, reasons = MLStatus.ANOMALY, [by["second_event"].reason_tr]
    elif failed("coverage") or failed("edge") or failed("event_points"):
        status = MLStatus.ARTIFACT_SUSPECT
        reasons = [by[c].reason_tr for c in ("coverage", "edge", "event_points") if failed(c)]
        reasons.append("Kural: kapsama, sezon kenarı ya da olay içi nokta yetersiz; anomali denmez.")
    elif failed("anomaly"):
        status, reasons = MLStatus.ANOMALY, [by["anomaly"].reason_tr]
    elif failed("short"):
        status, reasons = MLStatus.SHORT_EVENT, [by["short"].reason_tr]
    else:
        status = MLStatus.SINGLE_LENS
        reasons = [by["anomaly"].reason_tr, by["short"].reason_tr,
                   "Kural: koşulların hiçbiri sağlanmadı, tek mercek modeli ile uyumlu."]
    if "second_event" in by and not failed("second_event") and _finite(second.get("dchi2")) and second["dchi2"] >= EVENT_DCHI2:
        reasons.append(by["second_event"].reason_tr)  # ikinci olay var ama gezegen koşulu sağlanmadı: kullanıcı görsün

    p = _probs(probs)
    return {"status": status, "status_tr": status.tr, "status_code": status.code,
            "reasons": reasons, "checks": [c.to_dict() for c in checks],
            "probs": {c.value: p[c] for c in MLClass}}
