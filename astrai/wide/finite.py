"""Sonlu kaynak denetimi: BAĞLI GEZEGEN ADAYI'ndaki sapmayı kaynağın boyutu tek başına açıklıyor mu?

Mercek kaynağın önünden geçince tepe yassılaşır; nokta kaynaklı tek mercek (PSPL) oturması bunu gezegen sapması gibi gösterir. Burada adaya
kaynağın yarıçapı (rho) serbest tek mercek oturtulur (kenar kararması iki sabit değerle: 0 ve 0,4). Büyütme: VBMicrolensing (Bozza).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

FINITE = "SONLU KAYNAKLI TEK MERCEK"
LIMB = (0.0, 0.4)
_V: dict = {}


def _vbm():
    if not _V:
        import VBMicrolensing
        v = VBMicrolensing.VBMicrolensing()
        v.RelTol, v.Tol = 1e-4, 1e-4
        _V["v"] = v
    return _V["v"]


def _solve(f, s, a):
    """Kaynak akısı ve karışım doğrusal; artık (kaynak akısı negatif olamaz)."""
    w, x = 1 / s ** 2, a - 1
    sw, sx, sy, sxx, sxy = w.sum(), (w * x).sum(), (w * f).sum(), (w * x * x).sum(), (w * x * f).sum()
    d = sw * sxx - sx * sx
    fs = max((sw * sxy - sx * sy) / d, 0.0) if d > 0 else 0.0
    return (f - fs * x - (sy - fs * sx) / sw) / s


def espl_fit(t, mag, err, fit: dict) -> dict:
    """fit: PSPL çözümü (t0, u0, tE). Dönen: en iyi sonlu kaynak χ²'si, aynı akı modeliyle PSPL χ²'si, parametreler."""
    t, mag, err = (np.asarray(x, float) for x in (t, mag, err))
    f = 10 ** (-0.4 * (mag - np.median(mag)))
    s = np.maximum(f * err * 0.921034, 1e-9)
    v = _vbm()
    t0, u0, te = float(fit["t0"]), min(max(abs(float(fit["u0"])), 1e-3), 3.0), max(float(fit["tE"]), 0.02)
    near = np.abs(t - t0) < 12 * te + 1  # uzakta büyütme 1; hesap yakında yapılır

    def model(p):
        a = np.ones(len(t))
        a[near] = np.array(v.ESPLLightCurve([p[0], p[1], p[2], p[3]], t[near])[0])
        return a

    def res(p):
        try:
            r = _solve(f, s, model(p))
        except Exception:  # noqa: BLE001
            return np.full(len(t), 1e3)
        return r if np.isfinite(r).all() else np.full(len(t), 1e3)

    lo = [math.log(1e-4), math.log(max(te / 8, 0.01)), t0 - te - 0.2, math.log(1e-4)]
    hi = [math.log(5.0), math.log(te * 8), t0 + te + 0.2, math.log(5.0)]
    scale = [0.3, 0.2, 0.05 * te, 0.3]
    v.a1 = 0.0
    chi_p = float((res([math.log(u0), math.log(te), t0, math.log(1e-4)]) ** 2).sum())
    best = (math.inf, None, 0.0)
    for a1 in LIMB:
        v.a1 = a1
        for u, rho in ((u0, 0.5 * u0), (u0, 1.2 * u0), (0.3 * u0, u0), (max(0.05 * u0, 1e-3), 1.5 * u0)):
            x0 = np.clip([math.log(u), math.log(te), t0, math.log(max(rho, 1.1e-4))], np.array(lo) + 1e-6, np.array(hi) - 1e-6)
            try:
                r = least_squares(res, x0, bounds=(lo, hi), x_scale=scale, max_nfev=25, diff_step=1e-4)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if 2 * r.cost < best[0]:
                best = (2 * r.cost, r.x, a1)
    v.a1 = 0.0
    if best[1] is None:
        return {"fin_chi2": math.nan, "fin_pspl": chi_p, "n": len(t)}
    p = best[1]
    return {"fin_chi2": float(best[0]), "fin_pspl": chi_p, "n": len(t), "fin_u0": math.exp(p[0]), "fin_tE": math.exp(p[1]), "fin_t0": float(p[2]),
            "fin_rho": math.exp(p[3]), "fin_a1": best[2]}


MIN_TE, MAX_Z, MIN_GAIN, MIN_SHARE = 2.0, 5.0, 200.0, 0.8


def is_finite_source(r: dict) -> bool:
    """Sonlu kaynak PSPL artığının neredeyse tamamını kaldırıyor, geriye anlamlı sapma kalmıyor ve olay kısa değilse.

    Kısa olaylar (tE < 2 gün) dışarıda: gezegenin kendi tepesinde de kaynak büyük görünür, denetim gerçek gezegeni silerdi.
    """
    if not np.isfinite(r.get("fin_chi2", math.nan)) or "fin_tE" not in r:
        return False
    n, gain, excess = r["n"], r["fin_pspl"] - r["fin_chi2"], r["fin_pspl"] - r["n"]
    return bool(r["fin_tE"] >= MIN_TE and (r["fin_chi2"] - n) / math.sqrt(2 * n) < MAX_Z and gain > MIN_GAIN and gain > MIN_SHARE * excess)


def apply(tiers, rows: list[dict | None]) -> np.ndarray:
    """Yalnız BAĞLI GEZEGEN ADAYI etiketine dokunur. rows: `espl_fit` çıktısı; oturtulmamış olay için None."""
    from astrai.wide import triage as T
    t = np.asarray(tiers, dtype=object).copy()
    for i, r in enumerate(rows):
        if t[i] == T.BOUND and r is not None and is_finite_source(r):
            t[i] = FINITE
    return t
