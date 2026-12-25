"""Tek parlama mı, mercek mi: en belirgin tepenin ham kadansta üç biçimle karşılaştırılması.

- simetrik: PSPL ya da genelleştirilmiş üstel tepe (düz tepeli sonlu kaynak olaylarını da karşılar), iyi olanı
- parlama: Gauss yükseliş, çift üstel sönüş (Davenport 2014 biçimi)
- ters parlama: aynı biçimin zamanda ters çevrilmişi; gerçek parlama yalnız düz yönde iyi uyar, mercek iki yönde aynıdır
Yalnız t / kadir / hata okunur.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

NAMES = ["fl_dchi2", "fl_direction", "fl_rchi2_sym", "fl_rchi2_flare", "fl_log_fwhm", "fl_log_rise_decay", "fl_log_amp",
         "fl_log_snr", "fl_log_npts", "fl_half_ratio", "fl_log_beta"]
MAX_POINTS = 240


def _slog(x: float) -> float:
    return math.copysign(math.log10(1.0 + abs(x)), x)


def _linear(shape, f, w):
    """Verilen biçim için en iyi genlik (>= 0) ve taban; ağırlıklı artıklar."""
    sw, sx, sy = w.sum(), (w * shape).sum(), (w * f).sum()
    sxx, sxy = (w * shape * shape).sum(), (w * shape * f).sum()
    det = sw * sxx - sx * sx
    a = max((sw * sxy - sx * sy) / det, 0.0) if det > 1e-12 * sw * max(sxx, 1e-300) else 0.0
    return (f - a * shape - (sy - a * sx) / sw) * np.sqrt(w)


def _pspl(p, t):
    u2 = math.exp(2 * p[2]) + ((t - p[0]) / math.exp(p[1])) ** 2
    return (u2 + 2) / np.sqrt(u2 * (u2 + 4)) - 1


def _bell(p, t):
    return np.exp(-np.minimum(np.abs((t - p[0]) / math.exp(p[1])) ** math.exp(p[2]), 60.0))


def _flare(p, t):
    d = t - p[0]
    rise = np.exp(-0.5 * np.minimum((d / math.exp(p[1])) ** 2, 120.0))
    x, tf = np.maximum(d, 0.0), math.exp(p[2])
    return np.where(d < 0, rise, 0.68 * np.exp(-np.minimum(x / tf, 60.0)) + 0.32 * np.exp(-np.minimum(x / (tf * math.exp(p[3])), 60.0)))


def _best(model, starts, t, f, w, lo, hi):
    best = None
    for s in starts:
        try:
            r = least_squares(lambda p: _linear(model(p, t), f, w), np.clip(s, np.add(lo, 1e-6), np.subtract(hi, 1e-6)), bounds=(lo, hi),
                              x_scale=[max(abs(hi[0] - lo[0]) / 20, 1e-3)] + [1.0] * (len(s) - 1), max_nfev=60)
        except (ValueError, FloatingPointError):
            continue
        if best is None or r.cost < best.cost:
            best = r
    return (2 * best.cost, best.x) if best is not None else (float("inf"), None)


def flare_features(t, mag, err) -> dict[str, float]:
    out = dict.fromkeys(NAMES, 0.0)
    t, mag, err = (np.asarray(x, float) for x in (t, mag, err))
    if len(t) < 50:
        return out
    f = 10.0 ** (-0.4 * (mag - np.median(mag)))
    s = np.maximum(f * err * 0.921034, 1e-9)
    # En belirgin tepe: ardışık 3 noktanın ortalaması (arası en çok 0,1 gün)
    y = (f - 1.0) / s
    k = (y[:-2] + y[1:-1] + y[2:]) / math.sqrt(3)
    k[(t[2:] - t[:-2]) > 0.1] = -np.inf
    i = int(np.argmax(k)) + 1
    snr, m3 = float(k[i - 1]), np.r_[f[0], (f[:-2] + f[1:-1] + f[2:]) / 3, f[-1]]
    if not math.isfinite(snr) or snr <= 0:
        return out
    near = np.abs(t - t[i]) < 40.0
    a0 = int(np.flatnonzero(near)[0])
    tt, mm = t[near], m3[near]
    j = i - a0
    base = 1.0
    half = base + 0.5 * (mm[j] - base)
    a = j
    while a > 0 and mm[a] > half:
        a -= 1
    b = j
    while b < len(mm) - 1 and mm[b] > half:
        b += 1
    left, right = max(tt[j] - tt[a], 0.004), max(tt[b] - tt[j], 0.004)
    fw = left + right
    use = (t > t[i] - max(4 * fw, 0.25)) & (t < t[i] + max(8 * fw, 0.5))
    tw, fwin, w = t[use], f[use], 1.0 / s[use] ** 2
    if len(tw) > MAX_POINTS:
        idx = np.floor((tw - tw[0]) / (tw[-1] - tw[0] + 1e-9) * MAX_POINTS).astype(int)
        first = np.flatnonzero(np.r_[True, np.diff(idx) > 0])
        sw = np.add.reduceat(w, first)
        tw, fwin, w = np.add.reduceat(w * tw, first) / sw, np.add.reduceat(w * fwin, first) / sw, sw
    if len(tw) < 12:
        return out
    x = tw - t[i]
    lf = math.log(fw)
    span = max(1.5 * fw, 0.03)
    lo3, hi3 = [-span, lf - 4, -5.0], [span, lf + 3.5, 1.5]
    c1, _ = _best(_pspl, [[0, lf, -0.5], [0, lf + 1.0, -2.0]], x, fwin, w, lo3, hi3)
    c2, pb = _best(_bell, [[0, lf - 0.6, 0.7], [0, lf - 0.6, 1.6]], x, fwin, w, [-span, lf - 4, -0.7], [span, lf + 2, 2.5])
    lo4, hi4 = [-span, math.log(0.001), math.log(0.004), 0.3], [span, max(lf + 1, -3.0), max(lf + 2, -2.0), 2.3]
    st = [[0, math.log(max(left / 1.2, 0.002)), math.log(max(right, 0.006)), 1.2],
          [-0.3 * fw, math.log(max(0.2 * fw, 0.002)), math.log(max(0.8 * fw, 0.006)), 1.0]]
    c3, pf = _best(_flare, st, x, fwin, w, lo4, hi4)
    c4, _ = _best(lambda p, z: _flare(p, -z), st, x, fwin, w, lo4, hi4)
    n = max(len(tw) - 5, 1)
    if pf is None or not all(map(math.isfinite, (min(c1, c2), c3, c4))):
        return out
    sym = min(c1, c2)
    out.update(fl_dchi2=_slog(sym - c3), fl_direction=_slog(c4 - c3), fl_rchi2_sym=math.log10(max(sym / n, 1e-2)),
               fl_rchi2_flare=math.log10(max(c3 / n, 1e-2)), fl_log_fwhm=math.log10(fw), fl_log_rise_decay=float(pf[1] - pf[2]) / math.log(10),
               fl_log_amp=math.log10(max(mm[j] - base, 1e-4)), fl_log_snr=math.log10(max(snr, 0.1)),
               fl_log_npts=math.log10(1 + int((np.abs(x) < fw).sum())), fl_half_ratio=math.log10(left / right),
               fl_log_beta=float(pb[2]) / math.log(10) if pb is not None else 0.0)
    return {q: (float(v) if math.isfinite(v) else 0.0) for q, v in out.items()}
