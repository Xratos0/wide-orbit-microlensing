"""Işık eğrisi şekil ölçüleri: gezegen sinyalini çift yıldız merceğinden ve patlayan yıldızdan ayırmak için.

Hepsi görelidir (taban akısına, tepeye ya da fitin süresine oran); mutlak kadir, nokta sayısı ve gözlem süresi kullanılmaz.
Yalnız t / kadir / hata okunur.
"""
from __future__ import annotations

import math

import numpy as np

from astrai.microlens.fit import MAG_ZP, PSPLFit, _magnification

BIN_DAYS = 0.25
FINE_DAYS = 1.0 / 24.0
CLUSTER_Z, RESID_Z = 5.0, 4.0
NAMES = ["n_outburst", "main_share", "log_rise_fall", "w80_50", "w50_20", "log_resid_share", "max_resid_amp",
         "min_resid_amp", "log_resid_days", "log_resid_tE", "n_peaks", "dip_share", "amp_mag", "max_slope",
         "sec_log_dchi2", "sec_log_time_ratio", "sec_planet_vs_source", "sec_height_ratio"]


def _bin(t, f, w, width):
    k = np.floor((t - t[0]) / width).astype(np.int64)
    first = np.flatnonzero(np.r_[True, np.diff(k) > 0])
    sw = np.add.reduceat(w, first)
    return np.add.reduceat(w * t, first) / sw, np.add.reduceat(w * f, first) / sw, sw


def _runs(mask) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _slog(x: float) -> float:
    """İşaretli log10(1 + |x|)."""
    return math.copysign(math.log10(1.0 + abs(x)), x) if math.isfinite(x) else 0.0


def _crossings(t, y, i, level) -> tuple[float, float]:
    """Tepeden (i) iki yana, düzeyin altına ilk inişe kadar geçen süreler (gün)."""
    a = i
    while a > 0 and y[a] > level:
        a -= 1
    b = i
    while b < len(y) - 1 and y[b] > level:
        b += 1
    return max(t[i] - t[a], 0.0), max(t[b] - t[i], 0.0)


def shape_features(t, mag, err, fit: PSPLFit, second: dict | None) -> dict[str, float]:
    out = dict.fromkeys(NAMES, 0.0)
    t, mag, err = (np.asarray(x, float) for x in (t, mag, err))
    if len(t) < 50:
        return out
    f = 10.0 ** (-0.4 * (mag - MAG_ZP))
    w = 1.0 / np.maximum(f * err * 0.921034, 1e-12) ** 2
    base = float(np.median(f))
    f, w = f / base, w * base * base
    tb, fb, wb = _bin(t, f, w, BIN_DAYS)
    lo = float(np.median(fb[fb <= np.median(fb)])) if len(fb) > 4 else 1.0
    y = fb - lo
    z = y * np.sqrt(wb)
    exc = np.where(z > CLUSTER_Z, z * z, 0.0)
    i = int(np.argmax(np.where(z > CLUSTER_Z, y, -np.inf))) if exc.any() else int(np.argmax(z))
    peak = float(y[i])
    if peak <= 0:
        return out
    out["amp_mag"] = 2.5 * math.log10(1.0 + peak)
    # Ayrı patlamalar: aralarında 5 günden uzun sönük bölüm olan parlak diziler
    groups = []
    for a, b in _runs((z > CLUSTER_Z) & (y > 0.1 * peak)):
        if b - a < 2:
            continue
        if groups and tb[a] - tb[groups[-1][1] - 1] < 5.0:
            groups[-1] = (groups[-1][0], b)
        else:
            groups.append((a, b))
    out["n_outburst"] = math.log2(1 + len(groups))
    tot = float(exc.sum())
    main = [g for g in groups if g[0] <= i < g[1]]
    out["main_share"] = float(exc[main[0][0]:main[0][1]].sum()) / tot if main and tot > 0 else 0.0
    # Tepe biçimi: ince kutuda (kısa olaylar için) ya da kaba kutuda
    near = np.abs(t - tb[i]) < 3.0
    tf, ff, wf = _bin(t[near], f[near], w[near], FINE_DAYS) if near.sum() > 10 else (tb, fb, wb)
    j = int(np.argmax(ff - lo))
    fine_half = _crossings(tf, ff - lo, j, 0.5 * (ff[j] - lo))
    use = (tf, ff - lo, j) if sum(fine_half) < 2.0 else (tb, y, i)
    c = {lv: _crossings(*use, lv * use[1][use[2]]) for lv in (0.8, 0.5, 0.2)}
    wd = {k: max(sum(v), 1e-3) for k, v in c.items()}
    out["w80_50"], out["w50_20"] = min(wd[0.8] / wd[0.5], 1.5), min(wd[0.5] / wd[0.2], 1.5)
    out["log_rise_fall"] = math.log10((c[0.2][0] + 0.02) / (c[0.2][1] + 0.02))
    out["dip_share"] = min(max(-float(np.min(y[z < -CLUSTER_Z])) / peak if (z < -CLUSTER_Z).any() else 0.0, 0.0), 5.0)
    # PSPL'in açıklamadığı kısım
    if fit.converged and fit.fs > 0 and fit.delta_chi2 > 0:
        model = (fit.fs * _magnification(t, fit.t0, fit.u0, fit.tE) + fit.fb) / base
        top = fit.fs * (float(_magnification(0.0, 0.0, fit.u0, 1.0)) - 1.0) / base
        amp = max(min(top, 2.0 * peak), 0.2 * peak, 1e-6)
        r = f - model
        tr, rr, wr = _bin(t, r, w, FINE_DAYS)
        zr = rr * np.sqrt(wr)
        sig = np.abs(zr) > RESID_Z
        good = np.zeros(len(zr), bool)
        for a, b in _runs(sig):
            if b - a >= 2:
                good[a:b] = True
        out["log_resid_share"] = math.log10(max(fit.chi2 - fit.dof, 1.0) / max(fit.delta_chi2, 1.0) + 1e-5)
        if good.any():
            out["max_resid_amp"] = min(max(float(rr[good].max()), 0.0) / amp, 10.0)
            out["min_resid_amp"] = min(max(-float(rr[good].min()), 0.0) / amp, 10.0)
            days = good.sum() * FINE_DAYS
            out["log_resid_days"] = math.log10(days)
            out["log_resid_tE"] = math.log10(days / max(fit.tE, 0.05))
        else:
            out["log_resid_days"], out["log_resid_tE"] = math.log10(FINE_DAYS), -4.0
        sm = np.abs(np.diff(ff))
        if len(sm):
            noise = np.sqrt(1 / wf[1:] + 1 / wf[:-1])
            ok = sm > 5 * noise
            out["max_slope"] = float(sm[ok].max()) / max(ff[j] - lo, 1e-6) if ok.any() else 0.0
    # Belirgin tepeler: iki yanında tepenin en az %10'u ve 5σ kadar iniş olan yerel en büyükler
    if main:
        a, b = main[0]
        s = y[max(a - 1, 0):b + 1]
        e = 1 / np.sqrt(wb[max(a - 1, 0):b + 1])
        n, hi, low = 0, -np.inf, np.inf
        rising = True
        for v, ev in zip(s, e):
            d = max(0.1 * peak, 5 * ev)
            if rising:
                hi = max(hi, v)
                if v < hi - d:
                    n, rising, low = n + 1, False, v
            else:
                low = min(low, v)
                if v > low + d:
                    rising, hi = True, v
        out["n_peaks"] = float(min(n + (1 if rising else 0), 8))
    if second:
        d2, te2 = float(second.get("dchi2") or 0.0), float(second.get("tE") or 0.0)
        out["sec_log_dchi2"] = _slog(d2)
        if te2 > 0 and fit.tE > 0 and d2 >= 50:
            out["sec_log_time_ratio"] = abs(math.log10(te2 / fit.tE))
            h2 = float(second.get("fs") or 0.0) * (float(_magnification(0.0, 0.0, max(second.get("u0") or 1.0, 1e-4), 1.0)) - 1)
            out["sec_height_ratio"] = min(max(h2 / base / peak, 0.0), 5.0)
        x = second.get("planet_vs_source")
        out["sec_planet_vs_source"] = _slog(float(x)) if x is not None else 0.0
    return {k: (float(v) if math.isfinite(v) else 0.0) for k, v in out.items()}
