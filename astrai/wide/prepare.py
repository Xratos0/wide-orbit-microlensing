"""Ham ışık eğrisini zincire hazırlar: yıldıza göre hata ölçekleme ve tek nokta temizliği.

Gerçek Roman ölçümlerinde bildirilen hata bazı yıldızlarda gerçek saçılmadan küçüktür ve tek tük noktalar fırlar. İkisi de noktadan noktaya
farklardan ölçülür; birkaç nokta süren gerçek bir sinyal (gezegen tepesi) bu farkları neredeyse hiç etkilemez.
"""
from __future__ import annotations

import numpy as np

MAX_GAP = 0.1    # gün; komşu sayılacak en uzun ara
CLIP = 5.0       # sigma; komşularından bu kadar ayrılan nokta
SUPPORT = 2.5    # sigma; bitişik noktalardan biri aynı yönde bu kadar saparsa nokta yalnız değildir, tutulur


def error_scale(t, f, s) -> float:
    """Ardışık farkların sağlam saçılması / beklenen; 1'den küçükse 1 (hatalar küçültülmez)."""
    g = np.diff(t) < MAX_GAP
    if g.sum() < 50:
        return 1.0
    d = (np.diff(f) / np.hypot(s[1:], s[:-1]))[g]
    return float(max(1.4826 * np.median(np.abs(d - np.median(d))), 1.0))


def lonely(t, f, s) -> np.ndarray:
    """İki yanındaki ikişer noktanın ortancasından CLIP sigma ayrılan ve bitişiklerinden destek görmeyen noktalar."""
    n, near = len(t), np.full((4, len(t)), np.nan)
    for j, d in enumerate((-2, -1, 1, 2)):
        i = np.arange(n) + d
        g = (i >= 0) & (i < n)
        g[g] = np.abs(t[i[g]] - t[g]) < abs(d) * MAX_GAP
        near[j, g] = f[i[g]]
    ok = np.isfinite(near).sum(0) >= 2
    c = np.where(ok, np.nanmedian(np.where(ok, near, 0.0), axis=0), f)
    z = (f - c) / s
    help_ = np.nan_to_num((near[1:3] - c) / s * np.sign(z), nan=-np.inf).max(0) > SUPPORT
    return ok & (np.abs(z) > CLIP) & ~help_


def prepare(t, mag, err) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Dönen: temizlenmiş t, kadir, hata ve {'hata_olcegi', 'atilan'}."""
    o = np.argsort(np.asarray(t, float))
    t, mag, err = (np.asarray(x, float)[o] for x in (t, mag, err))
    f = 10.0 ** (-0.4 * (mag - np.median(mag)))
    s = np.maximum(f * err * 0.921034, 1e-9)
    k = error_scale(t, f, s)
    bad = lonely(t, f, s * k)
    return t[~bad], mag[~bad], err[~bad] * k, {"hata_olcegi": round(k, 3), "atilan": int(bad.sum())}
