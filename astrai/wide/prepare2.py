"""Sürüm 1.3'ün hazırlığı: `prepare` + kalın kuyruk düzeltmesi.

Gerçek Roman gürültüsünde noktalar Gauss'tan sık sıçrar; ortanca saçılmaya göre ölçeklenen hatalarla χ²/serbestlik 1 yerine yaklaşık 1,07 çıkar
ve modeller bunu "başka bir şey var" diye okur. Burada olay dışındaki günlük kutuların indirgenmiş χ²'si ölçülür ve hatalar onun kareköküyle
büyütülür (küçültülmez).
"""
from __future__ import annotations

import numpy as np

from astrai.wide.prepare import prepare as first

WIDTH, TRIM, MIN_N, MIN_BINS = 1.0, 0.10, 20, 20   # gün; atılan en yüksek kutu payı (olaylar); kutuda en az nokta; en az kutu


def excess(t, f, s) -> float:
    """Günlük kutularda doğruya göre indirgenmiş χ²'nin kırpılmış ortalaması; Gauss gürültüsünde ~1 olacak biçimde düzeltilir."""
    first_, n = np.unique(np.floor((t - t[0]) / WIDTH).astype(int), return_index=True, return_counts=True)[1:]
    out = []
    for a, c in zip(first_, n):
        if c < MIN_N:
            continue
        x, w = t[a:a + c], 1 / s[a:a + c]
        y, g = f[a:a + c] * w, np.c_[w, w * (x - x.mean())]
        out.append((((y - g @ np.linalg.lstsq(g, y, rcond=None)[0]) ** 2).sum() / (c - 2), c))
    if len(out) < MIN_BINS:
        return 1.0
    q = np.array(out)
    q = q[np.argsort(q[:, 0])[:int(len(q) * (1 - TRIM))]]
    k = np.median(q[:, 1]) - 2
    z = np.sort(np.random.default_rng(0).chisquare(k, 20000) / k)
    return float(q[:, 0].mean() / z[:int(20000 * (1 - TRIM))].mean())


def prepare(t, mag, err) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Dönen: t, kadir, hata ve {'hata_olcegi', 'atilan', 'kuyruk_olcegi'}."""
    t, m, e, info = first(t, mag, err)
    f = 10 ** (-0.4 * (m - np.median(m)))
    k = max(excess(t, f, f * e * 0.921034), 1.0) ** 0.5
    return t, m, e * k, {**info, "kuyruk_olcegi": round(k, 4)}
