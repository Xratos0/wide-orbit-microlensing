"""Eleme basamağının benzetimi: gezegen, çift yıldız merceği, çift kaynak, tek mercek ve patlayan yıldız aynı gürültüyle.

İki cisimli eğriler VBMicrolensing (Bozza) ile, sonlu kaynak dahil hesaplanır. Bütün sınıflar aynı kadans, parlaklık ve hata
dağılımından çekilir; model sınıfı veri kaynağından değil şekilden öğrensin.
"""
from __future__ import annotations

import math

import numpy as np

SEASONS = np.array([0, 183, 366, 1370, 1553, 1736]) * 1.0
CADENCES = (12.1, 15.2)  # dakika: RMDC26 ve 2018 yarışması
KINDS = ("planet", "bstar", "bsource", "single", "cv")


def error_of(mag):
    """RMDC26 eğrilerinde kadire karşı medyan hataya benzer yalın ilişki."""
    return np.sqrt(0.003 ** 2 + (0.0265 * 10 ** (0.32 * (mag - 22.0))) ** 2)


def times(rg) -> np.ndarray:
    c = rg.choice(CADENCES) / 1440
    s = SEASONS + rg.uniform(-3, 3, 6)
    return 11450.0 + np.concatenate([np.arange(a, a + 72.0, c) for a in s])


def observe(rg, t, rel) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """rel: tabana göre akı. (t, kadir, hata) ve sinyalin Δχ²'si için hata çarpanı."""
    base = rg.uniform(19.0, 24.2)
    m = base - 2.5 * np.log10(np.maximum(rel, 1e-3))
    e = error_of(m)
    f = np.maximum(rel, 1e-3) * (1 + rg.normal(0, 1, len(t)) * e * 0.921)
    ok = f > 0
    return t[ok], base - 2.5 * np.log10(f[ok]), (e[ok] * np.maximum(rel, 1e-3)[ok] / f[ok]), e * 0.921 * np.maximum(rel, 1e-3)


def _pspl(t, t0, u0, tE):
    u2 = u0 * u0 + ((t - t0) / tE) ** 2
    return (u2 + 2) / np.sqrt(u2 * (u2 + 4))


def _cv(rg, t):
    """Cüce nova benzeri: hızlı yükseliş, isteğe bağlı plato, daha yavaş üstel/doğrusal sönüş; tekrarlı."""
    y = np.zeros(len(t))
    gap = 10 ** rg.uniform(1.0, 3.2)
    x = t[0] - rg.uniform(0, gap)
    amp0, rise0 = rg.uniform(0.7, 6.0), 10 ** rg.uniform(-1.0, 0.4)
    plat0, fall0 = rg.choice([0.0, 1.0]) * 10 ** rg.uniform(0, 1.2), rise0 * 10 ** rg.uniform(0.1, 1.2)
    n = 0
    while x < t[-1] and n < 200:
        amp, rise, plat, fall = amp0 * rg.uniform(0.75, 1.1), rise0 * rg.uniform(0.7, 1.4), plat0 * rg.uniform(0.5, 1.5), fall0 * rg.uniform(0.7, 1.4)
        k = (t > x - 8 * rise) & (t < x + plat + 14 * fall)
        d = t[k] - x
        if d.size:
            sl = rg.uniform(0, 0.08) * (plat > 0)
            m = np.where(d < 0, amp * np.exp(d / rise), np.where(d < plat, amp - sl * d, np.maximum(amp - sl * plat, 0.2) * np.exp(-np.maximum(d - plat, 0) / fall)))
            y[k] = np.maximum(y[k], 10 ** (0.4 * m) - 1)
        x += gap * rg.uniform(0.6, 1.5) + plat
        n += 1
    return y


def draw(kind: str, rg, tE_pool, vbm) -> dict | None:
    for _ in range(300):
        t = times(rg)
        fs = 10 ** rg.uniform(-1.7, 0)
        t0 = rg.uniform(t[0], t[-1]) if kind != "cv" else 0.0
        info: dict = {"fs": fs}
        tE = float(rg.choice(tE_pool))
        if kind == "cv":
            sig = fs * _cv(rg, t)
            ref = np.zeros(len(t))
        elif kind == "single":
            u0 = rg.uniform(0, 1.2)
            sig, ref = fs * (_pspl(t, t0, max(u0, 1e-3), tE) - 1), np.zeros(len(t))
            info.update(tE=tE, u0=u0)
        elif kind == "bsource":
            r, xi = 10 ** rg.uniform(-2.5, 0), 10 ** rg.uniform(-1, math.log10(30))
            u1, u2 = rg.uniform(-1, 1, 2)
            al = math.sqrt(max(xi * xi - (u1 - u2) ** 2, 0.0)) * rg.choice([-1, 1])
            a1, a2 = _pspl(t, t0, max(abs(u1), 1e-3), tE) - 1, _pspl(t, t0 + al * tE, max(abs(u2), 1e-3), tE) - 1
            sig, ref = fs * (a1 + r * a2) / (1 + r), fs * a1 / (1 + r)
            info.update(tE=tE, ratio=r, xi=xi)
        else:
            q = 10 ** (rg.uniform(-6, math.log10(0.03)) if kind == "planet" else rg.uniform(math.log10(0.03), 0))
            s = 10 ** (rg.uniform(-0.5, 1.15) if kind == "planet" else rg.uniform(-1, 1.2))
            alpha, rho = rg.uniform(0, 2 * math.pi), 10 ** rg.uniform(-3.7, -1.7)
            if kind == "planet" and rg.random() < 0.7:  # kaynağı gezegen kostiğinin yakınından geçir
                d = s - 1 / s
                size = 3 * max(math.sqrt(q), rho)
                u0 = d * math.sin(alpha) + rg.uniform(-size, size)
                if abs(u0) > 3:
                    continue
            else:
                u0 = rg.uniform(-1.5, 1.5)
            k = np.abs(t - t0) < (abs(s) + 6) * tE
            if k.sum() < 20:
                continue
            a = np.ones(len(t))
            try:
                a[k] = np.array(vbm.BinaryLightCurve([math.log(s), math.log(q), u0, alpha, math.log(rho), math.log(tE), t0], t[k])[0])
            except Exception:  # noqa: BLE001
                continue
            if not np.isfinite(a).all():
                continue
            sig, ref = fs * (a - 1), fs * (_pspl(t, t0, max(abs(u0), 1e-3), tE) - 1)
            info.update(tE=tE, q=q, s=s, u0=u0, rho=rho)
        obs = observe(rg, t, 1 + sig)
        err = obs[3]
        if ((sig / err) ** 2).sum() < 200:
            continue
        if kind == "planet" and (((sig - ref) / err) ** 2).sum() < 200:
            continue
        return {"t": obs[0], "m": obs[1], "e": obs[2], "info": {k_: float(v) for k_, v in info.items()}}
    return None
