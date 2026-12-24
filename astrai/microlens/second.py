"""Eğride ilk PSPL fitinden ayrı, ikinci bir mercek olayı arar.

Geniş yörüngeli gezegende (s ≳ 2,5) kaynak, gezegenin ve ana yıldızın mercek bölgelerinden ayrı zamanlarda geçer:
eğride biri kısa (≈ √q·tE), biri uzun iki tümsek olur. PSPL fiti bunlardan yalnız birine oturur ve artık
öznitelikleri o zirvenin çevresine bakar. Burada ilk olayın modeli çıkarılır, çevresi maskelenir ve kalan bütün
sezonlarda (boşluklar ve kenarlar dahil) ikinci bir PSPL aranır.

Fikir: ana tümseği çıkarıp aynı aramayı yinelemek (Skowron vd. 2009; Oliveira vd. 2025, arXiv:2504.21085).
Fark: eşik ardışık parlak nokta değil Δχ²'dir ve aralık gezegen süresine (saatler) kadar iner.
Yalnız lc.t / mag / mag_err / band okunur; gerçek değerler asla.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from astrai.microlens import _kernel
from astrai.microlens.fit import N_PARAMS, PSPLFit, _Data, _fit, _magnification
from astrai.microlens.schema import MLLightCurve

# İlk olayın çevresi: sonlu kaynak, kostik ve paralaks artıkları ikinci olay sanılmasın. Kısa olayda 5 tE
# (gezegen zirvesinin kanadı), uzun olayda 1 tE (s ≈ 2,5-5'te gezegen 2-5 tE uzakta; daha genişi onu da siler).
MASK_SHORT_TE = 5.0
MASK_LONG_DAYS = 2.0
MASK_MIN_DAYS = 0.5
# (kutu genişliği gün, tE'ler): kısa olay ince kutuda, uzun olay kaba kutuda aranır.
SCALES = ((0.04, (0.1, 0.2, 0.4, 0.8)), (0.25, (1.5, 3.0, 6.0, 12.0, 25.0, 50.0, 100.0)))
U0S = (0.15, 0.7)
T0_STEP_TE = 1.0 / 3.0
SUPPORT_TE = 6.0  # A − 1, 6 tE'de ≈ 0,0014: ötesi tarama için sıfır sayılır (son fit tüm noktaları kullanır)
EDGE_TE = 1.0  # t0 veri aralığının en çok bu kadar dışında aranır
N_CAND = 4
MIN_POINTS = 50


@dataclass
class SecondEvent:
    fit: PSPLFit  # maskelenmemiş noktalarda, ilk model çıkarıldıktan sonra; delta_chi2 düz eğriye göre
    separation: float  # |t0_2 − t0_1|, gün
    peak_points: int  # t0_2 ± tE_2 içinde modelin taban üstünde 3σ'yı aşan gözlem sayısı
    peak_observed: bool  # t0_2'nin tE_2/4 yakınında gözlem var mı (zirve boşlukta kalmamış)

    @property
    def dchi2(self) -> float:
        return self.fit.delta_chi2 if self.fit.converged else 0.0

    def to_dict(self) -> dict:
        f = self.fit
        return {"t0": f.t0, "u0": f.u0, "tE": f.tE, "fs": f.fs, "dchi2": self.dchi2, "separation": self.separation,
                "peak_points": self.peak_points, "peak_observed": self.peak_observed}


def mask_half_width(first: PSPLFit) -> float:
    return max(MASK_MIN_DAYS, min(MASK_SHORT_TE * first.tE, max(MASK_LONG_DAYS, first.tE)))


@_kernel._jit()
def _scan(t, w, wr, sw, t0s, u0, tE, support):
    """Her t0 için r = c + f·(A − 1) modelinin χ² kazancı (f ≤ 0 ise 0); wr = w·(r − r̄)."""
    out = np.zeros(t0s.size)
    lo = hi = 0
    n = t.size
    for j in range(t0s.size):
        a, b = t0s[j] - support, t0s[j] + support
        while lo < n and t[lo] < a:
            lo += 1
        while hi < n and t[hi] <= b:
            hi += 1
        s1 = s2 = sr = 0.0
        for i in range(lo, hi):
            tau = (t[i] - t0s[j]) / tE
            u2 = u0 * u0 + tau * tau
            m = (u2 + 2.0) / math.sqrt(u2 * (u2 + 4.0)) - 1.0
            s1 += w[i] * m
            s2 += w[i] * m * m
            sr += wr[i] * m
        v = s2 - s1 * s1 / sw
        if sr > 0.0 and v > 1e-9 * s2:
            out[j] = sr * sr / v
    return out


def _scan_numpy(t, w, wr, sw, t0s, u0, tE, support):
    out = np.zeros(t0s.size)
    lo, hi = np.searchsorted(t, t0s - support, "left"), np.searchsorted(t, t0s + support, "right")
    for j in range(t0s.size):
        k = slice(lo[j], hi[j])
        if lo[j] == hi[j]:
            continue
        m = _magnification(t[k], t0s[j], u0, tE) - 1.0
        s1, s2, sr = float(w[k] @ m), float(w[k] @ (m * m)), float(wr[k] @ m)
        v = s2 - s1 * s1 / sw
        if sr > 0.0 and v > 1e-9 * s2:
            out[j] = sr * sr / v
    return out


def _bin(t, r, w, width):
    """Boş olmayan kutularda ağırlıklı ortalamalar (t artan)."""
    k = np.floor((t - t[0]) / width).astype(np.int64)
    first = np.flatnonzero(np.r_[True, np.diff(k) > 0])
    sw = np.add.reduceat(w, first)
    return np.add.reduceat(w * t, first) / sw, np.add.reduceat(w * r, first) / sw, sw


def _candidates(t, r, w) -> list[float]:
    """Taramanın en iyi N_CAND ayrı t0'ı (kazanç sırasıyla)."""
    scan = _scan if _kernel.active() else _scan_numpy
    found = []
    for width, tEs in SCALES:
        tb, rb, wb = _bin(t, r, w, width)
        sw = float(wb.sum())
        wr = wb * (rb - float(wb @ rb) / sw)
        for tE in tEs:
            t0s = np.arange(t[0] - EDGE_TE * tE, t[-1] + EDGE_TE * tE, T0_STEP_TE * tE)
            for u0 in U0S:
                g = scan(tb, wb, wr, sw, t0s, u0, tE, SUPPORT_TE * tE)
                for j in np.argsort(g)[-N_CAND:]:
                    if g[j] > 0.0:
                        found.append((float(g[j]), float(t0s[j]), tE))
    out: list[tuple[float, float]] = []
    for _, t0, tE in sorted(found, reverse=True):
        if all(abs(t0 - c) > max(tE, w_) for c, w_ in out):
            out.append((t0, tE))
            if len(out) == N_CAND:
                break
    return [c for c, _ in out]


def find_second(lc: MLLightCurve, first: PSPLFit) -> SecondEvent | None:
    """İkinci olayın en iyi fiti; aranamazsa ya da hiçbir aday yoksa None. Anlamlılık kararı çağırana aittir."""
    if not (first.converged and first.fs > 0 and math.isfinite(first.tE)):
        return None
    d = _Data().load(lc, None)
    if not d.ok:
        return None
    keep = np.abs(d.t - first.t0) > mask_half_width(first)
    if int(keep.sum()) < MIN_POINTS:
        return None
    t = d.t[keep]
    r = d.flux[keep] - first.fs * (_magnification(t, first.t0, first.u0, first.tE) - 1.0)
    w = d.w[keep]
    cands = _candidates(t, r, w)
    if not cands:
        return None
    rest = _Data()
    rest.t, rest.flux, rest.w, rest.n = t, r, w, len(t)
    rest.fmean = float(w @ r) / float(w.sum())
    rest.chi2_flat = float(w @ (r - rest.fmean) ** 2)
    rest.ok = rest.n > N_PARAMS and math.isfinite(rest.chi2_flat)
    if not rest.ok:
        return None
    fit, _ = _fit(rest, cands)
    if not (fit.converged and fit.fs > 0):
        return None
    near = np.abs(t - fit.t0) <= fit.tE
    above = fit.fs * (_magnification(t[near], fit.t0, fit.u0, fit.tE) - 1.0) * np.sqrt(w[near]) > 3.0
    observed = bool(np.any(np.abs(d.t - fit.t0) <= max(fit.tE / 4.0, 0.05)))
    return SecondEvent(fit, abs(fit.t0 - first.t0), int(above.sum()), observed)
