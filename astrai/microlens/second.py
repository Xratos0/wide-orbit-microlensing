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
from scipy.optimize import minimize

from astrai.microlens import _kernel
from astrai.microlens.fit import N_PARAMS, TE_BOUNDS, U0_BOUNDS, PSPLFit, _Data, _fit, _magnification
from astrai.microlens.schema import MLLightCurve
from astrai.microlens.vetting import EVENT_DCHI2, SECOND_MAX_MASS_RATIO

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
    planet_vs_source: float | None = None  # χ²(çift kaynak) − χ²(gezegen); compare_models doldurur

    @property
    def dchi2(self) -> float:
        return self.fit.delta_chi2 if self.fit.converged else 0.0

    def to_dict(self) -> dict:
        f = self.fit
        return {"t0": f.t0, "u0": f.u0, "tE": f.tE, "fs": f.fs, "dchi2": self.dchi2, "separation": self.separation,
                "peak_points": self.peak_points, "peak_observed": self.peak_observed,
                "planet_vs_source": self.planet_vs_source}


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


# --- Gezegen mi, çift kaynak mı ------------------------------------------------------------------
# İki ayrı tümseği iki model açıklar ve ikisi de 8 parametrelidir:
#   geniş gezegen  : kaynak ortak (fs aynı), merceklerin süresi ayrı   F = fs·(A1 + A2 − 1) + fb
#   çift kaynak    : mercek ortak (tE aynı), kaynakların akısı ayrı     F = fs·(A1 + ρ·A2)/(1 + ρ) + fb
# İkisinde de fb ≥ 0'dır (fit.py ile aynı kısıt); kısıt olmadan u0-tE-fs yozlaşması ikisini de aynı eğriye götürür.
# Gezegen modeli iki kütlenin büyütmelerini toplar: s ≫ 1 için iyi bir yaklaşımdır, kostik yapısını içermez.
NM_MAXFEV = 1200
# Karşılaştırma değişken genişlikli kutularda yapılır: genişlik en yakın zirveye uzaklıkla büyür, zirvede tam kadans kalır.
BIN_PER_WIDTH = 40.0
BIN_MIN_DAYS, BIN_MAX_DAYS = 0.01, 0.5
# İlk fit iki kaynağın tümseklerini birden örtebilir; o zaman "ikinci olay" gerçek tümsek değildir. Çift kaynak modeli bu
# yüzden iki zirvenin de ilk olayın çevresinde olduğu bir ızgaradan da başlatılır (uzaklıklar tE ve yarı genişlik cinsinden).
BLEND_OFFSETS = (0.0, 0.25, 0.5, 1.0, 1.5)
BLEND_U0S = (0.15, 0.5, 0.9)
BLEND_RATIOS = (0.05, 0.3, 1.0)
BLEND_STARTS = 3
SOURCE_TES = (5.0, 15.0, 45.0)  # gün: çift kaynak modeli için iki fitin tE'lerine ek başlangıçlar


@_kernel._jit(fastmath=_kernel._FASTMATH)
def _pair_sums(t, w, wfc, t1, u1, k1, c1, t2, u2, k2, c2):
    """b = c1·(A1 − 1) + c2·(A2 − 1) için Σw·b, Σw·b², Σwfc·b (k = 1/tE)."""
    sb = sbb = sfb = 0.0
    a1, a2 = u1 * u1, u2 * u2
    for i in range(t.size):
        x = (t[i] - t1) * k1
        y = (t[i] - t2) * k2
        p, q = a1 + x * x, a2 + y * y
        b = (c1 * ((p + 2.0) / math.sqrt(p * (p + 4.0)) - 1.0) + c2 * ((q + 2.0) / math.sqrt(q * (q + 4.0)) - 1.0))
        wb = w[i] * b
        sb += wb
        sbb += wb * b
        sfb += wfc[i] * b
    return sb, sbb, sfb


def _pair_sums_numpy(t, w, wfc, t1, u1, k1, c1, t2, u2, k2, c2):
    b = c1 * (_magnification(t, t1, u1, 1.0 / k1) - 1.0) + c2 * (_magnification(t, t2, u2, 1.0 / k2) - 1.0)
    wb = w * b
    return float(wb.sum()), float(wb @ b), float(wfc @ b)


def _peak_and_width(f: PSPLFit) -> tuple[float, float]:
    """Tümseğin gözlenen iki niceliği: zirve akı artışı ve yarı yükseklik genişliği."""
    a = float(_magnification(0.0, 0.0, f.u0, 1.0)) - 1.0
    return f.fs * a, f.tE * _half_width(f.u0)


def _u_of(a_minus_1: float) -> float:
    """A(u) − 1 = değer denkleminin çözümü."""
    a = 1.0 + max(a_minus_1, 1e-9)
    return math.sqrt(2.0 * a / math.sqrt(a * a - 1.0) - 2.0)


def _half_width(u0: float) -> float:
    """A − 1'in zirvenin yarısına indiği |t − t0| / tE."""
    return math.sqrt(max(_u_of((float(_magnification(0.0, 0.0, u0, 1.0)) - 1.0) / 2.0) ** 2 - u0 * u0, 1e-12))


def _with_flux(f: PSPLFit, fs: float) -> tuple[float, float]:
    """(u0, tE): aynı zirve ve genişliği verilen kaynak akısıyla veren çözüm."""
    h, width = _peak_and_width(f)
    u0 = float(np.clip(_u_of(h / fs), *U0_BOUNDS))
    return u0, float(np.clip(width / _half_width(u0), *TE_BOUNDS))


def _with_time(f: PSPLFit, tE: float) -> tuple[float, float]:
    """(u0, fs): aynı zirve ve genişliği verilen tE ile veren çözüm (genişlik u0 ile artar)."""
    h, width = _peak_and_width(f)
    lo, hi = (math.log(v) for v in U0_BOUNDS)
    for _ in range(40):
        mid = (lo + hi) / 2.0
        lo, hi = (mid, hi) if tE * _half_width(math.exp(mid)) < width else (lo, mid)
    u0 = math.exp((lo + hi) / 2.0)
    return u0, h / (float(_magnification(0.0, 0.0, u0, 1.0)) - 1.0)


def _compress(d: _Data, bumps) -> _Data:
    """Zirvelere yakın yerde tam kadans, uzakta kaba kutu; ağırlıklı ortalamalar."""
    width = np.full(d.n, BIN_MAX_DAYS)
    for f in bumps:
        width = np.minimum(width, (np.abs(d.t - f.t0) + _peak_and_width(f)[1]) / BIN_PER_WIDTH)
    width = np.maximum(width, BIN_MIN_DAYS)
    k = np.floor(np.r_[0.0, np.cumsum(np.diff(d.t) / width[1:])])
    first = np.flatnonzero(np.r_[True, np.diff(k) > 0])
    out = _Data()
    out.w = np.add.reduceat(d.w, first)
    out.t = np.add.reduceat(d.w * d.t, first) / out.w
    out.flux = np.add.reduceat(d.w * d.flux, first) / out.w
    out.n, out.fmean, out.ok = len(first), d.fmean, True
    out.chi2_flat = float(out.w @ (out.flux - out.fmean) ** 2)
    return out


def _blend_starts(f: PSPLFit, fun) -> list:
    """İki zirvesi de f'nin çevresinde olan çift kaynak başlangıçları; zirve çifti başına en iyisi, χ² sırasıyla."""
    width = _peak_and_width(f)[1]
    times = sorted({round(f.t0 + sign * k * scale, 3) for k in BLEND_OFFSETS for sign in (-1, 1)
                    for scale in (f.tE, width)})
    out = []
    for i, t1 in enumerate(times):
        for t2 in times[i + 1:]:
            grid = [[t1, math.log10(u1), math.log10(tE), t2, math.log10(u2), math.log10(q)]
                    for tE in (f.tE / 4, f.tE / 2, f.tE) for u1 in BLEND_U0S for u2 in BLEND_U0S
                    for q in {*BLEND_RATIOS, *(1.0 / v for v in BLEND_RATIOS)}]
            out.append(min(((fun(x), x) for x in grid), key=lambda v: v[0]))
    return [x for _, x in sorted(out, key=lambda v: v[0])[:BLEND_STARTS]]


def compare_models(lc: MLLightCurve, first: PSPLFit, second: SecondEvent) -> float | None:
    """χ²(çift kaynak) − χ²(geniş gezegen). Pozitifse gezegen modeli daha iyidir.

    Çift kaynak modeli bütün başlangıçlardan, gezegen modeli yalnız en iyisinden optimize edilir: eksik bir arama
    gezegen lehine değil aleyhine hata yapsın."""
    d = _Data().load(lc, None)
    if not d.ok:
        return None
    d = _compress(d, (first, second.fit))
    sw = float(d.w.sum())
    wfc = d.w * (d.flux - d.fmean)
    sums = _pair_sums if _kernel.active() else _pair_sums_numpy
    a, b = first, second.fit
    log_u, log_t = np.log10(U0_BOUNDS), np.log10(TE_BOUNDS)

    def chi2(t1, u1, tE1, c1, t2, u2, tE2, c2):
        sb, sbb, sfb = sums(d.t, d.w, wfc, t1, u1, 1.0 / tE1, c1, t2, u2, 1.0 / tE2, c2)
        mean = sb / sw
        saa = sbb - sb * mean
        if not saa > 0.0:
            return d.chi2_flat
        fs = sfb / saa  # Σ wfc = 0
        if fs <= 0.0:
            return d.chi2_flat
        amp = 1.0 + mean  # A_toplam'ın ağırlıklı ortalaması (c1 + c2 = 1 ya da taban 1)
        fb = d.fmean - fs * amp
        c = d.chi2_flat - fs * sfb
        if fb < 0.0:
            c += fb * fb * sw * saa / (saa + sw * amp * amp)
        return c if math.isfinite(c) else 1e300

    def planet(x):
        return chi2(x[0], 10 ** x[1], 10 ** x[2], 1.0, x[3], 10 ** x[4], 10 ** x[5], 1.0)

    def source(x):
        r = 10 ** x[5]
        return chi2(x[0], 10 ** x[1], 10 ** x[2], 1.0 / (1.0 + r), x[3], 10 ** x[4], 10 ** x[2], r / (1.0 + r))

    def best(fun, starts, last_bounds, last_step, n_starts):
        bounds = [(None, None), tuple(log_u), tuple(log_t), (None, None), tuple(log_u), last_bounds]
        lo = np.array([-np.inf if v[0] is None else v[0] for v in bounds])
        hi = np.array([np.inf if v[1] is None else v[1] for v in bounds])

        def run(x):
            x = np.clip(x, lo, hi)
            simplex = [x]
            for i, step in enumerate((0.1 * a.tE, 0.2, 0.2, 0.1 * b.tE, 0.2, last_step)):
                v = x.copy()
                v[i] += step if x[i] + step <= hi[i] else -step
                simplex.append(v)
            return minimize(fun, x, method="Nelder-Mead", bounds=bounds,
                            options=dict(initial_simplex=np.array(simplex), maxfev=NM_MAXFEV, xatol=1e-4, fatol=1e-2))

        starts = sorted((np.asarray(v, float) for v in starts), key=lambda v: fun(np.clip(v, lo, hi)))
        top = min((run(x0) for x0 in starts[:n_starts]), key=lambda r: r.fun)
        return float(run(top.x).fun)

    lg = math.log10
    p_starts = []
    for fs in {a.fs, b.fs, math.sqrt(a.fs * b.fs)}:
        (u1, e1), (u2, e2) = _with_flux(a, fs), _with_flux(b, fs)
        p_starts.append([a.t0, lg(u1), lg(e1), b.t0, lg(u2), lg(e2)])
    s_starts = []
    for tE in {a.tE, b.tE, math.sqrt(a.tE * b.tE), *SOURCE_TES}:
        (u1, f1), (u2, f2) = _with_time(a, tE), _with_time(b, tE)
        s_starts.append([a.t0, lg(u1), lg(tE), b.t0, lg(u2), lg(max(f2 / f1, 1e-4))])
    source_chi2 = min(best(source, s_starts, (-4.0, 4.0), 0.3, len(s_starts)),
                      best(source, _blend_starts(a, source), (-4.0, 4.0), 0.3, BLEND_STARTS))
    out = (source_chi2
           - best(planet, p_starts, tuple(log_t), 0.2, 1))
    return out if math.isfinite(out) else None


def search(lc: MLLightCurve, first: PSPLFit) -> SecondEvent | None:
    """find_second + (yalnız kuralın Δχ² ve süre koşulu sağlanıyorsa) model karşılaştırması."""
    s = find_second(lc, first)
    if s is None or s.dchi2 < EVENT_DCHI2 or first.delta_chi2 < EVENT_DCHI2:
        return s
    if (min(first.tE, s.fit.tE) / max(first.tE, s.fit.tE)) ** 2 < SECOND_MAX_MASS_RATIO:
        s.planet_vs_source = compare_models(lc, first, s)
    return s
