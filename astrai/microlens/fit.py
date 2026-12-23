"""PSPL (nokta kaynak, nokta mercek) fiti. Zaman gün, parlaklık mag; akı yalnızca burada."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, minimize

from astrai.microlens import _kernel
from astrai.microlens.schema import MLLightCurve

U0_BOUNDS = (1e-4, 3.0)
TE_BOUNDS = (0.05, 500.0)  # gün
# Başlangıç kuralları (spec bunları sabitlemez; C5 düzeltme turu 1):
# t0 adayları = medyan kutularının en parlakları (< MIN_BIN_PTS noktalı kutu yok sayılır,
# tek aykırı nokta kazanamaz) + her zaman tek en parlak noktanın zamanı (seyrek örneklemede
# kısa olay); her aday için u0 × tE ızgarasında kaba χ²; en iyi N_FULL aday tam
# Nelder-Mead ile optimize edilir, en iyisi bir kez daha yeniden başlatılır.
BIN_WIDTHS = (0.1, 1.0)  # gün: kısa olaylar için dar, zayıf uzun olaylar için geniş kutu
MIN_BIN_PTS = 3
MAX_FAST_BANDS = 16  # _masks_by_name: daha çok farklı ad varsa genel (sıralayan) yol
N_CAND_PER_WIDTH = 3
T0_SEP_DAYS = 5.0  # adaylar arası en küçük ayrım
U0_GRID = (0.01, 0.05, 0.15, 0.4, 1.0)
TE_GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)  # gün
N_FULL = 3
N_BRIGHT = 5  # yedek: hiç geçerli kutu yoksa en parlak 5 noktanın medyan zamanı
BOUND_TOL = 1e-3  # log10 cinsinden; u0/tE bu kadar yakınsa "sınırda"
RESTART_DCHI2 = 1e-2  # Nelder-Mead sınırda durduysa: yeniden başlatma χ²'yi bu kadar yakın bulmalı
N_PARAMS = 5  # t0, u0, tE, fs, fb
MAG_ZP = 22.0  # MulensModel'in akı sıfır noktası; fs/fb aynı birimde
LOG_STEP = 0.3  # log10 u0 / log10 tE için başlangıç simpleks adımı
# Dayanıklı yeniden fit (Tur 2): scipy least_squares, loss="soft_l1", artıklar σ biriminde.
# f_scale = 2σ: |r| ≲ 2 noktalar karesel, ötesi doğrusal ağırlık alır; kısa bir sapma PSPL'i
# kendine çekemez. Başlangıçlar: standart fitin çözümü + standart ızgaranın en iyi
# ROBUST_N_GRID başlangıcı (aynı t0 adayları, aynı u0 × tE ızgarası, χ² sırası).
ROBUST_F_SCALE = 2.0
ROBUST_N_GRID = 2
ROBUST_MAX_NFEV = 100
ROBUST_TOL = 1e-6  # ftol = xtol


@dataclass
class PSPLFit:
    t0: float
    u0: float
    tE: float
    fs: float
    fb: float
    chi2: float
    chi2_flat: float
    dof: int
    converged: bool
    at_bound: bool = False  # son u0 ya da tE bir sınırda (BOUND_TOL içinde)

    @property
    def delta_chi2(self) -> float:
        return self.chi2_flat - self.chi2


def _band_mask(lc: MLLightCurve, band: str | None) -> np.ndarray:
    names = np.asarray(lc.band)
    if names.size == 0:
        return np.zeros(0, dtype=bool)
    masks = _masks_by_name(names)
    if masks is not None:
        if band is None:  # en çok nokta; eşitlikte alfabetik ilk (aşağıdaki np.unique ile aynı)
            band = min(masks, key=lambda k: (-np.count_nonzero(masks[k]), k))
        return masks[band] if band in masks else np.zeros(names.size, dtype=bool)
    names = names.astype(str)
    if band is None:  # varsayılan: en çok noktası olan bant
        vals, counts = np.unique(names, return_counts=True)
        band = str(vals[np.argmax(counts)])
    return names == band


def _masks_by_name(names: np.ndarray) -> dict[str, np.ndarray] | None:
    """Bant adı → maske. Bir eğride birkaç bant olduğu için ad başına tek karşılaştırma, ~50 bin
    metni sıralamaktan çok daha ucuzdur. Metin olmayan ya da çok çeşitli adlarda None."""
    masks: dict[str, np.ndarray] = {}
    rest = np.arange(names.size)  # henüz bir ada bağlanmamış noktalar
    while rest.size:
        name = names[rest[0]]
        if not isinstance(name, str) or len(masks) == MAX_FAST_BANDS:
            return None
        hit = names[rest] == name
        m = np.zeros(names.size, dtype=bool)
        m[rest[hit]] = True
        masks[str(name)] = m
        rest = rest[~hit]
    return masks


def _failed(chi2_flat: float, n: int) -> PSPLFit:
    """Başarısız fit: parametreler NaN, chi2 = chi2_flat (delta_chi2 = 0, sonlu)."""
    nan = float("nan")
    c = chi2_flat if np.isfinite(chi2_flat) else 0.0
    return PSPLFit(nan, nan, nan, nan, nan, c, c, max(n - N_PARAMS, 0), False)


def fit_pspl(lc: MLLightCurve, band: str | None = None) -> PSPLFit:
    """Tek bantta PSPL fiti. Hata fırlatmaz; başarısızlıkta converged=False.

    Yalnızca lc.t / lc.mag / lc.mag_err / lc.band okunur; lc.meta (gerçek değerler) asla.

    Akı modeli fs·A(u) + fb, fs/fb ağırlıklı doğrusal en küçük kareler. Bilinçli sapma:
    MulensModel'in varsayılanı serbest harmanlamadır (fb < 0 olabilir); burada fb ≥ 0
    kısıtı uygulanır. Serbest çözüm fb < 0 verirse fb = 0 alınır ve fs yeniden çözülür.
    Sebep: serbest harmanlamada zayıf, büyük u0'lı olaylarda yalnızca u0·tE belirlenir,
    u0 üst sınıra (3) kayar ve tE düşük çıkar; fb ≥ 0 bu yozlaşmayı fiziksel olarak keser.
    """
    return _fit_pspl_full(lc, band)[0]


class _Data:
    """Fit bandının dizileri: t, mag, akı, ağırlık w = 1/σ², ağırlıklı ortalama, χ²_düz."""

    def __init__(self):
        self.chi2_flat, self.n, self.ok = 0.0, 0, False

    def load(self, lc: MLLightCurve, band: str | None) -> "_Data":
        m = _band_mask(lc, band)
        self.t, self.mag, err = lc.t[m], lc.mag[m], lc.mag_err[m]
        self.n = len(self.t)
        if self.n == 0:
            return self
        self.flux = 10.0 ** (-0.4 * (self.mag - MAG_ZP))
        self.w = 1.0 / (self.flux * err * (0.4 * np.log(10.0))) ** 2
        self.fmean = float(self.w @ self.flux) / float(self.w.sum())
        # sabit parlaklık (ağırlıklı ortalama)
        self.chi2_flat = float(self.w @ (self.flux - self.fmean) ** 2)
        self.ok = self.n > N_PARAMS and bool(np.isfinite(self.chi2_flat))
        return self


def _fit_pspl_full(lc: MLLightCurve, band: str | None) -> tuple[PSPLFit, list, _Data]:
    """fit_pspl + ızgara başlangıçları (χ² sıralı) + bant verisi. Hata fırlatmaz."""
    d = _Data()
    try:
        d.load(lc, band)
        if not d.ok:
            return _failed(d.chi2_flat, d.n), [], d
        fit, starts = _fit(d, _t0_candidates(d.t, d.mag))
        return fit, starts, d
    except Exception:
        d.ok = False
        return _failed(d.chi2_flat, d.n), [], d


def _brightest_bins(t: np.ndarray, mag: np.ndarray, width: float) -> tuple[np.ndarray, np.ndarray]:
    """width günlük kutuların (en az MIN_BIN_PTS nokta) ortalama zamanı ve medyan mag'ı,
    parlaktan sönüğe sıralı. t artan sıralıdır (şema garantisi)."""
    idx = np.floor((t - t[0]) / width).astype(np.int64)
    # Kutular bitişik kalır, kutu içinde mag artan. idx zaten artan olduğundan çekirdek yalnız kutu
    # içlerini sıralar; sıra lexsort ile aynıdır.
    order = _kernel.order_in_bins(idx, mag) if _kernel.active() else mag[:0]
    if order.size != mag.size:  # NumPy yolu ya da çok kalabalık kutu
        order = np.lexsort((mag, idx))
    ms, ids = mag[order], idx[order]
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    counts = np.diff(np.r_[starts, len(ids)])
    tmean = np.add.reduceat(t[order], starts) / counts
    ok = counts >= MIN_BIN_PTS
    starts, counts, tmean = starts[ok], counts[ok], tmean[ok]
    if starts.size == 0:
        return np.empty(0), np.empty(0)
    med = 0.5 * (ms[starts + (counts - 1) // 2] + ms[starts + counts // 2])
    rank = np.argsort(med, kind="stable")
    return tmean[rank], med[rank]


def _t0_candidates(t: np.ndarray, mag: np.ndarray) -> list[float]:
    """Etiket ya da lc.meta kullanmadan t0 başlangıç adayları (birbirinden > T0_SEP_DAYS)."""
    cands: list[float] = []
    for width in BIN_WIDTHS:
        times, _ = _brightest_bins(t, mag, width)
        taken = 0
        for tc in times:
            if taken >= N_CAND_PER_WIDTH:
                break
            if all(abs(tc - c) > T0_SEP_DAYS for c in cands):
                cands.append(float(tc))
                taken += 1
    if not cands:  # seyrek eğri: geçerli kutu yok → en parlak noktalar
        cands.append(float(np.median(t[np.argsort(mag, kind="stable")[:N_BRIGHT]])))
    # Her zaman ek aday: tek en parlak noktanın zamanı (Review Focus 4: seyrek örneklemede
    # kısa olayın zirvesi tek noktadır, kutu medyanı onu siler). Aykırı mı olay mı,
    # u0 × tE ızgarasının χ²'si karar verir.
    t_peak = float(t[np.argmin(mag)])
    if t_peak not in cands:
        cands.append(t_peak)
    return cands


def _magnification(t, t0, u0, tE):
    """Nokta kaynak Paczyński büyütmesi (nokta kaynak için analitik ve kesin)."""
    tau = (t - t0) / tE
    u2 = u0 * u0 + tau * tau
    return (u2 + 2.0) / np.sqrt(u2 * (u2 + 4.0))


def _chi2_closed_form(d: _Data):
    """(solve, chi2) fonksiyonları; x = [t0, log10 u0, log10 tE].

    Akı ağırlıklı ortalamaya göre merkezlenir: F' = F − F̄. Model fs·A + fb'in doğrusal
    ağırlıklı en küçük kareler çözümü fs = Σw·Ac·F' / Σw·Ac², χ² = χ²_düz − fs·Σw·Ac·F'
    (Ac = A − Ā). fb ≥ 0 iken MulensModel Event.get_chi2 ile aynı χ² (testte karşılaştırılır).
    Serbest çözüm fb < 0 verirse fb = 0 sabitlenip fs yeniden çözülür:
      fs = Σw·A·F / Σw·A² = (S_af + Σw·Ā·F̄) / (S_aa + Σw·Ā²),
      χ² = χ²_serbest + fb² · Σw · S_aa / Σw·A²  (iki parametreli karesel formun kesin
    kısıtlı minimumu; büyük sayıların farkı alınmaz).

    numba varsa aynı toplamlar derlenmiş tek döngüde alınır (_kernel.pspl_solve): tüm noktalar,
    aynı formül; sonuç yuvarlama düzeyinde aynıdır.
    """
    t, flux, w, fmean, chi2_flat = d.t, d.flux, d.w, d.fmean, d.chi2_flat
    sw = float(w.sum())
    wfc = w * (flux - fmean)

    if _kernel.active():
        args = _kernel_args(d, sw, wfc)

        def solve(x):
            return _kernel.pspl_solve(*args, float(x[0]), 10.0 ** float(x[1]), 10.0 ** float(x[2]))

        return solve, _finite_chi2(solve)

    def solve(x):
        a = _magnification(t, x[0], 10.0 ** x[1], 10.0 ** x[2])
        abar = float(w @ a) / sw
        ac = a - abar
        saa = float((w * ac) @ ac)
        saf = float(wfc @ ac)
        fs = saf / saa if saa > 0.0 else 0.0
        fb = fmean - fs * abar
        c = chi2_flat - fs * saf
        if fb >= 0.0:
            return c, fs, fb
        sa2 = saa + sw * abar * abar  # Σw·A²
        return c + fb * fb * sw * saa / sa2, (saf + sw * abar * fmean) / sa2, 0.0

    return solve, _finite_chi2(solve)


def _finite_chi2(solve):
    def chi2(x):
        c = solve(x)[0]
        return c if math.isfinite(c) else 1e300

    return chi2


def _kernel_args(d: _Data, sw: float, wfc: np.ndarray) -> tuple:
    return d.t, d.w, wfc, sw, float(wfc.sum()), d.fmean, d.chi2_flat


def _grid_starts(d: _Data, chi2, t0_cands: list[float]) -> list:
    """Kaba geçiş: her t0 adayı için u0 × tE ızgarasında χ²; adayın en iyi noktası saklanır.
    χ²'ye göre sıralı (χ², t0, u0, tE) listesi. `chi2` yalnız NumPy yolunda kullanılır."""
    pairs = [(u, te) for u in U0_GRID for te in TE_GRID]
    if _kernel.active():
        args = _kernel_args(d, float(d.w.sum()), d.w * (d.flux - d.fmean))
        us, tes = (np.array(x, dtype=float) for x in zip(*pairs))
    starts = []
    for tc in t0_cands:
        if _kernel.active():
            cs = _kernel.pspl_grid(*args, float(tc), us, tes)
            cs = np.where(np.isfinite(cs), cs, 1e300).tolist()
        else:
            cs = [chi2(np.array([tc, np.log10(u), np.log10(te)])) for u, te in pairs]
        starts.append(min((c, tc, u, te) for c, (u, te) in zip(cs, pairs)))
    starts.sort()
    return starts


def _fit(d: _Data, t0_cands: list[float]) -> tuple[PSPLFit, list]:
    """Standart fit: ızgara + en iyi N_FULL başlangıçtan Nelder-Mead + cilalama.
    (fit, ızgara başlangıçları) döndürür."""
    t, chi2_flat = d.t, d.chi2_flat
    solve, chi2 = _chi2_closed_form(d)

    lo = np.array([-np.inf, np.log10(U0_BOUNDS[0]), np.log10(TE_BOUNDS[0])])
    hi = np.array([np.inf, np.log10(U0_BOUNDS[1]), np.log10(TE_BOUNDS[1])])
    bounds = list(zip(lo, hi))

    def run(t0, u0, tE):
        x0 = np.clip([t0, np.log10(u0), np.log10(tE)], lo, hi)
        simplex = [x0]
        for i, step in enumerate((0.2 * 10.0 ** x0[2], LOG_STEP, LOG_STEP)):
            v = x0.copy()
            # Sınırdaki başlangıçta adım içeri yönelir; yoksa kırpılan köşe x0'la çakışır.
            v[i] += step if x0[i] + step <= hi[i] else -step
            simplex.append(v)
        return minimize(chi2, x0, method="Nelder-Mead", bounds=bounds,
                        options=dict(initial_simplex=np.array(simplex)))

    starts = _grid_starts(d, chi2, t0_cands)
    best = None
    for _, tc, u, te in starts[:N_FULL]:
        r = run(tc, u, te)
        if best is None or r.fun < best.fun:
            best = r
    r = run(best.x[0], 10.0 ** best.x[1], 10.0 ** best.x[2])  # yeniden başlatma (cilalama)
    # success=False yalnız değerlendirme sınırıdır (ör. u0 alt sınırına yapışan simpleks küçülemez).
    # Bağımsız yeniden başlatma aynı χ²'yi veriyorsa çözüm yerleşmiştir; iyi oturan güçlü bir olay
    # yalnız bu bayrak yüzünden OLAY YOK olmamalı.
    settled = bool(np.isfinite(r.fun)) and abs(r.fun - best.fun) < RESTART_DCHI2
    if r.fun <= best.fun:
        best = r
    x = best.x
    c, fs, fb = solve(x)
    ok = (bool(best.success) or settled) and bool(np.all(np.isfinite([c, fs, fb])))
    edge = np.minimum(np.abs(x[1:] - lo[1:]), np.abs(x[1:] - hi[1:]))
    at_bound = bool(np.any(edge < BOUND_TOL))
    fit = PSPLFit(float(x[0]), float(10.0 ** x[1]), float(10.0 ** x[2]), float(fs),
                  float(fb), float(c), chi2_flat, len(t) - N_PARAMS, ok, at_bound)
    return fit, starts


# --------------------------------------------------------------------------- #
# Dayanıklı yeniden fit (Tur 2)
# --------------------------------------------------------------------------- #

def fit_pspl_robust(lc: MLLightCurve, start: PSPLFit | None = None,
                    band: str | None = None) -> PSPLFit:
    """Dayanıklı PSPL fiti (soft_l1 kayıp). Hata fırlatmaz; başarısızlıkta converged=False.

    Parametreler [t0, log10 u0, log10 tE, fs, fb]; u0/tE sınırları fit_pspl ile aynı,
    fb ≥ 0 sınırı least_squares'in kutu kısıtıdır (fit_pspl'deki fb ≥ 0 kıskacının karşılığı).
    Başlangıçlar: `start` (kullanılabilirse; None ise standart fit burada yapılır) ve standart
    başlangıç ızgarasının χ²'ye göre en iyi ROBUST_N_GRID noktası (fs/fb o noktada fit_pspl'in
    kapalı formuyla). En düşük dayanıklı kayıplı çözüm seçilir.

    Dönen PSPLFit'te chi2 dayanıklı kayıp DEĞİL, aynı noktalarda düz Σr²'dir (delta_chi2 ve
    standart fitle karşılaştırma aynı birimde); chi2_flat ve dof standart fitle aynıdır.
    """
    if start is None:
        return fit_pspl_pair(lc, band)[1]
    d = _Data()
    try:
        d.load(lc, band)
        if not d.ok:
            return _failed(d.chi2_flat, d.n)
        starts = _grid_only(d)
        return _robust(d, start, starts)
    except Exception:
        return _failed(d.chi2_flat, d.n)


def fit_pspl_pair(lc: MLLightCurve, band: str | None = None,
                  when=None) -> tuple[PSPLFit, PSPLFit | None]:
    """(fit_pspl(lc, band), dayanıklı fit) — ızgara bir kez hesaplanır. Hata fırlatmaz.

    `when(std) -> bool` verilirse ve False dönerse dayanıklı fit yapılmaz, ikinci değer None
    (ör. runner olay dışı kesitte atlar: features.extract orada onu zaten kullanmaz)."""
    std, starts, d = _fit_pspl_full(lc, band)
    if when is not None and not when(std):
        return std, None
    if not d.ok:
        return std, _failed(d.chi2_flat, d.n)
    try:
        return std, _robust(d, std, starts)
    except Exception:
        return std, _failed(d.chi2_flat, d.n)


def _grid_only(d: _Data) -> list:
    """fit_pspl'in kaba ızgarası (aynı adaylar, aynı χ²), χ² sıralı."""
    return _grid_starts(d, _chi2_closed_form(d)[1], _t0_candidates(d.t, d.mag))


def _usable_start(f: PSPLFit | None) -> bool:
    if f is None:
        return False
    vals = (f.t0, f.u0, f.tE, f.fs, f.fb)
    return all(np.isfinite(v) for v in vals) and f.u0 > 0 and f.tE > 0


def _compressed(d: _Data):
    """_robust'un (artık, Jacobian) çifti, least_squares'e 6 satırlık eşdeğer sistemle.

    Artık vektörü [Qᵀf (5), √(2·kayıp)], Jacobian [R; 0] (bkz. _kernel.robust_step). Çözücü tam
    boydaki dizilerle aynı eğimi, aynı adımı ve (_carried_cost ile) aynı kaybı görür."""
    isig, last = np.sqrt(d.w), {}

    def step(p):
        key = p.tobytes()
        if key not in last:  # jac(x), aynı x'teki son fun(x) hesabını kullanır
            t0, lu, lte, fs, fb = p.tolist()
            last.clear()
            last[key] = _kernel.robust_step(d.t, d.flux, isig, t0, 10.0 ** lu, 10.0 ** lte, fs, fb,
                                            ROBUST_F_SCALE)
        return last[key]

    def fun(p):
        _, qf, cost = step(p)
        return np.append(qf, math.sqrt(2.0 * cost) if cost >= 0.0 else float("nan"))

    def jac(p):
        return np.vstack([step(p)[0], np.zeros(5)])

    return fun, jac


def _carried_cost(z: np.ndarray) -> np.ndarray:
    """least_squares `loss`u: kayıp yalnız son satırdan okunur; ağırlıklar zaten uygulanmış (ρ' = 1)."""
    rho = np.zeros((3, z.size))
    rho[0, -1] = z[-1]
    rho[1] = 1.0
    return rho


def _robust(d: _Data, start: PSPLFit | None, grid: list) -> PSPLFit:
    t, flux = d.t, d.flux
    sig = 1.0 / np.sqrt(d.w)
    solve = _chi2_closed_form(d)[0]
    lo = np.array([-np.inf, np.log10(U0_BOUNDS[0]), np.log10(TE_BOUNDS[0]), -np.inf, 0.0])
    hi = np.array([np.inf, np.log10(U0_BOUNDS[1]), np.log10(TE_BOUNDS[1]), np.inf, np.inf])
    ln10 = np.log(10.0)

    def residual(p):
        return (flux - (p[3] * _magnification(t, p[0], 10.0 ** p[1], 10.0 ** p[2]) + p[4])) / sig

    def jac(p):
        # Analitik Jacobian: dA/du = −8 / (u² (u² + 4)^1,5), u² = u0² + τ², τ = (t − t0)/tE.
        u0, tE, fs = 10.0 ** p[1], 10.0 ** p[2], p[3]
        tau = (t - p[0]) / tE
        u2 = u0 * u0 + tau * tau
        u = np.sqrt(u2)
        q = np.sqrt(u2 + 4.0)
        a = (u2 + 2.0) / (u * q)
        g = fs * (-8.0 / (u2 * q ** 3)) / u  # fs · dA/du / u
        jm = np.empty((t.size, 5))
        jm[:, 0] = g * (-tau / tE)
        jm[:, 1] = g * (u0 * u0 * ln10)
        jm[:, 2] = g * (-tau * tau * ln10)
        jm[:, 3] = a
        jm[:, 4] = 1.0
        return -jm / sig[:, None]

    fun, loss, f_scale = residual, "soft_l1", ROBUST_F_SCALE
    if _kernel.active():
        fun, jac, loss, f_scale = *_compressed(d), _carried_cost, 1.0

    x0s = []
    if _usable_start(start):
        x0s.append(np.array([start.t0, np.log10(start.u0), np.log10(start.tE),
                             start.fs, max(start.fb, 0.0)]))
    for _, tc, u, te in grid[:ROBUST_N_GRID]:
        xs = np.array([tc, np.log10(u), np.log10(te)])
        _, fs, fb = solve(xs)
        x0s.append(np.array([tc, xs[1], xs[2], fs, fb]))
    if not x0s:
        return _failed(d.chi2_flat, d.n)

    eps = 1e-6
    best = None
    for x0 in x0s:
        x0 = x0.astype(float)
        x0[1:3] = np.clip(x0[1:3], lo[1:3] + eps, hi[1:3] - eps)
        if not x0[4] > 0.0:  # kutu kısıtında başlangıç kesin içeride olmalı
            x0[4] = eps * max(abs(x0[3]), d.fmean, 1e-300)
        if not np.all(np.isfinite(x0)):
            continue
        r = least_squares(fun, x0, jac=jac, bounds=(lo, hi), loss=loss,
                          f_scale=f_scale, x_scale="jac", max_nfev=ROBUST_MAX_NFEV,
                          ftol=ROBUST_TOL, xtol=ROBUST_TOL)
        if np.isfinite(r.cost) and (best is None or r.cost < best.cost):
            best = r
    if best is None:
        return _failed(d.chi2_flat, d.n)
    x = best.x
    res = residual(x)
    c = float(res @ res)
    ok = bool(best.status > 0) and bool(np.all(np.isfinite(x))) and np.isfinite(c)
    edge = np.minimum(np.abs(x[1:3] - lo[1:3]), np.abs(x[1:3] - hi[1:3]))
    return PSPLFit(float(x[0]), float(10.0 ** x[1]), float(10.0 ** x[2]), float(x[3]),
                   float(x[4]), c, d.chi2_flat, d.n - N_PARAMS, ok,
                   bool(np.any(edge < BOUND_TOL)))
