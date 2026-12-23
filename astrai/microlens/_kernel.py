"""PSPL fitinin derlenmiş çekirdekleri (numba; isteğe bağlı hızlandırıcı).

numba yoksa ya da yüklenemiyorsa `active()` False döner ve fit.py kendi NumPy yolunu kullanır;
iki yol aynı formülleri aynı noktalarda hesaplar, sonuçlar yuvarlama düzeyinde aynıdır
(tests/microlens/test_kernel.py). Testler NumPy yolunu `USE_NUMBA = False` ile seçer.

Kazancın kaynağı: NumPy yolu her χ² için ~46 bin noktalık on kadar geçici dizi kurar; burada tüm
noktalar tek döngüde, ara dizi olmadan toplanır. Hiçbir nokta atılmaz ya da kutulanmaz.
"""
from __future__ import annotations

import math

import numpy as np

try:
    from numba import njit
except Exception:  # noqa: BLE001 - numba yok ya da kurulu numpy/llvmlite ile uyumsuz: NumPy yolu
    njit = None

USE_NUMBA = True  # testlerde kapatılır

# Toplamaların vektörleşmesi için yeniden sıralamaya izin verilir. nnan / ninf bilerek yok:
# sonlu olmayan χ² çağıranda yakalanır, derleyici bu denetimi silmemeli.
_FASTMATH = {"reassoc", "nsz", "contract", "arcp"}
# Tek geçişte Σw(A − Ā)² = Σwb² − (Σwb)²/Σw (b = A − 1). A pencerede neredeyse sabitse (kısa
# kesitte tE = 500 gibi) bu fark basamak kaybeder ve sahte bir χ² çukuru üretebilir; oran bu
# değerin altına inince toplamlar Ā etrafında ikinci bir geçişle yeniden alınır.
_CANCEL_RATIO = 1e-3
_GRID_BLOCK = 2048  # ızgara: 35 modelin hepsi aynı blok önbellekteyken hesaplanır


def active() -> bool:
    """Derlenmiş çekirdekler kullanılsın mı."""
    return USE_NUMBA and njit is not None


def _jit(**kw):
    def wrap(fn):
        if njit is None:
            return fn
        try:
            return njit(cache=True, error_model="numpy", **kw)(fn)
        except RuntimeError:  # yazılabilir önbellek klasörü yok: her süreçte yeniden derlenir
            return njit(error_model="numpy", **kw)(fn)
    return wrap


# Döngü dizinin tamamında (range(t.size)) döner; blok isteyen çağıran dilim verir. [lo, hi)
# sınırlı döngüde numba'nın negatif indis denetimi vektörleşmeyi engelliyor (~5 kat yavaş).
@_jit(fastmath=_FASTMATH)
def _sums(t, w, wfc, t0, u0, tE, shift):
    """Σw·b, Σw·b², Σwfc·b; b = (A − 1) − shift. A − 1 bilerek çıkarmayla alınır: u → ∞ iken
    NumPy yolundaki gibi 0'a yuvarlanır (kesin açılımı t0 = 1e8, fs = −1e43 gibi anlamsız
    çözümlere kapı açıyordu)."""
    k, u02 = 1.0 / tE, u0 * u0
    sb = sbb = sfb = 0.0
    for i in range(t.size):
        tau = (t[i] - t0) * k
        u2 = u02 + tau * tau
        b = (u2 + 2.0) / math.sqrt(u2 * (u2 + 4.0)) - 1.0 - shift
        wb = w[i] * b
        sb += wb
        sbb += wb * b
        sfb += wfc[i] * b
    return sb, sbb, sfb


@_jit()
def _close(t, w, wfc, sw, swfc, fmean, chi2_flat, t0, u0, tE, sb, sbb, sfb):
    """Toplamlardan (χ², fs, fb): fit._chi2_closed_form'daki kapalı form."""
    bbar = sb / sw
    saa = sbb - sb * bbar
    saf = sfb - bbar * swfc
    if not saa > _CANCEL_RATIO * sbb:
        s1, s2, s3 = _sums(t, w, wfc, t0, u0, tE, bbar)
        d = s1 / sw  # ilk ortalamanın yuvarlama artığı
        saa, saf, bbar = s2 - s1 * d, s3 - d * swfc, bbar + d
    abar = 1.0 + bbar
    fs = saf / saa if saa > 0.0 else 0.0
    fb = fmean - fs * abar
    c = chi2_flat - fs * saf
    if fb >= 0.0:
        return c, fs, fb
    sa2 = saa + sw * abar * abar
    return c + fb * fb * sw * saa / sa2, (saf + sw * abar * fmean) / sa2, 0.0


@_jit()
def pspl_solve(t, w, wfc, sw, swfc, fmean, chi2_flat, t0, u0, tE):
    """Tek (t0, u0, tE) için (χ², fs, fb); fb ≥ 0 kıskacı dahil."""
    sb, sbb, sfb = _sums(t, w, wfc, t0, u0, tE, 0.0)
    return _close(t, w, wfc, sw, swfc, fmean, chi2_flat, t0, u0, tE, sb, sbb, sfb)


@_jit()
def pspl_grid(t, w, wfc, sw, swfc, fmean, chi2_flat, t0, u0s, tEs):
    """Bir t0 için u0s[k], tEs[k] çiftlerinin χ²'leri (pspl_solve ile aynı formül)."""
    m, n = u0s.size, t.size
    acc = np.zeros((m, 3))
    for lo in range(0, n, _GRID_BLOCK):
        tb, wb, fb = t[lo:lo + _GRID_BLOCK], w[lo:lo + _GRID_BLOCK], wfc[lo:lo + _GRID_BLOCK]
        for k in range(m):
            sb, sbb, sfb = _sums(tb, wb, fb, t0, u0s[k], tEs[k], 0.0)
            acc[k, 0] += sb
            acc[k, 1] += sbb
            acc[k, 2] += sfb
    out = np.empty(m)
    for k in range(m):
        out[k] = _close(t, w, wfc, sw, swfc, fmean, chi2_flat, t0, u0s[k], tEs[k],
                        acc[k, 0], acc[k, 1], acc[k, 2])[0]
    return out


# Dayanıklı fitin artığı ve Jacobian'ı: eleman eleman, toplama yok; fastmath gerekmez.
@_jit()
def pspl_residual(t, flux, isig, t0, u0, tE, fs, fb, out):
    """out = (akı − (fs·A + fb))/σ."""
    u02 = u0 * u0
    for i in range(t.size):
        tau = (t[i] - t0) / tE
        u2 = u02 + tau * tau
        out[i] = (flux[i] - (fs * ((u2 + 2.0) / math.sqrt(u2 * (u2 + 4.0))) + fb)) * isig[i]
    return out


@_jit()
def pspl_jacobian(t, isig, t0, u0, tE, fs, out):
    """Artığın [t0, log10 u0, log10 tE, fs, fb] türevi (n × 5): fit._robust'taki analitik form."""
    u02, ln10 = u0 * u0, math.log(10.0)
    for i in range(t.size):
        tau = (t[i] - t0) / tE
        u2 = u02 + tau * tau
        p = u2 * (u2 + 4.0)
        s = math.sqrt(p)
        k = -isig[i]
        g = k * (fs * -8.0 / (p * s))  # fs · dA/du / u = −8·fs / (u² (u² + 4))^1,5
        out[i, 0] = g * (-tau / tE)
        out[i, 1] = g * (u02 * ln10)
        out[i, 2] = g * (-tau * tau * ln10)
        out[i, 3] = k * ((u2 + 2.0) / s)
        out[i, 4] = k
    return out
