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
_INSERTION_MAX = 512  # daha kalabalık kutuda O(n²) araya sokma pahalı: çağıran np.lexsort kullanır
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


@_jit()
def order_in_bins(idx, mag):
    """np.lexsort((mag, idx)) ile aynı sıra; idx artan olmalı (kararlı, kutu kutu sıralama).

    _INSERTION_MAX'tan kalabalık kutu varsa boş dizi döner. (numba'nın np.argsort'u burada
    kullanılmaz: derlemesi diğer tüm çekirdeklerin toplamından uzun sürüyor.)"""
    n = idx.size
    order = np.arange(n)
    lo = 0
    while lo < n:
        hi = lo + 1
        while hi < n and idx[hi] == idx[lo]:
            hi += 1
        if hi - lo > _INSERTION_MAX:
            return order[:0]
        for i in range(lo + 1, hi):
            k, v = i, mag[i]
            while k > lo and mag[order[k - 1]] > v:
                order[k] = order[k - 1]
                k -= 1
            order[k] = i
        lo = hi
    return order


# --- Dayanıklı fitin adım denklemi ---------------------------------------------------------------
# scipy'nin güven bölgesi çözücüsü her adımda n × 5'lik ağırlıklı Jacobian J ile artık f'i yalnız
# ‖J·s‖, Jᵀf ve J'nin tekil değer ayrışımı üzerinden kullanır; J = Q·R için R ve Qᵀf bunların
# hepsini yuvarlama düzeyinde aynı verir. [J | f] bloklar halinde Householder yansıtmalarıyla 6 × 6'ya
# indirilir (JᵀJ kurulmaz: koşul sayısı karesine çıkmaz). Çözücü, başlangıçlar ve durma kuralı değişmez.
# Tek fark: scipy'nin tam rank eşiği satır sayısıyla ölçeklenir (EPS·m·s₀), burada m = 6'dır; yalnız
# tekil değer oranı 1e-15 ile 1e-11 arasındayken başka dal seçilebilir (ölçülen 816 başlangıçta
# durum, nfev ve njev tam boy sistemle aynı).
_QR_BLOCK = 1024
_EPS = 2.220446049250313e-16  # scipy'nin J_scale alt sınırı


@_jit(fastmath=_FASTMATH)
def _dot(a, b):
    s = 0.0
    for i in range(a.size):
        s += a[i] * b[i]
    return s


@_jit(fastmath=_FASTMATH)
def _sum(a):
    s = 0.0
    for i in range(a.size):
        s += a[i]
    return s


@_jit(fastmath=_FASTMATH)
def _axpy(c, x, y):
    for i in range(x.size):
        y[i] += c * x[i]


@_jit()
def _triangularize(W, m):
    """W'nin satırları matrisin sütunlarıdır (ilk m eleman dolu); yerinde üst üçgene indirger."""
    k = W.shape[0]
    for j in range(min(k, m)):
        a = W[j, j:m]
        s = math.sqrt(_dot(a, a))
        if s == 0.0:
            continue
        r = -s if a[0] > 0.0 else s
        a[0] -= r
        c = -2.0 / _dot(a, a)
        for i in range(j + 1, k):
            b = W[i, j:m]
            _axpy(c * _dot(a, b), a, b)
        a[:] = 0.0
        a[0] = r


@_jit()
def robust_step(t, flux, isig, t0, u0, tE, fs, fb, f_scale):
    """(R 5 × 5, Qᵀf, kayıp): soft_l1 ile ağırlıklanmış J ve f'in sıkıştırılmışı.

    r ve J fit._robust'taki residual / jac ile aynı formül; ağırlıklar scipy'nin
    scale_for_robust_loss_function'ı (z = (r/C)², ρ = 2(√(1+z) − 1)); kayıp = ½·C²·Σρ(z)."""
    n, u02, ln10 = t.size, u0 * u0, math.log(10.0)
    W, rho = np.zeros((6, _QR_BLOCK + 6)), np.empty(_QR_BLOCK)
    loss, top = 0.0, 0
    for lo in range(0, n, _QR_BLOCK):
        tb, yb, sb = t[lo:lo + _QR_BLOCK], flux[lo:lo + _QR_BLOCK], isig[lo:lo + _QR_BLOCK]
        m = tb.size
        w0, w1, w2 = W[0, top:top + m], W[1, top:top + m], W[2, top:top + m]
        w3, w4, w5 = W[3, top:top + m], W[4, top:top + m], W[5, top:top + m]
        for i in range(m):
            tau = (tb[i] - t0) / tE
            u2 = u02 + tau * tau
            p = u2 * (u2 + 4.0)
            s = math.sqrt(p)
            a = (u2 + 2.0) / s
            r = (yb[i] - (fs * a + fb)) * sb[i]
            z = r / f_scale
            q = 1.0 + z * z
            rq = math.sqrt(q)
            rho[i] = rq - 1.0
            js = math.sqrt(max(1.0 / (q * rq), _EPS))
            k = -sb[i] * js
            g = k * (fs * -8.0 / (p * s))
            w0[i] = g * (-tau / tE)
            w1[i] = g * (u02 * ln10)
            w2[i] = g * (-tau * tau * ln10)
            w3[i] = k * a
            w4[i] = k
            w5[i] = r / (rq * js)
        loss += _sum(rho[:m])
        _triangularize(W, top + m)
        top = 6
    return W[:5, :5].T.copy(), W[5, :5].copy(), loss * f_scale * f_scale


def warm_up() -> None:
    """Çekirdekleri derler ya da diskteki önbellekten yükler (numba yoksa bir şey yapmaz)."""
    if not active():
        return
    t = np.linspace(-1.0, 1.0, 8)
    one = np.ones(8)
    args = (t, one, one, 8.0, 8.0, 1.0, 1.0, 0.0)
    pspl_solve(*args, 0.5, 1.0)
    pspl_grid(*args, np.array([0.5]), np.array([1.0]))
    order_in_bins(np.repeat(np.arange(2), 4), one)
    robust_step(t, one, one, 0.0, 0.5, 1.0, 1.0, 0.0, 2.0)
