"""İkili mercek modeli oturtma: adayın yoldaşı gezegen mi (q < 0,03), yıldız mı?

Eğri uyarlamalı kutulanır; (s, q, alfa) ızgarası, t0, u0 ve tE'nin sabit başlangıç değerleriyle (PSPL çözümü ve birkaç kaydırılmışı)
taranır. Yedi parametre ancak en iyi başlangıçlar iyileştirilirken serbesttir; son χ² ham noktalarla hesaplanır.
Çıktı: gezegen ve yıldız tarafındaki en iyi χ² ve kütle oranları. Büyütme: VBMicrolensing (Bozza). Paralaks ve yörünge hareketi yok.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

Q_STAR = 0.03
FLOOR = 0.001   # akı modeli ve kutulama için bağıl hata tabanı
MAX_BINS = 450
LOG_S = np.log(np.array([0.3, 0.45, 0.62, 0.78, 0.92, 1.08, 1.28, 1.6, 2.2, 3.2, 4.6, 7.0, 11.0]))
LOG_Q = np.log(np.array([1e-4, 6e-4, 3e-3, 1.3e-2, 5e-2, 0.17, 0.6]))
ALPHA = np.arange(16) * math.pi / 8 + 0.13
N_RESCORE = 300     # ince kutuyla yeniden puanlanan kaba çözüm (taraf başına)
N_FORCED = 14      # iki tepeli çözümden gelen, elemesiz iyileştirilen başlangıç (taraf başına)
LOG_Q_ANOMALY = np.log(np.array([1e-5, 1e-4, 4e-4, 1.5e-3, 5e-3, 0.015, 0.04, 0.12, 0.4]))


def adaptive_bins(t, f, s, max_bins=MAX_BINS, centers=()):
    """Doğrusal gidişten sapma anlamlıysa bölünen parçalar; uzun boşluklar bölünür.

    centers: [(an, süre)]; bu tepelerin çevresinde kutu, tepeye uzaklığın 1/8'ini ve sürenin 1/12'sini aşmaz (kısa tepenin şekli kaybolmasın).
    """
    w = 1 / s ** 2
    cut = np.r_[0, np.flatnonzero(np.diff(t) > 0.15) + 1, len(t)]
    seg = [(a, b) for a, b in zip(cut[:-1], cut[1:])]
    c = [np.r_[0, np.cumsum(x)] for x in (w, w * (t - t[0]), w * f, w * (t - t[0]) ** 2, w * (t - t[0]) * f, w * f * f)]

    def cost(a, b):
        n, x, y, xx, xy, yy = (k[b] - k[a] for k in c)
        d = n * xx - x * x
        sl = (n * xy - x * y) / d if b - a > 2 and d > 0 else 0.0
        return max(yy - y * y / n - sl * (n * xy - x * y) / n, 0.0) - (b - a - 2)

    out, heap = [], [(cost(a, b), a, b) for a, b in seg]
    while heap:
        heap.sort(reverse=True)
        k, a, b = heap.pop(0)
        span, mid = t[b - 1] - t[a], 0.5 * (t[b - 1] + t[a])
        wide = span > 6.0 or any(span > max(max(abs(mid - x) - 0.5 * span, 0.0) / 8, d / 12) for x, d in centers)
        if b - a >= 2 and ((k > 2 * math.sqrt(2 * max(b - a, 1)) and len(out) + len(heap) < max_bins) or wide):
            m = (a + b) // 2
            heap += [(cost(a, m), a, m), (cost(m, b), m, b)]
        else:
            out.append((a, b))
    out.sort()
    a = np.array(out)
    sw = c[0][a[:, 1]] - c[0][a[:, 0]]
    return (c[1][a[:, 1]] - c[1][a[:, 0]]) / sw + t[0], (c[2][a[:, 1]] - c[2][a[:, 0]]) / sw, 1 / np.sqrt(sw)


class Fitter:
    def __init__(self, t, mag, err):
        import VBMicrolensing
        self.v = VBMicrolensing.VBMicrolensing()
        self.v.RelTol, self.v.Tol = 1e-3, 1e-2
        o = np.argsort(t)
        t, mag, err = (np.asarray(x, float)[o] for x in (t, mag, err))
        f = 10 ** (-0.4 * (mag - np.median(mag)))
        s = np.maximum(f * err * 0.921034, 1e-9)
        z, sea = (f - 1) / s, np.cumsum(np.r_[0, np.diff(t) > 30])
        keep = np.zeros(len(t), bool)
        for j in np.unique(sea):
            q = np.flatnonzero(sea == j)
            if len(q) > 200 and np.abs(np.convolve(z[q], np.ones(8), "same")).max() / math.sqrt(8) > 7:
                keep[q] = True
        if not keep.any():
            keep[:] = True
        self.raw = (t[keep], f[keep], s[keep])
        self.t, self.f, self.s = adaptive_bins(*self.raw)
        self.s = np.hypot(self.s, FLOOR * self.f)
        self.n = 0

    def _res(self, a):
        w = 1 / self.s ** 2
        x = a - 1
        sw, sx, sy = w.sum(), (w * x).sum(), (w * self.f).sum()
        sxx, sxy = (w * x * x).sum(), (w * x * self.f).sum()
        d = sw * sxx - sx * sx
        fs = (sw * sxy - sx * sy) / d if d > 0 else 0.0
        fs = min(max(fs, 0.0), 1.15)  # kaynak akısı tabandan belirgin büyük olamaz
        return (self.f - fs * x - (sy - fs * sx) / sw) / self.s

    def residual(self, p):
        self.n += 1
        try:
            a = np.array(self.v.BinaryLightCurve([float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5]), float(p[6])], self.t)[0])
        except Exception:  # noqa: BLE001
            return np.full(len(self.t), 1e3)
        return self._res(a) if np.isfinite(a).all() else np.full(len(self.t), 1e3)

    def rebin(self, starts) -> None:
        """Oturmaların tepeleri ve artıkların en belirgin anları çevresinde ince kutularla yeniden kutula."""
        c = []
        for t0, u0, te in starts:
            if te * max(u0, 0.05) < 20:
                c.append((t0, max(te * min(max(u0, 0.05), 1.0), 0.03)))
            for ta in self.anomaly_times(t0, u0, te):
                c.append((ta, 0.1))
        out = []
        for x in c:
            if all(abs(x[0] - y[0]) > 0.3 * y[1] or x[1] < 0.5 * y[1] for y in out):
                out.append(x)
        t, f, s = self.raw
        self.t, self.f, self.s = adaptive_bins(t, f, s, 700, out[:6])
        self.s = np.hypot(self.s, FLOOR * self.f)

    def pspl(self, t0, u0, te):
        u2 = u0 * u0 + ((self.t - t0) / te) ** 2
        return self._res((u2 + 2) / np.sqrt(u2 * (u2 + 4)))

    def starts(self, guesses) -> list:
        """Ham PSPL çözümleri; kendileri, kutulu veride yeniden oturtulmuşları ve sapma bölgesi maskelenmiş hâlleri."""
        out = []

        def add(x):
            if all(abs(x[0] - y[0]) > 0.03 * x[2] or abs(math.log(x[2] / y[2])) > 0.1 for y in out):
                out.append(tuple(float(v) for v in x))

        for t0, u0, te in guesses:
            u0, te = min(max(u0, 1e-3), 3.0), min(max(te, 0.03), 300.0)
            add((t0, u0, te))
            x, mask = [t0, math.log(u0), math.log(te)], np.ones(len(self.t), bool)
            for k in range(3):
                fun = lambda p: self.pspl(p[0], math.exp(min(p[1], 1.5)), math.exp(min(max(p[2], -4), 5.7))) * mask  # noqa: B023,E731
                try:
                    x = least_squares(fun, x, x_scale=[0.1 * te, 0.3, 0.2], loss="linear" if k else "soft_l1", f_scale=3, max_nfev=60).x
                except (ValueError, np.linalg.LinAlgError):
                    break
                c = (x[0], math.exp(min(x[1], 1.5)), math.exp(min(max(x[2], -4), 5.7)))
                add(c)
                z = np.abs(self.pspl(*c))
                mask = z < max(5.0, float(np.quantile(z, 0.75)))
        return out[:5]

    def fit(self, starts, n_mid=25, n_top=10, n_raw=5):
        """starts: [(t0, u0, tE), ...]; PSPL çözümleri."""
        coarse = []                       # kaba tarama az kutuyla: on binlerce model
        for t0, u0, te in starts:
            te = min(max(te, 0.03), 300.0)
            for ls in LOG_S:
                for lq in LOG_Q:
                    for al in ALPHA:
                        coarse.append(self._seed(ls, lq, al, t0, u0, te))
            for ls in LOG_S[(LOG_S > math.log(0.55)) & (LOG_S < math.log(1.7))]:   # rezonans bölgesi: tepe kaymış olabilir
                for lq in LOG_Q[3:]:
                    for al in ALPHA:
                        for dt, ku, kt in ((-0.15, 1, 1), (0.15, 1, 1), (0, 0.4, 1.3), (0, 1.8, 0.8)):
                            coarse.append(self._seed(ls, lq, al, t0 + dt * te, u0 * ku, te * kt))
            for ta in self.anomaly_times(t0, u0, te):
                coarse += self._anomaly_seeds(ta, t0, u0, te)
        coarse = [c for c in coarse if math.isfinite(c[0])]
        coarse.sort(key=lambda c: c[0])
        self.rebin(starts)                # iyileştirme ince kutularla: kısa tepelerin şekli korunur
        forced = self.two_bump_seeds(starts)
        star = math.log(Q_STAR)
        coarse = [c for c in coarse if c[1][1] < star][:N_RESCORE] + [c for c in coarse if c[1][1] >= star][:N_RESCORE]
        first = [c for c in coarse if c[1][1] < star][:15] + [c for c in coarse if c[1][1] >= star][:15]    # kaba kutuda en iyiler, yeniden puandan bağımsız kalır
        coarse = sorted(((float((self.residual(c[1]) ** 2).sum()), c[1]) for c in coarse), key=lambda c: c[0])
        res = []
        for side in (False, True):          # iki tarafı ayrı ayrı iyileştir ki karşılaştırma adil olsun
            pick = lambda x: [c for c in x if (c[1][1] >= math.log(Q_STAR)) == side]  # noqa: B023,E731
            pool = pick(coarse)[:n_mid] + pick(forced)[:N_FORCED] + pick(first)
            lo, hi = (math.log(Q_STAR), 0.0) if side else (math.log(1e-6), math.log(Q_STAR))
            mid = [self._refine(c[1], lo, hi, 14) for c in pool]
            mid.sort(key=lambda c: c[0])
            top = [self._refine(c[1], lo, hi, 60) for c in mid[:n_top]]
            pool, keep = sorted(top + mid, key=lambda c: c[0]), []
            for c in pool:                  # birbirinden farklı en iyi çözümler
                if all(abs(c[1][0] - k[1][0]) + 0.5 * abs(c[1][1] - k[1][1]) > 0.1 for k in keep):
                    keep.append(c)
            res.append(self._polish(keep[:n_raw], lo, hi))
        return res

    def _polish(self, cands, lo, hi):
        """Kutulama ve taban hatası ayırt etme gücünü düşürür; son iyileştirme ve χ² ham noktalarla yapılır."""
        binned = (self.t, self.f, self.s)
        self.t, self.f, self.s = self.raw
        try:
            first = [self._refine(c[1], lo, hi, 6) for c in cands]
            first.sort(key=lambda c: c[0])
            return min([self._refine(c[1], lo, hi, 25) for c in first[:2]] + first, key=lambda c: c[0])
        finally:
            self.t, self.f, self.s = binned

    def _two(self, p):
        """Ana yıldızın tepesi + yoldaşın tepesi (sonlu kaynaklı), ortak kaynak akısı. p: t0, ln u0, ln tE, tp, ln up, ln tEp, ln rho_p."""
        a = self._point(p[0], math.exp(p[1]), math.exp(p[2]))
        k = np.abs(self.t - p[3]) < 15 * math.exp(p[5]) + 0.05
        if k.any():
            a = a.copy()
            a[k] += np.array(self.v.ESPLLightCurve([float(p[4]), float(p[5]), float(p[3]), float(p[6])], self.t[k])[0]) - 1
        return a

    def _point(self, t0, u0, te):
        u2 = u0 * u0 + ((self.t - t0) / te) ** 2
        return (u2 + 2) / np.sqrt(u2 * (u2 + 4))

    def two_bump(self, starts, n_host=4) -> list:
        """İki tepeli toplamsal çözümler: [(χ², p), ...]. Kısa tepe yoldaşın, uzun tepe ana yıldızın sayılır."""
        init = []
        for t0, u0, te in starts:
            te = min(max(te, 0.03), 300.0)
            if te < 5.0:                      # oturma kısa tepede: ana yıldızın sönük izi aranır
                for th in (3.0, 10.0, 30.0):
                    if th > 2 * te:
                        for k in (-6, -3, -1.5, -0.7, 0.7, 1.5, 3, 6):
                            for uh in (0.1, 0.7):
                                for rp in (0.1, 1.5):
                                    init.append([t0 + k * th, math.log(uh), math.log(th), t0, math.log(max(u0, 0.02)), math.log(te / max(rp, 1)), math.log(rp)])
            if te > 0.5:                      # oturma ana yıldızda: sapma anları yoldaşın tepesi
                for ta in self.anomaly_times(t0, u0, te):
                    for rt in (0.01, 0.04, 0.12):
                        for up in (0.1, 0.8):
                            init.append([t0, math.log(max(u0, 1e-3)), math.log(te), ta, math.log(up), math.log(max(rt * te, 0.02)), math.log(0.3)])

        def res(p):
            try:
                z = self._res(self._two(p))
            except Exception:  # noqa: BLE001
                return np.full(len(self.t), 1e3)
            return np.clip(np.nan_to_num(z, nan=1e3), -1e4, 1e4)

        init = sorted(((float((res(p) ** 2).sum()), p) for p in init), key=lambda c: c[0])
        big = [c for c in init if c[1][6] > 0]     # kaynağı yoldaşın Einstein yarıçapından büyük başlangıçlar da denensin
        out = []
        for _, p in init[: 2 * n_host] + [c for c in big[: 2 * n_host] if c not in init[: 2 * n_host]]:
            sc = np.array([0.2 * math.exp(p[2]), 0.3, 0.2, 0.1 * math.exp(p[5]) + 0.002, 0.3, 0.2, 0.3])
            lo = np.array([p[0] - 200, -7, math.log(0.5), p[3] - 3, -7, math.log(0.008), math.log(1e-3)])
            hi = np.array([p[0] + 200, 2, math.log(400), p[3] + 3, 1.6, math.log(40), math.log(8)])
            try:
                q = least_squares(res, np.clip(p, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), x_scale=sc, max_nfev=30, diff_step=1e-4)
            except (ValueError, np.linalg.LinAlgError):
                continue
            c = (2 * q.cost, q.x)
            if all(abs(c[1][0] - k[1][0]) > 0.2 * math.exp(k[1][2]) or abs(c[1][2] - k[1][2]) > 0.2 or abs(c[1][3] - k[1][3]) > 0.1 for k in out):
                out.append(c)
        out.sort(key=lambda c: c[0])
        return out[:n_host]

    def two_bump_seeds(self, starts) -> list:
        """İki tepeli çözümün geometrisinden ikili mercek başlangıçları (Gould ve Loeb 1992 yöntemi): q = (tEp / tE)², ayrım tepelerin konumundan."""
        out = []
        for _, p in self.two_bump(starts):
            te, q0 = math.exp(p[2]), min(math.exp(2 * (p[5] - p[2])), 1.0)
            tn, uh, up, rp = (p[3] - p[0]) / te, math.exp(p[1]), math.exp(p[4]), math.exp(p[6])
            for fq in (0.4, 1.0, 2.5, None):  # None: aynı geometri, yıldız kütleli yoldaş
                q = 0.1 if fq is None else min(max(q0 * fq, 2e-6), 1.0)
                r = math.sqrt(q)
                rho = min(max(rp * math.sqrt(q0), 1.1e-4), 0.25)
                for u in (uh, -uh):
                    for off in (up, -up):
                        u1 = u - off * math.sqrt(q0)
                        for k in (0.0, math.pi):
                            al = math.atan2(-u1, tn) + k
                            d = self.side * (u1 * math.sin(al) - tn * math.cos(al))
                            sep = (d + math.sqrt(d * d + 4)) / 2
                            if 0.1 < sep < 20:
                                x = np.array([math.log(sep), math.log(q), u, al, math.log(rho), math.log(te * math.sqrt(1 + q)), p[0]])
                                out.append((float((self.residual(x) ** 2).sum()), x))
        out = [c for c in out if math.isfinite(c[0])]
        out.sort(key=lambda c: c[0])
        return out

    def anomaly_times(self, t0, u0, te, n=3) -> list[float]:
        """PSPL artıklarının en belirgin olduğu, birbirinden ayrık zamanlar."""
        z, out = np.abs(self.pspl(t0, u0, te)), []
        while len(out) < n and z.max() > 4:
            ta = float(self.t[int(np.argmax(z))])
            out.append(ta)
            z[np.abs(self.t - ta) < max(0.05 * te, 0.1)] = 0
        return out

    def _anomaly_seeds(self, ta, t0, u0, te) -> list:
        """Kaynağın ta anında iki cismin eksenini gezegen kostiği yakınında kestiği başlangıçlar."""
        out, tn = [], (ta - t0) / te
        for u in (u0, -u0):
            for k in (0.0, math.pi):
                al = math.atan2(-u, tn) + k
                d = self.side * (u * math.sin(al) - tn * math.cos(al))
                sep = (d + math.sqrt(d * d + 4)) / 2
                if not 0.1 < sep < 20:
                    continue
                for lq in LOG_Q_ANOMALY:
                    r = math.exp(lq / 2)      # yoldaşın Einstein yarıçapı: kaymalar bununla ölçeklenir
                    for ds in (-1.0, 0.0, 1.0):
                        for off in (-1.2, -0.4, 0.4, 1.2):
                            s1 = sep + ds * r * sep ** 2 / (1 + sep ** 2)
                            if s1 < 0.1:
                                continue
                            p = np.array([math.log(s1), lq, u, al + off * r / max(math.hypot(u, tn), 0.05), math.log(2e-3), math.log(te), t0])
                            out.append((float((self.residual(p) ** 2).sum()), p))
        return out

    def _seed(self, ls, lq, al, t0, u0, te):
        s, q = math.exp(ls), math.exp(lq)
        out = (math.inf, None)
        # merkez birincil cisim ya da (geniş yörüngede) yoldaşın kendisi: tepe hangisine aitse
        opts = [(u0, t0, te * math.sqrt(1 + q))]
        if s > 1.5:
            d, r = s - 1 / s, math.sqrt(q / (1 + q))
            if r > 0.005:
                te2 = min(te / r, 200.0)
                opts.append((self.side * d * math.sin(al) * -1 + u0 * r, t0 - self.side * d * math.cos(al) * te2, te2))
        for u, t_, e in opts:
            p = np.array([ls, lq, u, al, math.log(2e-3), math.log(e), t_])
            c = float((self.residual(p) ** 2).sum())
            if c < out[0]:
                out = (c, p)
        return out

    @property
    def side(self) -> float:
        """Küçük cismin hangi tarafta olduğu (VBMicrolensing kuralı), bir kez ölçülür."""
        if not hasattr(self, "_side"):
            m = lambda x: self.v.BinaryMag2(3.0, 1e-3, x, 0.0, 1e-3)  # noqa: E731
            self._side = 1.0 if m(3 - 1 / 3) > m(-3 + 1 / 3) else -1.0
        return self._side

    def _refine(self, p, lqlo, lqhi, nfev):
        sc = np.array([0.1, 0.5, 0.1, 0.2, 0.7, 0.1, 0.1 * math.exp(p[5])])
        lo = np.array([math.log(0.1), lqlo, -8, -50, math.log(1e-4), math.log(0.02), p[6] - 60]) / sc
        hi = np.array([math.log(20), lqhi, 8, 50, math.log(0.3), math.log(500), p[6] + 60]) / sc
        x0 = np.clip(p / sc, lo + 1e-6, hi - 1e-6)
        try:
            r = least_squares(lambda x: self.residual(x * sc), x0, bounds=(lo, hi), max_nfev=nfev, diff_step=1e-4)
            return 2 * r.cost, r.x * sc
        except (ValueError, np.linalg.LinAlgError):
            return math.inf, p


def classify(t, mag, err, guesses, max_red=1.2) -> dict:
    """Bir adayın en iyi gezegen ve yıldız çözümleri. `fit_ok` yanlışsa model veriyi açıklamıyor: karar verilmez."""
    f = Fitter(t, mag, err)
    p, s = f.fit(f.starts(guesses))
    best, dof = min(p, s, key=lambda c: c[0]), max(len(f.raw[0]) - 9, 5)
    return dict(chi_planet=float(p[0]), chi_star=float(s[0]), q=math.exp(best[1][1]), s=math.exp(best[1][0]),
                q_planet=math.exp(p[1][1]), q_star=math.exp(s[1][1]), bins=len(f.t), red=float(best[0] / dof),
                fit_ok=bool(best[0] / dof < max_red), dchi=float(p[0] - s[0]), n_model=f.n)


STAR_DCHI2 = 9.0   # yıldız çözümü gezegen çözümünden en az bu kadar iyiyse aday "çift yıldız" sayılır


def is_star(r: dict) -> bool:
    """Yalnız model veriyi açıklıyorsa ve yıldız çözümü açıkça daha iyiyse; kararsız adaya dokunulmaz."""
    return bool(r["fit_ok"] and r["dchi"] > STAR_DCHI2)
