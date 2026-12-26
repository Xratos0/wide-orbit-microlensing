"""test11: sürüm 1.1 ve 1.2 adayı gerçek Roman gürültüsünde (plan: docs/arastirma/2026-12-26-gercek-gurultu-plani.md).

    python -X utf8 -m benchmark.roman_noise --fetch --data KLASOR          # M13 poz katalogları, MAST program 1055 (dedektör başına ~5 dk)
    python -X utf8 -m benchmark.roman_noise --pool --data KLASOR           # gerçek yıldızlardan gürültü dizileri
    python -X utf8 -m benchmark.roman_noise --freeze
    python -X utf8 -m benchmark.roman_noise --rows test11.jsonl --data KLASOR --binml KLASOR
    python -X utf8 -m benchmark.roman_noise --score test11.jsonl

Aynı benzetim olayı üç gürültüyle gözlenir: G benzetimin Gauss gürültüsü; K gerçek z dizisi, hatalar o parlaklıkta ortanca saçılmaya ölçeklenmiş;
R gerçek z dizisi, hatalar kataloğun bildirdiği gibi. Sondaki p: eğri `prepare`'den geçmiştir (sürüm 1.2 adayı). z = (akı - yıldızın ortancası) / bildirilen hata. İmzalı indirme adresleri yazdırılmaz.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import json
import math
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from astrai.wide import finite as FI
from astrai.wide import heavy as H
from astrai.wide import triage as T
from astrai.wide import v1, v1_2
from astrai.wide.flare_fit import flare_features
from astrai.wide.prepare import prepare
from astrai.wide.strong import longest_run
from benchmark import vet_binml_rows as R
from benchmark.lensfit_blind_test import rate
from benchmark.vet_blind_test import OUT, sha
from benchmark.vet_rows import _row
from benchmark.vet_sim import SEASONS

LIST = T.REPO / "benchmark" / "roman_m13_l2.csv.gz"          # obs_id, t_min (MJD); MAST CAOM TAP, 26 Aralık 2026
PLAN = T.REPO / "docs" / "arastirma" / "2026-12-26-gercek-gurultu-plani.md"
FREEZE, RESULT = OUT / "test11_freeze.json", OUT / "test11_result.json"
PILOT = "wfi09"                                               # yalnız geliştirmede kullanıldı, teste girmez
SETS = {"flat": 1500, "single": 1500, "bstar": 500, "planet_wide": 600, "planet_close": 300}
OFFSET, NOISE, STEP = 8_000_000, ("G", "Gp", "K", "Kp", "Rp"), 9           # 9 poz x 1,37 dk = 12,3 dk, GBTDS aralığı
API = "https://mast.stsci.edu/search/roman/api/v0.1/retrieve_product"
COLS = ["ra_psf", "dec_psf", "aper04_flux", "aper04_flux_err"]
MAG = (17.0, 25.0)
_P: dict = {}


def listing(det: str) -> pd.DataFrame:
    d = pd.read_csv(LIST)
    return d[d.obs_id.str.contains(f"_{det}_")].sort_values("t_min").reset_index(drop=True)


def fetch(data: Path, dets: list[str]) -> None:
    import pyarrow.parquet as pq
    import requests

    def one(j) -> int:
        ob, out = j
        for k in range(6):
            try:
                u = requests.get(API, params={"product_name": f"{ob}_cat.parquet"}, allow_redirects=False, timeout=120).headers.get("Location")
                g = requests.get(u, timeout=180) if u else None
                if g is not None and g.status_code == 200:
                    tmp = out.with_suffix(".part")
                    pq.write_table(pq.read_table(io.BytesIO(g.content), columns=COLS), tmp)
                    tmp.rename(out)
                    return 0
            except Exception:  # noqa: BLE001 - yeniden denenir; adres hataya yazılmaz
                pass
            time.sleep(2 * (k + 1) + random.random())
        return 1

    for det in dets:
        (data / det).mkdir(parents=True, exist_ok=True)
        jobs = [(o, data / det / f"{o}.parquet") for o in listing(det).obs_id]
        jobs = [j for j in jobs if not j[1].exists()]
        with cf.ThreadPoolExecutor(12) as ex:
            print(det, len(jobs), "eksik kalan", sum(ex.map(one, jobs)), flush=True)


def curves(folder: Path, det: str) -> list[dict]:
    """Blok başına ışık eğrileri: ortadaki poza eşleme, poz başına kayma ve sıfır noktası düzeltmesi."""
    from scipy.spatial import cKDTree
    o = listing(det)
    o = o[[(folder / f"{x}.parquet").exists() for x in o.obs_id]].reset_index(drop=True)
    blk, out = np.cumsum(np.r_[0, np.diff(o.t_min) > 0.2]), []
    for b in np.unique(blk):
        cat = [pd.read_parquet(folder / f"{x}.parquet") for x in o.obs_id[blk == b]]
        cat = [c[np.isfinite(c.ra_psf) & np.isfinite(c.dec_psf)] for c in cat]
        r = cat[len(cat) // 2]
        r = r[r.aper04_flux > 0]
        if len(r) < 50:
            continue
        ra0, de0 = r.ra_psf.median(), r.dec_psf.median()
        xy = lambda c: np.c_[(c.ra_psf - ra0) * math.cos(math.radians(de0)), c.dec_psf - de0] * 3600  # noqa: B023,E731
        tree, n = cKDTree(xy(r)), len(r)
        f, e = np.full((len(cat), n), np.nan), np.full((len(cat), n), np.nan)
        for k, c in enumerate(cat):
            x = xy(c)
            for rad in (0.5, 0.1):
                d, j = tree.query(x, distance_upper_bound=rad)
                g = np.isfinite(d)
                if g.any():
                    x = x - np.median(x[g] - tree.data[j[g]], axis=0)
            d, j = tree.query(x, distance_upper_bound=0.06)
            g = np.isfinite(d)
            f[k, j[g]], e[k, j[g]] = c.aper04_flux.to_numpy()[g], c.aper04_flux_err.to_numpy()[g]
        med, cov = np.nanmedian(f, 0), np.isfinite(f).mean(0)
        near = tree.query(tree.data, k=2)[0][:, 1]
        s = (cov > 0.9) & (med > 2e3) & (med < 1e5) & (near > 0.8)
        if s.sum() < 20:
            continue
        zp = np.nanmedian(f[:, s] / med[s], axis=1)
        ok = np.isfinite(zp)                                   # sıfır noktası ölçülemeyen poz atılır; başka poz ya da nokta atılmaz
        f, e = f[ok] / zp[ok, None], e[ok] / zp[ok, None]
        out.append({"f": f, "e": e, "near": near})
    return out


def pool(data: Path, dets: list[str], out: Path) -> dict:
    """Yarım kadirlik kutularda gerçek z dizileri (12,3 dakikaya seyreltilmiş). İşaretli noktalar da tutulur."""
    z, start, mbin, scale, star, info = [], [0], [], [], [], {"yildiz_blok": 0, "degisen_atilan": 0}
    for det in dets:
        for c in curves(data / det, det):
            f, e = c["f"], c["e"]
            med, cov = np.nanmedian(f, 0), np.isfinite(f).mean(0)
            ab = 31.4 - 2.5 * np.log10(np.maximum(med, 1e-3))
            s = np.flatnonzero((cov > 0.8) & (ab >= MAG[0]) & (ab < MAG[1]) & (c["near"] > 0.5))
            q = (f[:, s] - med[s]) / e[:, s]
            rob = 1.4826 * np.nanmedian(np.abs(q - np.nanmedian(q, 0)), 0)
            a, b = q[:-STEP] / rob, q[STEP:] / rob
            ac = np.nanmean(np.clip(a, -5, 5) * np.clip(b, -5, 5), 0)  # 12 dakikada özilintili olan gerçek değişen yıldızdır
            keep = np.isfinite(rob) & (rob > 0) & (ac < 0.3)
            info["degisen_atilan"] += int((~keep).sum())
            k = np.floor((ab[s] - MAG[0]) * 2).astype(int)
            for g in np.unique(k[keep]):
                m = float(np.median(rob[keep & (k == g)]))
                for i in np.flatnonzero(keep & (k == g)):
                    info["yildiz_blok"] += 1
                    for p in range(STEP):
                        x = q[p::STEP, i]
                        x = x[np.isfinite(x)]
                        z.append(x.astype("f4"))
                        start.append(start[-1] + len(x))
                        mbin.append(g)
                        scale.append(m)
                        star.append(info["yildiz_blok"])
    info |= {"dizi": len(z), "nokta": start[-1], "kutu_basina_dizi": np.bincount(mbin, minlength=16).tolist(),
             "kutu_olcek_ortanca": [round(float(np.median(np.array(scale)[np.array(mbin) == g])), 2) if g in mbin else None for g in range(16)]}
    np.savez(out, z=np.concatenate(z), start=np.array(start), mbin=np.array(mbin), scale=np.array(scale, "f4"), star=np.array(star))
    return info


def _init(binml: str, path: str) -> None:
    R._init(binml)
    d = np.load(path)
    _P.update({k: d[k] for k in d.files}, orig=R._B["g2"]._observe_v2)
    _P["by"] = {g: np.unique(_P["star"][_P["mbin"] == g]) for g in np.unique(_P["mbin"])}
    _P["of"] = {s: np.arange(a, b) for s, a, b in zip(*(lambda u, i, n: (u, i, i + n))(*np.unique(_P["star"], return_index=True, return_counts=True)))}


def real_observe(base: float, seas: np.ndarray, mode: str, seed: list[int]):
    """Benzetimin gözlem adımının yerine geçer: gürültüsüz kadir + gerçek z dizisi. seas: noktanın sezon numarası.

    Bir olayın bütün gürültüsü TEK gerçek yıldızdan gelir (o yıldızın dizileri rastgele sırada ve kaydırılarak yinelenir): bir ışık eğrisi tek
    yıldıza aittir, iyi yıldızla bozuk yıldız karışmaz.
    """
    def f(band, mag, rng, snr):  # noqa: ARG001
        r = np.random.default_rng(seed)
        g = min(_P["by"], key=lambda x: abs(MAG[0] + (x + 0.5) / 2 - base))
        own = _P["of"][int(r.choice(_P["by"][g]))]
        own = own[np.diff(_P["start"])[own] > 5]
        z = np.empty(len(mag))
        for s in np.unique(seas):                              # dizi sezon başında yenilenir
            i, got, parts = np.flatnonzero(seas == s), 0, []
            n = len(i)
            while got < n:
                c = int(r.choice(own))
                x = np.roll(_P["z"][_P["start"][c]:_P["start"][c + 1]], int(r.integers(1000))) / (_P["scale"][c] if mode == "K" else 1.0)
                parts.append(x)
                got += len(x)
            z[i] = np.concatenate(parts)[:n]
        sg = R._B["sigma"](band, mag)
        flux = 1 + z * sg / 1.0857
        ok = flux > 0
        mo = np.where(ok, mag - 2.5 * np.log10(np.where(ok, flux, 1.0)), np.nan)
        return ok, mo, np.where(ok, R._B["sigma"](band, np.where(ok, mo, mag)), np.nan)
    return f


def event(kind: str, i: int, mode: str) -> dict | None:
    """Aynı (kind, i) bütün kiplerde aynı gürültüsüz olaydır; K ile Kp'nin gürültüsü de aynıdır."""
    if mode.endswith("p"):
        d = event(kind, i, mode[:-1])
        if d is None:
            return None
        t, m, e, q = prepare(d["t"], d["m"], d["e"])
        return {"t": t, "m": m, "e": e, "info": {**d["info"], **q}}
    g2 = R._B["g2"]
    seed = [11, sorted(SETS).index(kind), i]
    if kind == "flat":
        rg = np.random.default_rng([R.SEED, 99, i])
        seas = [g2._audited_band_grid(rg, g2.SurveyConfigV2())["F146"] + s for s in SEASONS]
        t, sid = np.concatenate(seas), np.repeat(np.arange(6), [len(x) for x in seas])
        band, base = g2.ROMAN_BANDS_V22["F146"], float(rg.uniform(*R.M_BASE))
        obs = _P["orig"] if mode == "G" else real_observe(base, sid, mode, seed)
        ok, mo, me = obs(band, np.full(len(t), base), rg, 0.0)
        ok = ok & np.isfinite(mo) & np.isfinite(me)
        return {"t": 11450.0 + t[ok], "m": mo[ok], "e": me[ok], "info": {"base": base}}
    if mode == "G":
        g2._observe_v2 = _P["orig"]
        return R.draw(kind, i)

    def hook(band, mag, rng, snr):
        base = float(np.median(mag))
        n = len(mag) // 6                                       # sezonlar eşit uzunlukta sayılır (duraklamalar yaklaşık aynı)
        return real_observe(base, np.minimum(np.arange(len(mag)) // max(n, 1), 5), mode, seed)(band, mag, rng, snr)
    g2._observe_v2 = hook
    try:
        return R.draw(kind, i)
    finally:
        g2._observe_v2 = _P["orig"]


def _work(j) -> dict:
    kind, i, mode = j
    name = f"test11-{kind}-{i}-{mode}"
    try:
        d = event(kind, i, mode)
        if d is None:
            return {"event_id": name, "kind": kind, "error": "çekiliş bulunamadı"}
        r = _row(d["t"], d["m"], d["e"], event_id=name, kind=kind, src="binml", group=name)
        if r is None:
            return {"event_id": name, "kind": kind, "error": "kısa"}
        return {**r, "mode": mode, "no": i, "info": d["info"], "flare": flare_features(d["t"], d["m"], d["e"]),
                "run": longest_run(d["t"], d["m"], d["e"])}
    except Exception as e:  # noqa: BLE001 - hatalı olay sayılır, gizlenmez
        return {"event_id": name, "kind": kind, "mode": mode, "no": i, "error": f"{type(e).__name__}: {e}"}


def _finite(j) -> tuple[str, bool]:
    name, kind, i, mode, fit = j
    try:
        d = event(kind, i, mode)
        return name, FI.is_finite_source(FI.espl_fit(d["t"], d["m"], d["e"], fit))
    except Exception:  # noqa: BLE001 - hata veren adaya dokunulmaz
        return name, False


def fingerprint() -> dict:
    b = T.REPO / "benchmark"
    fs = [*v1_2.files(), v1_2.MANIFEST, PLAN, b / "roman_noise.py", b / "vet_binml_rows.py", b / "vet_rows.py", b / "vet_blind_test.py", b / "bound_test.py", b / "vet_sim.py"]
    return {p.relative_to(T.REPO).as_posix(): sha(p) for p in fs} | {LIST.name: v1.sha(LIST)}


def paired(a: np.ndarray, b: np.ndarray, n: int = 4000) -> list:
    """b - a farkı ve %95 aralığı (olay bazında yeniden örnekleme)."""
    d = b.astype(float) - a.astype(float)
    s = d[np.random.default_rng(0).integers(0, len(d), (n, len(d)))].mean(1)
    return [round(float(x), 4) for x in (d.mean(), *np.percentile(s, [2.5, 97.5]))]


def score(rows: Path, a, sets: dict) -> dict:
    from benchmark.bound_test import chain
    raw = [json.loads(x) for x in open(rows, encoding="utf-8")]
    want = {(k, m): n for k, n in sets.items() for m in NOISE}
    got = pd.Series([(r["kind"], r["event_id"].rsplit("-", 1)[1]) for r in raw]).value_counts().to_dict()
    if got != want:
        sys.exit(f"Olay kümesi plandakiyle aynı değil: {got}")
    good = [r for r in raw if "error" not in r]
    d, t = chain(good)
    t = np.asarray(t, dtype=object)
    jobs = [(r["event_id"], r["kind"], r["no"], r["mode"], r["cut"]["fit"]) for r, x in zip(good, t) if x == T.BOUND]
    with mp.get_context("spawn").Pool(a.workers, _init, (a.binml, str(a.data / "pool.npz"))) as p:
        fin = dict(p.imap_unordered(_finite, jobs))
    t = np.array([FI.FINITE if fin.get(r["event_id"]) else x for r, x in zip(good, t)], dtype=object)
    x = pd.DataFrame({"kind": [r["kind"] for r in good], "mode": [r["mode"] for r in good], "no": [r["no"] for r in good], "t": t})
    x["aday"], x["genis"] = np.isin(t, T.CANDIDATES), np.isin(t, (*T.CANDIDATES, H.HEAVY))
    x["bagli"] = t == T.BOUND
    tab, dif = {}, {}
    for k in sets:
        w = {c: x[x.kind == k].pivot(index="no", columns="mode", values=c).dropna().astype(bool) for c in ("aday", "genis", "bagli")}
        for m in NOISE:
            s = x[(x.kind == k) & (x["mode"] == m)]
            tab[f"{k} {m}"] = {"aday": rate(s.aday), "aday ya da ağır yoldaş": rate(s.genis), "bağlı": rate(s.bagli), "etiket": s.t.value_counts().to_dict()}
        dif[k] = {f"{m}-G {c}": paired(w[c]["G"].to_numpy(), w[c][m].to_numpy()) for m in NOISE[1:] for c in w}
    u = lambda n, c="aday": tab[n][c][2]  # noqa: E731
    olc = lambda m: {"1_genis_gezegen": dif["planet_wide"][f"{m}-G genis"][0] >= -0.07, "2_tek_mercek": u(f"single {m}") <= 0.02,  # noqa: E731
                     "3_duz_yildiz": u(f"flat {m}") <= 0.002, "4_cift_yildiz": u(f"bstar {m}") <= 0.08}
    ok = {**olc("Kp"), "5_zararsiz": dif["planet_wide"]["Gp-G genis"][0] >= -0.02}
    return {"surum_1_1_ayni_olcutlerle": {k: bool(v) for k, v in olc("K").items()}, "gecti": {k: bool(v) for k, v in ok.items()}, "tablo": tab, "fark": dif, "hatali": [[r["event_id"], r["error"]] for r in raw if "error" in r]}


def main(argv=None) -> None:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("--fetch", "--pool", "--freeze"):
        ap.add_argument(x, action="store_true")
    for x in ("--rows", "--score", "--data"):
        ap.add_argument(x, type=Path)
    ap.add_argument("--binml", default="")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--deneme", type=int, help="geliştirme: yalnız deneme dedektörü, sınıf başına N olay, eski tohum; sonuç kaydedilmez")
    a = ap.parse_args(argv)
    dev = a.deneme is not None
    dets = [PILOT] if dev else [f"wfi{i:02d}" for i in range(1, 19) if f"wfi{i:02d}" != PILOT]
    sets, off = (dict.fromkeys(SETS, a.deneme), 5_500_000) if dev else (SETS, OFFSET)
    if RESULT.exists() and not dev:
        sys.exit(f"Test zaten bir kez bakıldı: {RESULT}")
    if a.freeze:
        FREEZE.write_text(json.dumps(fingerprint(), indent=2), encoding="utf-8")
        return
    if not dev and json.loads(FREEZE.read_text(encoding="utf-8")) != fingerprint():
        sys.exit("Dondurulan dosyalar değişmiş, test durduruldu.")
    if a.fetch:
        fetch(a.data, dets)
    elif a.pool:
        i = pool(a.data, dets, a.data / "pool.npz")
        (a.data / "pool.json").write_text(json.dumps(i), encoding="utf-8")
        print(json.dumps(i, ensure_ascii=False))
    elif a.rows:
        done = {json.loads(x)["event_id"] for x in open(a.rows, encoding="utf-8")} if a.rows.exists() else set()
        jobs = [(k, off + i, m) for k, n in sets.items() for i in range(n) for m in NOISE]
        jobs = [jobs[i] for i in np.random.default_rng(0).permutation(len(jobs))]
        jobs = [j for j in jobs if f"test11-{j[0]}-{j[1]}-{j[2]}" not in done]
        with open(a.rows, "a", encoding="utf-8") as f, mp.get_context("spawn").Pool(a.workers, _init, (a.binml, str(a.data / "pool.npz"))) as p:
            for i, r in enumerate(p.imap_unordered(_work, jobs, chunksize=2), 1):
                f.write(json.dumps(r) + "\n")
                if i % 200 == 0:
                    f.flush()
                    print(i + len(done), len(jobs) + len(done), flush=True)
    elif a.score:
        res = score(a.score, a, sets)
        if not dev:
            RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
