"""test12: sürüm 1.3 adayı ile 1.2, aynı yeni olaylarda (plan: docs/arastirma/2026-12-26-surum-1-3-plani.md).

    python -X utf8 -m benchmark.v13_blind_test --fetch --work KLASOR
    python -X utf8 -m benchmark.v13_blind_test --freeze
    python -X utf8 -m benchmark.v13_blind_test --rows  --work KLASOR --pool pool.npz --binml KLASOR
    python -X utf8 -m benchmark.v13_blind_test --score --work KLASOR --pool pool.npz --binml KLASOR

Kipler: K gerçek Roman gürültüsü (pool: benchmark/roman_noise.pool, yalnız wfi10-18); O resmî benzetimin kendi eğrisi (yalnız RGES-PIT olayları).
Sürümler: a = 1.2 (`prepare` + eski modeller), b = 1.3 (`prepare2` + yeni modeller). RGES-PIT olaylarında gürültü, gerçek parametrelerle
hesaplanan gürültüsüz eğriye eklenir; gerçek parametreleri veriye uymayan (indirgenmiş χ² > 1,05) olaylar yalnız O kipinde ölçülür.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from astrai.wide import finite as FI
from astrai.wide import heavy as H
from astrai.wide import triage as T
from astrai.wide import v1_2, v1_3
from astrai.wide.flare_fit import flare_features
from astrai.wide.prepare import prepare as prep_a
from astrai.wide.prepare2 import prepare as prep_b
from astrai.wide.strong import longest_run
from benchmark import end_fetch as EF
from benchmark import flare_rows as FR
from benchmark import roman_noise as N
from benchmark import vet_binml_rows as R
from benchmark import vet_sim as VS
from benchmark.bound_test import chain
from benchmark.lensfit_blind_test import rate
from benchmark.vet_blind_test import OUT, frame, sha
from benchmark.vet_rows import _row

TARGETS = T.REPO / "benchmark" / "microlens_targets_v13.csv"
PLAN = T.REPO / "docs" / "arastirma" / "2026-12-26-surum-1-3-plani.md"
STARS = OUT / "tess_flare_stars.txt"
FREEZE, RESULT = OUT / "test12_freeze.json", OUT / "test12_result.json"
SETS = {"flat": 1000, "single": 1500, "bstar": 600, "bsource": 400, "eruptive": 500, "lpv": 200, "flare": 500, "tess": 400, "cv": 500}
OFFSET, VISIBLE, FIT = 10_000_000, 160.0, 1.05
COLS = ["name", "t0lens1", "tE_helio", "u0lens1", "rho", "alpha", "fs_F146", "Planet_q", "Planet_s"]
_P: dict = {}


def truth(p, t: np.ndarray, v) -> tuple[np.ndarray, np.ndarray]:
    """Gerçek parametrelerle büyütme ve yalnız ana yıldızın büyütmesi (tek kaynak, paralaks yok)."""
    t0, te, rho = p.t0lens1 - 2450000, p.tE_helio, max(p.rho, 1e-4)
    u = np.hypot(p.u0lens1, (t - t0) / te)
    host = (u ** 2 + 2) / (u * np.sqrt(u ** 2 + 4))
    if not p.Planet_q > 0:
        near = u < 20 * rho
        host[near] = [v.ESPLMag2(float(x), rho) for x in u[near]]
        return host, host
    s, q, a = p.Planet_s, p.Planet_q, math.radians(p.alpha) + math.pi
    d = -q / (1 + q) * s
    return np.array(v.BinaryLightCurve([math.log(s), math.log(q), p.u0lens1 + d * math.sin(a), a, math.log(rho), math.log(te),
                                        t0 + d * math.cos(a) * te], t)[0]), host


def model(p, c) -> dict:
    """Gürültüsüz akı (ortanca = 1), gerçek parametrelerin uyumu ve gezegenin Δχ²'si."""
    m = c["m"].astype(float)
    f = 10 ** (-0.4 * (m - np.median(m)))
    s = f * c["e"].astype(float) * 0.921034
    amp, host = truth(p, c["t"], _P["v"])
    x = np.c_[amp, np.ones(len(f))] / s[:, None]
    k = np.linalg.lstsq(x, f / s, rcond=None)[0]
    return {"flux": k[0] * amp + k[1], "s": s, "chi2r": float(((f / s - x @ k) ** 2).mean()), "x": float((((amp - host) * p.fs_F146 / s) ** 2).sum())}


def real_z(base: float, t: np.ndarray, seed: list[int]) -> np.ndarray:
    """Tek gerçek yıldızın z dizileri (roman_noise.real_observe'un K kipi ile aynı çekiliş), sezon başında yenilenir."""
    d, r = N._P, np.random.default_rng(seed)
    own = d["of"][int(r.choice(d["by"][min(d["by"], key=lambda k: abs(N.MAG[0] + (k + 0.5) / 2 - base))]))]
    own = own[np.diff(d["start"])[own] > 5]
    z, seas = np.empty(len(t)), np.cumsum(np.r_[0, np.diff(t) > 30])
    for s in np.unique(seas):
        i, got, parts = np.flatnonzero(seas == s), 0, []
        while got < len(i):
            c = int(r.choice(own))
            parts.append(np.roll(d["z"][d["start"][c]:d["start"][c + 1]], int(r.integers(1000))) / d["scale"][c])
            got += len(parts[-1])
        z[i] = np.concatenate(parts)[:len(i)]
    return z


def _init(work: str, pool: str, binml: str) -> None:
    import VBMicrolensing
    v, w = VBMicrolensing.VBMicrolensing(), VBMicrolensing.VBMicrolensing()
    v.RelTol, v.Tol, w.RelTol, w.Tol = 1e-3, 1e-2, 1e-3, 1e-3
    N._init(binml, pool)
    N.SETS = {k: 1 for k in SETS}
    z = pq.read_table(T.META, columns=COLS).to_pandas()
    z.index = ["ev-" + hashlib.sha1(str(n).encode()).hexdigest()[:16] for n in z.name]
    FR._C.update(curves=Path(work) / "curves", stars={"test6": [e for e in STARS.read_text(encoding="utf-8").split() if FR.star_side(e) == "test6"]}, cache={})
    _P.update(v=v, sim=w, work=Path(work), meta=z.loc[pd.read_csv(TARGETS).query("kind != 'star'").event_id])


def _tess(i: int) -> dict | None:
    def hook(band, mag, rng, snr):
        k = max(len(mag) // 6, 1)
        return N.real_observe(float(np.median(mag)), np.minimum(np.arange(len(mag)) // k, 5), "K", [17, 99, i])(band, mag, rng, snr)
    R._B["g2"]._observe_v2 = hook
    try:
        return FR._tess(OFFSET + i, "test6")
    finally:
        R._B["g2"]._observe_v2 = N._P["orig"]


def _cv(i: int) -> dict | None:
    def obs(rg, t, rel):
        base, r = rg.uniform(19.0, 24.2), np.maximum(rel, 1e-3)
        e = VS.error_of(base - 2.5 * np.log10(r))
        f = r * (1 + real_z(base, t, [18, i]) * e * 0.921)
        ok = f > 0
        return t[ok], base - 2.5 * np.log10(f[ok]), e[ok] * r[ok] / f[ok], e * 0.921 * r
    old, VS.observe = VS.observe, obs
    try:
        return VS.draw("cv", np.random.default_rng([1717, i]), np.array([10.0]), _P["sim"])
    finally:
        VS.observe = old


def curves(kind: str, e: str) -> tuple[dict, dict]:
    """(kip -> (t, kadir, hata), olay bilgisi)."""
    if not e.startswith("ev-"):
        i = int(e)
        d = _tess(i) if kind == "tess" else _cv(i) if kind == "cv" else N.event(kind, OFFSET + i, "K")
        return {"K": (d["t"], d["m"], d["e"])} if d else {}, {}
    c = np.load(_P["work"] / "curves" / f"{e}.npz")
    q = model(_P["meta"].loc[e], c)
    info = {"x": q["x"], "chi2r": q["chi2r"]}
    if kind == "planet" and q["x"] <= VISIBLE:
        return {}, info
    out = {"O": (c["t"], c["m"].astype(float), c["e"].astype(float))}
    if q["chi2r"] <= FIT:
        med = float(np.median(c["m"].astype(float)))
        f = q["flux"] + real_z(med, c["t"], [16, int(e[3:11], 16)]) * q["s"]
        g = f > 0
        out["K"] = c["t"][g], med - 2.5 * np.log10(f[g]), q["s"][g] / f[g] / 0.921034
    return out, info


def _work(j) -> list[dict]:
    kind, e = j
    base = {"kind": kind, "e": e}
    try:
        cs, info = curves(kind, e)
        out = [] if cs else [{**base, "event_id": f"{kind}_{e}", "skip": True, "info": info}]
        for md, c in cs.items():
            for ver, prep in (("a", prep_a), ("b", prep_b)):
                t, m, s, p = prep(*c)
                r = _row(t, m, s, event_id=f"{kind}_{e}_{md}{ver}", kind=kind, src="ml" if e.startswith("ev-") else "binml", group=e)
                out.append({**r, "e": e, "md": md, "ver": ver, "info": info, "prep": p, "flare": flare_features(t, m, s), "run": longest_run(t, m, s)})
        return out
    except Exception as x:  # noqa: BLE001 - hatalı olay sayılır, gizlenmez
        return [{**base, "event_id": f"{kind}_{e}", "error": f"{type(x).__name__}: {x}"[:300]}]


def _finite(j) -> tuple[str, bool]:
    kind, e, md, ver, fit, name = j
    try:
        c = (prep_a if ver == "a" else prep_b)(*curves(kind, e)[0][md])
        return name, FI.is_finite_source(FI.espl_fit(c[0], c[1], c[2], fit))
    except Exception:  # noqa: BLE001 - hata veren adaya dokunulmaz
        return name, False


def jobs() -> list[tuple[str, str]]:
    t = pd.read_csv(TARGETS).query("kind != 'star'")
    j = [*zip(t.kind, t.event_id), *((k, str(i)) for k, n in SETS.items() for i in range(n))]
    return [j[i] for i in np.random.default_rng(0).permutation(len(j))]


def paired(a, b, n: int = 4000) -> list:
    d = np.asarray(b, float) - np.asarray(a, float)
    s = d[np.random.default_rng(0).integers(0, len(d), (n, len(d)))].mean(1)
    return [round(float(x), 4) for x in (d.mean(), *np.percentile(s, [2.5, 97.5]))]


def score(raw: list[dict], a) -> dict:
    if {(r["kind"], r["e"]) for r in raw} != set(jobs()):
        sys.exit("Olay kümesi plandakiyle aynı değil.")
    good, bad = [r for r in raw if "cut" in r], [r for r in raw if "error" in r]
    t = np.empty(len(good), dtype=object)
    for ver in "ab":
        i = [k for k, r in enumerate(good) if r["ver"] == ver]
        rows = [good[k] for k in i]
        t[i] = chain(rows)[1] if ver == "a" else v1_3.tiers(frame(rows)[0].join(pd.DataFrame([r["flare"] for r in rows])), [r["run"] for r in rows])
    todo = [(r["kind"], r["e"], r["md"], r["ver"], r["cut"]["fit"], r["event_id"]) for r, x in zip(good, t) if x == T.BOUND]
    with mp.get_context("spawn").Pool(a.workers, _init, (str(a.work), a.pool, a.binml)) as p:
        fin = dict(p.imap_unordered(_finite, todo))
    t = np.array([FI.FINITE if fin.get(r["event_id"]) else x for r, x in zip(good, t)], dtype=object)
    s = pd.read_csv(TARGETS).set_index("event_id").s
    d = pd.DataFrame({"kind": [r["kind"] for r in good], "e": [r["e"] for r in good], "c": [r["md"] + r["ver"] for r in good], "t": t,
                      "x": [r["info"].get("x", np.nan) for r in good]})
    d["s"] = d.e.map(s)
    d["aday"] = np.isin(t, T.CANDIDATES)
    d["genis"] = d.aday | (t == H.HEAVY)
    pl = d.kind == "planet"
    groups = {"geniş gezegen": pl & (d.s >= 2.5), "yakın gezegen": pl & (d.s < 2.5), "serbest": d.kind == "free", **{k: d.kind == k for k in SETS}}
    for lo, hi in ((160, 500), (500, 2000), (2000, np.inf)):
        groups[f"geniş gezegen, Δχ² {lo}-{hi}"] = pl & (d.s >= 2.5) & (d.x > lo) & (d.x <= hi)
    tab, dif = {}, {}
    for k, g in groups.items():
        col = "genis" if "gezegen" in k else "aday"
        w = d[g].pivot(index="e", columns="c", values=col)
        tab[k] = {c: rate(w[c].dropna().astype(bool)) for c in w}
        tab[k]["etiket Kb"] = d[g & (d.c == "Kb")].t.value_counts().to_dict()
        for md in ("K", "O"):
            if f"{md}a" in w:
                q = w[[f"{md}a", f"{md}b"]].dropna().astype(bool)
                dif[f"{k} {md}: 1.3 - 1.2"] = paired(q[f"{md}a"], q[f"{md}b"])
    u = lambda k: tab[k]["Kb"][2]  # noqa: E731
    ok = {"1_genis": tab["geniş gezegen"]["Kb"][2] >= 0.45, "2_iyilesme": dif["geniş gezegen K: 1.3 - 1.2"][1] >= 0.10, "3_tek_mercek": u("single") <= 0.015,
          "4_duz": u("flat") <= 0.002, "5_cift_yildiz": u("bstar") <= 0.06, "6_cift_kaynak": u("bsource") <= 0.05,
          "7_degisen": max(u(k) for k in ("eruptive", "lpv", "cv", "tess")) <= 0.015, "8_parlama": u("flare") <= 0.025,
          "9_resmi_egri": dif["geniş gezegen O: 1.3 - 1.2"][0] >= -0.03}
    return {"gecti": {k: bool(v) for k, v in ok.items()}, "tablo": tab, "fark": dif, "atlanan": sum("skip" in r for r in raw), "hatali": bad}


def fingerprint() -> dict:
    b = T.REPO / "benchmark"
    fs = [*v1_2.files(), v1_2.MANIFEST, *v1_3.files(), v1_3.MANIFEST, PLAN, TARGETS, STARS, *(b / f"{x}.py" for x in (
        "v13_blind_test", "end_fetch", "flare_rows", "heavy_rows", "roman_noise", "vet_binml_rows", "vet_sim", "bound_test", "lensfit_blind_test", "vet_blind_test", "vet_rows"))]
    return {p.relative_to(T.REPO).as_posix(): sha(p) for p in fs}


def main(argv=None) -> None:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("--fetch", "--freeze", "--rows", "--score"):
        ap.add_argument(x, action="store_true")
    ap.add_argument("--work", type=Path)
    for x in ("--pool", "--binml"):
        ap.add_argument(x, default="")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    if a.freeze:
        FREEZE.write_text(json.dumps(fingerprint(), indent=2), encoding="utf-8")
        return
    if a.fetch:
        EF.TARGETS = TARGETS
        return EF.main(["--curves", str(a.work / "curves")])
    if RESULT.exists():
        sys.exit(f"Test zaten bir kez bakıldı: {RESULT}")
    if json.loads(FREEZE.read_text(encoding="utf-8")) != fingerprint():
        sys.exit("Dondurulan dosyalar değişmiş, test durduruldu.")
    f = a.work / "test12.jsonl"
    if a.rows:
        done = {(r["kind"], r["e"]) for r in map(json.loads, open(f, encoding="utf-8"))} if f.exists() else set()
        todo = [j for j in jobs() if j not in done]
        with open(f, "a", encoding="utf-8") as o, mp.get_context("spawn").Pool(a.workers, _init, (str(a.work), a.pool, a.binml)) as p:
            for i, r in enumerate(p.imap_unordered(_work, todo, chunksize=2), 1):
                o.write("".join(json.dumps(x) + "\n" for x in r))
                o.flush()
                if i % 200 == 0:
                    print(i, len(todo), flush=True)
    elif a.score:
        r = score([json.loads(x) for x in open(f, encoding="utf-8")], a)
        RESULT.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
