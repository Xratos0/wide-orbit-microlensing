"""test10: BAĞLI GEZEGEN ADAYI listesinin iki ek denetiminin (finite.py, lensfit.py) yeni olaylarda kör testi.

    python -X utf8 -m benchmark.bound_test --fetch --curves KLASOR
    python -X utf8 -m benchmark.bound_test --freeze
    python -X utf8 -m benchmark.bound_test --rows test10.jsonl --binml KLASOR --curves KLASOR      (zincir satırları)
    python -X utf8 -m benchmark.bound_test --fits test10_fits.jsonl --rows test10.jsonl --binml KLASOR --curves KLASOR
    python -X utf8 -m benchmark.bound_test --score --rows test10.jsonl --fits test10_fits.jsonl --curves KLASOR

Plan: docs/arastirma/2026-12-26-bagli-liste-denetimi-plani.md. --rows ve --fits yarıda kalırsa sürer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import signal
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from astrai.wide import finite as FI
from astrai.wide import flare as F
from astrai.wide import heavy as H
from astrai.wide import lensfit as L
from astrai.wide import strong as S
from astrai.wide import triage as T
from astrai.wide.flare_fit import flare_features
from astrai.wide.strong import longest_run
from benchmark import end_fetch as EF
from benchmark import vet_binml_rows as R
from benchmark.lensfit_blind_test import rate
from benchmark.lensfit_rows import guesses
from benchmark.vet_blind_test import FILES, OUT, frame, sha
from benchmark.vet_rows import _row

TARGETS = T.REPO / "benchmark" / "microlens_targets_bound.csv"
PLAN = T.REPO / "docs" / "arastirma" / "2026-12-26-bagli-liste-denetimi-plani.md"
FREEZE, RESULT = OUT / "test10_freeze.json", OUT / "test10_result.json"
SETS, OFFSET = {"bstar": 2500, "single": 2000}, 7_000_000
LIMIT = 900        # sn; aşan oturtma kararsız sayılır
VISIBLE = 160.0    # gezegenin gerçek parametrelerle hesaplanan Δχ²'si
_C: dict = {}


def fingerprint() -> dict:
    b, w = T.REPO / "benchmark", T.REPO / "astrai" / "wide"
    more = [w / "heavy.py", H.MODEL, w / "flare.py", w / "flare_fit.py", F.MODEL, w / "strong.py", w / "finite.py", w / "lensfit.py", TARGETS, PLAN,
            b / "bound_test.py", b / "end_fetch.py", b / "lensfit_rows.py", b / "lensfit_blind_test.py", b / "vet_binml_rows.py", b / "vet_rows.py",
            b / "vet_blind_test.py"]
    return {p.relative_to(T.REPO).as_posix(): sha(p) for p in [*FILES, *more]}


def _init(binml: str, curves: str) -> None:
    R._init(binml)
    _C["curves"] = Path(curves)


def curve(name: str) -> dict:
    if name.startswith("ev-"):
        z = np.load(_C["curves"] / f"{name}.npz")
        return {"t": z["t"], "m": z["m"].astype(float), "e": z["e"].astype(float), "info": {}}
    _, kind, i = name.split("-")
    return R.draw(kind, OFFSET + int(i))


def _chain_row(j) -> dict:
    name, kind = j
    try:
        d = curve(name)
        if d is None:
            return {"event_id": name, "kind": kind, "error": "çekiliş bulunamadı"}
        src = "ml" if name.startswith("ev-") else "binml"
        r = _row(d["t"], d["m"], d["e"], event_id=name, kind=kind, src=src, group=name)
        if r is None:
            return {"event_id": name, "kind": kind, "error": "kısa"}
        return {**r, "info": d["info"], "flare": flare_features(d["t"], d["m"], d["e"]), "run": longest_run(d["t"], d["m"], d["e"])}
    except Exception as e:  # noqa: BLE001 - hatalı olay sayılır, gizlenmez
        return {"event_id": name, "kind": kind, "error": f"{type(e).__name__}: {e}"}


def _alarm(*_):
    raise TimeoutError(f"{LIMIT} sn aşıldı")


def _fit(j) -> dict:
    """Önce sonlu kaynak, sonra (elenmediyse) ikili mercek. Hata veren adaya dokunulmaz."""
    name, cut = j
    t0, out = time.time(), {"event_id": name, "finite": False, "star": False}
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(LIMIT)
    try:
        d = curve(name)
        fr = FI.espl_fit(d["t"], d["m"], d["e"], cut["fit"])
        out |= {"fin": fr, "finite": FI.is_finite_source(fr)}
        if not out["finite"]:
            r = L.classify(d["t"], d["m"], d["e"], guesses(cut))
            out |= {"lens": r, "star": L.is_star(r)}
    except Exception as x:  # noqa: BLE001
        out["error"] = f"{type(x).__name__}: {x}"
    finally:
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)
    return {**out, "sec": round(time.time() - t0, 1)}


def _run(fn, jobs, out: Path, a) -> None:
    done = {json.loads(x)["event_id"] for x in open(out, encoding="utf-8")} if out.exists() else set()
    todo = [j for j in jobs if j[0] not in done]
    with open(out, "a", encoding="utf-8") as f, mp.get_context("spawn").Pool(a.workers, _init, (a.binml, a.curves)) as p:
        for i, r in enumerate(p.imap_unordered(fn, todo), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 50 == 0:
                print(i + len(done), len(jobs), flush=True)


def chain(rows: list[dict]) -> tuple[pd.DataFrame, np.ndarray]:
    """Dondurulmuş zincirin (triage, vet, heavy, flare, strong) son etiketleri."""
    d, _, t = frame(rows)
    d = pd.concat([d, pd.DataFrame([r["flare"] for r in rows])], axis=1)
    t = F.apply(joblib.load(F.MODEL), d, H.apply(joblib.load(H.MODEL), d, t)[1])[1]
    return d, S.apply(t, d.delta_chi2.to_numpy(), np.array([r["run"] for r in rows]))


def visible(ids: list[str], curves: str) -> dict:
    """Gezegenin gerçek parametrelerle hesaplanan Δχ²'si (ikili mercek ile gezegensiz mercek arasında)."""
    import VBMicrolensing
    v = VBMicrolensing.VBMicrolensing()
    v.RelTol, v.Tol = 1e-3, 1e-2
    z = pq.read_table(T.META, columns=["name", "t0lens1", "tE_helio", "u0lens1", "rho", "alpha", "fs_F146", "Planet_q", "Planet_s"]).to_pandas()
    z.index = ["ev-" + hashlib.sha1(str(n).encode()).hexdigest()[:16] for n in z.name]
    out = {}
    for e in ids:
        p, c = z.loc[e], np.load(Path(curves) / f"{e}.npz")
        m = c["m"].astype(float)
        f = 10 ** (-0.4 * (m - np.median(m)))
        s, q, te, t0 = p.Planet_s, p.Planet_q, p.tE_helio, p.t0lens1 - 2450000
        a = math.radians(p.alpha) + math.pi
        d = -q / (1 + q) * s
        b = np.array(v.BinaryLightCurve([math.log(s), math.log(q), p.u0lens1 + d * math.sin(a), a, math.log(max(p.rho, 1e-4)), math.log(te),
                                         t0 + d * math.cos(a) * te], c["t"])[0])
        u2 = max(abs(p.u0lens1), 1e-3) ** 2 + ((c["t"] - t0) / te) ** 2
        out[e] = float(((b - (u2 + 2) / np.sqrt(u2 * (u2 + 4))) * p.fs_F146 / (f * c["e"].astype(float) * 0.921034)).__pow__(2).sum())
    return out


def score(a) -> dict:
    raw, tg = [json.loads(x) for x in open(a.rows, encoding="utf-8")], pd.read_csv(TARGETS).set_index("event_id")
    n = pd.Series([r["kind"] for r in raw if not r["event_id"].startswith("ev-")]).value_counts().to_dict()
    if n != SETS or sorted(r["event_id"] for r in raw if r["event_id"].startswith("ev-")) != sorted(tg.index):
        sys.exit(f"Olay kümesi plandakiyle aynı değil: {n}")
    rows = [r for r in raw if "error" not in r]
    d, t = chain(rows)
    b = d[t == T.BOUND][["event_id", "kind"]].set_index("event_id")
    fit = pd.DataFrame([json.loads(x) for x in open(a.fits, encoding="utf-8")]).set_index("event_id")
    if sorted(fit.index) != sorted(b.index):
        sys.exit("Oturtulan olaylar bağlı aday listesiyle aynı değil.")
    b = b.join(fit).join(tg[["s", "q"]])
    pl = b.kind == "planet"
    b["x"] = pd.Series(visible(list(b.index[pl]), a.curves), dtype=float)
    vis, fin, star = pl & (b.x > VISIBLE), b.finite.astype(bool), b.star.astype(bool)
    left = ~fin                                         # mercek modeli yalnız sonlu kaynak denetiminden geçenlere uygulanır
    sets = {"çift yıldız": b.kind == "bstar", "tek mercek": b.kind == "single", "gezegen": pl, "gezegen, görünür": vis,
            "gezegen, görünür, s>=2.5": vis & (b.s >= 2.5), "gezegen, görünür, s<2.5": vis & (b.s < 2.5)}
    tab = {k: {"bağlı aday": int(z.sum()), "finite": rate(fin[z]), "lensfit": rate(star[z & left]), "ikisi": rate((fin | star)[z])} for k, z in sets.items() if (z & left).any()}
    g = lambda k, c: tab[k][c][2]  # noqa: E731
    ok = {"finite": {"tek_mercek": g("tek mercek", "finite") >= 0.50, "gezegen": g("gezegen, görünür", "finite") <= 0.02},
          "lensfit": {"cift_yildiz": g("çift yıldız", "lensfit") >= 0.45, "gezegen": g("gezegen, görünür", "lensfit") <= 0.08,
                      "genis": g("gezegen, görünür, s>=2.5", "lensfit") <= 0.08}}
    ok = {k: {n: bool(v) for n, v in o.items()} for k, o in ok.items()}
    kind = d.kind.to_numpy()
    lists = {k: {str(c): int(v) for c, v in pd.Series(t[kind == k]).value_counts().items()} for k in np.unique(kind)}
    err = [] if "error" not in b else b[b.error.notna()].error.to_dict()
    return {"gecti": {k: all(o.values()) for k, o in ok.items()}, "olcut": ok, "tablo": tab, "zincir": lists, "hatali_satir": len(raw) - len(rows),
            "hatali_oturtma": err, "sure_ortanca_sn": float(b.sec.median())}


def main(argv=None) -> None:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("--fetch", "--freeze", "--score"):
        ap.add_argument(x, action="store_true")
    for x in ("--rows", "--fits"):
        ap.add_argument(x, type=Path)
    for x in ("--binml", "--curves"):
        ap.add_argument(x, default="")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    if RESULT.exists():
        sys.exit(f"Test zaten bir kez bakıldı: {RESULT}")
    if a.fetch:
        EF.TARGETS = TARGETS
        return EF.main(["--curves", a.curves])
    if a.freeze:
        FREEZE.write_text(json.dumps(fingerprint(), indent=2), encoding="utf-8")
        return None
    if json.loads(FREEZE.read_text(encoding="utf-8")) != fingerprint():
        sys.exit("Dondurulan dosyalar değişmiş, test durduruldu.")
    if a.score:
        res = score(a)
        RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=1))
    elif a.fits:
        rows = [r for r in map(json.loads, open(a.rows, encoding="utf-8")) if "error" not in r]
        d, t = chain(rows)
        cut = {r["event_id"]: r["cut"] for r in rows}
        _run(_fit, [(e, cut[e]) for e in d.event_id[t == T.BOUND]], a.fits, a)
    else:
        jobs = [(f"test10-{k}-{i}", k) for k, n in SETS.items() for i in range(n)] + [(e, "planet") for e in pd.read_csv(TARGETS).event_id]
        _run(_chain_row, [jobs[i] for i in np.random.default_rng(0).permutation(len(jobs))], a.rows, a)
    return None


if __name__ == "__main__":
    main()
