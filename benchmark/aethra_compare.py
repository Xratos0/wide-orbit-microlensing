"""test13: pyAethra (RGES-PIT'in olay bulucusu) ve sürüm 1.3, aynı yeni olaylarda (plan: docs/arastirma/2026-12-26-pyaethra-plani.md).

    python -X utf8 -m benchmark.aethra_compare --fetch  --work KLASOR
    python -X utf8 -m benchmark.aethra_compare --freeze
    python -X utf8 -m benchmark.aethra_compare --make   --work KLASOR --pool pool.npz --binml KLASOR     # eğriler ve zincir satırları
    python benchmark/aethra_run.py KLASOR/lc KLASOR/aethra.jsonl                                         # ayrı ortam, pyAethra 0.3.0
    python -X utf8 -m benchmark.aethra_compare --score  --work KLASOR --pool pool.npz --binml KLASOR

Kipler: O resmî benzetimin kendi eğrisi (yalnız RGES-PIT); K gerçek Roman gürültüsü, ham; Kp aynı eğri `prepare2`'den geçmiş (yalnız pyAethra için).
Zincir O ve K'yi alır, `prepare2`'yi kendisi uygular. Olay üretimi v13_blind_test ile aynıdır, tohumlar ve olay listesi yenidir.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from astrai.wide import finite as FI
from astrai.wide import heavy as H
from astrai.wide import triage as T
from astrai.wide import v1_3
from astrai.wide.flare_fit import flare_features
from astrai.wide.prepare2 import prepare
from astrai.wide.strong import longest_run
from benchmark import end_fetch as EF
from benchmark import v13_blind_test as B
from benchmark.lensfit_blind_test import rate
from benchmark.vet_blind_test import OUT, frame, sha
from benchmark.vet_rows import _row

TARGETS = T.REPO / "benchmark" / "microlens_targets_aethra.csv"
PLAN = T.REPO / "docs" / "arastirma" / "2026-12-26-pyaethra-plani.md"
FREEZE, RESULT = OUT / "test13_freeze.json", OUT / "test13_result.json"
SETS = {"flat": 500, "single": 400, "bstar": 200, "bsource": 100, "eruptive": 200, "flare": 200, "cv": 200}
OFFSET, HOST = 11_000_000, 160.0
MODES = ("O", "K", "Kp")
EVENT = ("ffp", "microlensing")
_P: dict = {}


def _init(work: str, pool: str, binml: str) -> None:
    B.TARGETS, B.SETS, B.OFFSET = TARGETS, SETS, OFFSET
    B._init(work, pool, binml)
    _P["work"] = Path(work)


def host(e: str) -> float:
    """Gezegenin etkisi 1σ'nın altında olan noktalarda ana yıldızın Δχ²'si (gerçek parametrelerle)."""
    p, c = B._P["meta"].loc[e], np.load(_P["work"] / "curves" / f"{e}.npz")
    m = c["m"].astype(float)
    s = 10 ** (-0.4 * (m - np.median(m))) * c["e"].astype(float) * 0.921034
    amp, h = B.truth(p, c["t"], B._P["v"])
    return float((((h - 1) * p.fs_F146 / s)[np.abs((amp - h) * p.fs_F146 / s) < 1] ** 2).sum())


def _make(j) -> list[dict]:
    kind, e = j
    base = {"kind": kind, "e": e}
    try:
        cs, info = B.curves(kind, e)
        if not cs:
            return [{**base, "skip": True, "info": info}]
        if kind == "planet":
            info["host"] = host(e)
        out = []
        for md, c in cs.items():
            t, m, s, _ = prepare(*c)
            for name, x in ((md, c), *([("Kp", (t, m, s))] if md == "K" else [])):
                np.savez(_P["work"] / "lc" / f"{kind}_{e}_{name}.npz", t=x[0], m=x[1], e=x[2])
            r = _row(t, m, s, event_id=f"{kind}_{e}_{md}", kind=kind, src="ml" if e.startswith("ev-") else "binml", group=e)
            out.append({**r, "e": e, "md": md, "info": info, "flare": flare_features(t, m, s), "run": longest_run(t, m, s)})
        return out
    except Exception as x:  # noqa: BLE001 - hatalı olay sayılır, gizlenmez
        return [{**base, "error": f"{type(x).__name__}: {x}"[:300]}]


def _finite(j) -> tuple[str, bool]:
    try:
        z = np.load(j[0])
        c = prepare(z["t"], z["m"], z["e"])
        return Path(j[0]).stem, FI.is_finite_source(FI.espl_fit(c[0], c[1], c[2], j[1]))
    except Exception:  # noqa: BLE001 - hata veren adaya dokunulmaz
        return Path(j[0]).stem, False


def jobs() -> list[tuple[str, str]]:
    t = pd.read_csv(TARGETS)
    j = [*zip(t.kind, t.event_id), *((k, str(i)) for k, n in SETS.items() for i in range(n))]
    return [j[i] for i in np.random.default_rng(0).permutation(len(j))]


def table(work: Path, workers: int) -> tuple[pd.DataFrame, list]:
    """Olay başına satır; pyAethra etiketi A_<kip>, zincir etiketi C_<kip>."""
    raw = [json.loads(x) for x in open(work / "make.jsonl", encoding="utf-8")]
    ae = [json.loads(x) for x in open(work / "aethra.jsonl", encoding="utf-8")]
    if {(r["kind"], r["e"]) for r in raw} != set(jobs()) or {r["name"] for r in ae} != {p.stem for p in (work / "lc").glob("*.npz")}:
        sys.exit("Olay ya da eğri kümesi plandakiyle aynı değil.")
    rows = [r for r in raw if "cut" in r]
    t = v1_3.tiers(frame(rows)[0].join(pd.DataFrame([r["flare"] for r in rows])), [r["run"] for r in rows])
    todo = [(str(work / "lc" / f"{r['event_id']}.npz"), r["cut"]["fit"]) for r, x in zip(rows, t) if x == T.BOUND]
    with mp.get_context("spawn").Pool(workers) as p:
        fin = dict(p.imap_unordered(_finite, todo))
    c = pd.DataFrame({"kind": [r["kind"] for r in rows], "e": [r["e"] for r in rows], "c": ["C_" + r["md"] for r in rows],
                      "v": [FI.FINITE if fin.get(r["event_id"]) else x for r, x in zip(rows, t)]})
    a = pd.DataFrame([{"kind": k, "e": e, "c": f"A_{m}", "v": r.get("label", "HATA")} for r in ae for k, e, m in [r["name"].split("_")]])
    d = pd.concat([c, a]).pivot(index=["kind", "e"], columns="c", values="v").reset_index()
    info = {r["e"]: r["info"] for r in rows if r["e"].startswith("ev-")}
    for k in ("x", "host"):
        d[k] = [info.get(e, {}).get(k, np.nan) for e in d.e]
    d["s"] = d.e.map(pd.read_csv(TARGETS).set_index("event_id").s)
    return d, [r for r in [*raw, *ae] if "error" in r]


def gap(a, b, n: int = 4000) -> list:
    """Bağımsız iki grubun oran farkı (a - b) ve %95 aralığı."""
    a, b, r = np.asarray(a, float), np.asarray(b, float), np.random.default_rng(0)
    if not len(a) or not len(b):
        return [None, None, None]
    d = [r.choice(a, len(a)).mean() - r.choice(b, len(b)).mean() for _ in range(n)]
    return [round(float(x), 4) for x in (a.mean() - b.mean(), *np.percentile(d, [2.5, 97.5]))]


def score(d: pd.DataFrame, err: list) -> dict:
    w = (d.kind == "planet") & (d.s >= 2.5)
    groups = {"geniş gezegen": w, "geniş, ana yıldız görünür": w & (d.host > HOST), "geniş, ana yıldız görünmez": w & (d.host <= HOST),
              "serbest": d.kind == "free", **{k: d.kind == k for k in SETS}}
    tab, inside = {}, {}
    for k, g in groups.items():
        z, tab[k], inside[k] = d[g], {}, {}
        for m in MODES:
            v = z[f"A_{m}"].dropna()
            if not len(v):
                continue
            q = z.loc[v.index, "C_O" if m == "O" else "C_K"]
            tab[k][m] = {"pyAethra ffp": rate(v == "ffp"), "pyAethra ffp ya da microlensing": rate(v.isin(EVENT)), "pyAethra etiket": v.value_counts().to_dict()}
            if m != "Kp":
                tab[k][m] |= {"1.3 aday": rate(q.isin(T.CANDIDATES)), "1.3 aday ya da ağır yoldaş": rate(q.isin((*T.CANDIDATES, H.HEAVY))),
                              "1.3 etiket": q.value_counts().to_dict(),
                              "fark: 1.3 aday - pyAethra ffp": B.paired((v == "ffp").to_numpy(), q.isin(T.CANDIDATES).to_numpy())}
            f = q[v == "ffp"]
            inside[k][m] = (f == T.BOUND).to_numpy()
    r = {"tablo": tab, "ffp içinde BAĞLI": {k: {m: rate(x) for m, x in v.items() if len(x)} for k, v in inside.items()},
         "ffp içinde BAĞLI, geniş - serbest": {m: gap(inside["geniş gezegen"][m], inside["serbest"][m]) for m in MODES}, "hatali": err}
    a = lambda k, m, c: tab[k][m][c]  # noqa: E731
    g = r["ffp içinde BAĞLI, geniş - serbest"]["K"]
    v = r["ffp içinde BAĞLI"]["geniş, ana yıldız görünür"].get("K", [0, 0, 0, 0, 0])
    ok = {"1_resmi_egri_ffp": a("geniş gezegen", "O", "pyAethra ffp")[3] >= 0.70, "2_gercek_gurultu_ffp": a("geniş gezegen", "K", "pyAethra ffp")[3] >= 0.40,
          "3_duz_yildiz": a("flat", "Kp", "pyAethra ffp ya da microlensing")[3] >= 0.05 and a("flat", "K", "1.3 aday")[2] <= 0.002,
          "4_bagli_ayrimi": g[0] is not None and g[0] >= 0.08 and g[1] > 0, "5_yildizi_gorunen": v[3] >= 0.40}
    return {"dogrulandi": {k: bool(x) for k, x in ok.items()}, **r}


def fingerprint() -> dict:
    b = T.REPO / "benchmark"
    fs = [*v1_3.files(), v1_3.MANIFEST, PLAN, TARGETS, *(b / f"{x}.py" for x in (
        "aethra_compare", "aethra_run", "v13_blind_test", "end_fetch", "flare_rows", "heavy_rows", "roman_noise", "vet_binml_rows", "vet_sim",
        "lensfit_blind_test", "vet_blind_test", "vet_rows"))]
    return {p.relative_to(T.REPO).as_posix(): sha(p) for p in fs}


def main(argv=None) -> None:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("--fetch", "--freeze", "--make", "--score"):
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
    f = a.work / "make.jsonl"
    if a.make:
        (a.work / "lc").mkdir(exist_ok=True)
        done = {(r["kind"], r["e"]) for r in map(json.loads, open(f, encoding="utf-8"))} if f.exists() else set()
        todo = [j for j in jobs() if j not in done]
        with open(f, "a", encoding="utf-8") as o, mp.get_context("spawn").Pool(a.workers, _init, (str(a.work), a.pool, a.binml)) as p:
            for i, r in enumerate(p.imap_unordered(_make, todo, chunksize=2), 1):
                o.write("".join(json.dumps(x) + "\n" for x in r))
                o.flush()
                if i % 200 == 0:
                    print(i, len(todo), flush=True)
    elif a.score:
        r = score(*table(a.work, a.workers))
        RESULT.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
