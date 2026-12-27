"""test14: sürüm 2.0 adayı, sürüm 1.3 ve pyAethra, aynı yeni olaylarda (plan: docs/arastirma/2026-12-27-surum-2-0-plani.md).

    python -X utf8 -m benchmark.v20_blind_test --fetch  --work KLASOR
    python -X utf8 -m benchmark.v20_blind_test --freeze
    python -X utf8 -m benchmark.v20_blind_test --make   --work KLASOR --pool pool.npz --binml KLASOR
    python benchmark/aethra_run.py KLASOR/ae KLASOR/aethra.jsonl                                  # ayrı ortam, pyAethra 0.3.0
    python -X utf8 -m benchmark.v20_blind_test --score  --work KLASOR --pool pool.npz --binml KLASOR

Kipler: K gerçek Roman gürültüsü (yalnız wfi10-18); O resmî benzetimin kendi eğrisi (yalnız RGES-PIT). 2.0 ve 1.3 aynı satırları (`prepare2`) alır;
pyAethra yalnız K kipinde, `prepare2`'den geçmiş eğriyi alır. Olay üretimi v13_blind_test ile aynıdır; olay listesi ve tohumlar yenidir.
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
from astrai.wide import v1_3, v2_0
from astrai.wide.flare_fit import flare_features
from astrai.wide.prepare2 import prepare
from astrai.wide.strong import longest_run
from benchmark import aethra_compare as A
from benchmark import end_fetch as EF
from benchmark import v13_blind_test as B
from benchmark.lensfit_blind_test import rate
from benchmark.vet_blind_test import OUT, frame, sha
from benchmark.vet_rows import _row

TARGETS = T.REPO / "benchmark" / "microlens_targets_v20.csv"
PLAN = T.REPO / "docs" / "arastirma" / "2026-12-27-surum-2-0-plani.md"
FREEZE, RESULT = OUT / "test14_freeze.json", OUT / "test14_result.json"
SETS = {"flat": 500, "single": 1000, "bstar": 1000, "bsource": 500, "eruptive": 300, "flare": 500, "tess": 300, "cv": 300}
OFFSET, FIRST = 13_000_000, 5000          # benzetilen olaylar FIRST'ten numaralanır; cv tohumu yalnız bu numaraya bağlıdır
HOST = 160.0
_P: dict = {}


def _init(work: str, pool: str, binml: str) -> None:
    B.TARGETS, B.SETS, B.OFFSET = TARGETS, SETS, OFFSET
    B._init(work, pool, binml)
    _P["work"] = A._P["work"] = Path(work)


def _make(j) -> list[dict]:
    kind, e = j
    base = {"kind": kind, "e": e}
    try:
        cs, info = B.curves(kind, e)
        if not cs:
            return [{**base, "skip": True, "info": info}]
        if kind == "planet":
            info["host"] = A.host(e)
        out = []
        for md, c in cs.items():
            t, m, s, _ = prepare(*c)
            name = f"{kind}_{e}_{md}"
            np.savez(_P["work"] / "lc" / f"{name}.npz", t=c[0], m=c[1], e=c[2])
            if md == "K":
                np.savez(_P["work"] / "ae" / f"{name}.npz", t=t, m=m, e=s)
            r = _row(t, m, s, event_id=name, kind=kind, src="ml" if e.startswith("ev-") else "binml", group=e)
            out.append({**r, "e": e, "md": md, "info": info, "flare": flare_features(t, m, s), "run": longest_run(t, m, s)})
        return out
    except Exception as x:  # noqa: BLE001 - hatalı olay sayılır, gizlenmez
        return [{**base, "error": f"{type(x).__name__}: {x}"[:300]}]


def jobs() -> list[tuple[str, str]]:
    t = pd.read_csv(TARGETS)
    j = [*zip(t.kind, t.event_id), *((k, str(FIRST + i)) for k, n in SETS.items() for i in range(n))]
    return [j[i] for i in np.random.default_rng(0).permutation(len(j))]


def table(work: Path, workers: int) -> tuple[pd.DataFrame, list]:
    raw = [json.loads(x) for x in open(work / "make.jsonl", encoding="utf-8")]
    ae = [json.loads(x) for x in open(work / "aethra.jsonl", encoding="utf-8")]
    if len(raw) != len({(r["kind"], r["e"], r.get("md")) for r in raw}) or {(r["kind"], r["e"]) for r in raw} != set(jobs()) \
            or {r["name"] for r in ae} != {p.stem for p in (work / "ae").glob("*.npz")}:
        sys.exit("Olay ya da eğri kümesi plandakiyle aynı değil.")
    rows = [r for r in raw if "cut" in r]
    f = frame(rows)[0].join(pd.DataFrame([r["flare"] for r in rows]))
    f["run"] = [r["run"] for r in rows]
    old = v1_3.tiers(f, f.run)
    todo = [(str(work / "lc" / f"{r['event_id']}.npz"), r["cut"]["fit"]) for r, x in zip(rows, old) if x == T.BOUND]
    with mp.get_context("spawn").Pool(workers) as p:
        fin = dict(p.imap_unordered(A._finite, todo))
    s = pd.read_csv(TARGETS).set_index("event_id").s
    lab = {r["name"]: r.get("label", "HATA") for r in ae}
    d = pd.DataFrame({"kind": [("single_rges" if r["kind"] == "single" and r["e"].startswith("ev-") else r["kind"]) for r in rows], "e": [r["e"] for r in rows],
                      "md": [r["md"] for r in rows], "old": [FI.FINITE if fin.get(r["event_id"]) else x for r, x in zip(rows, old)], "new": v2_0.tiers(f),
                      "ae": [lab.get(r["event_id"]) for r in rows], "x": [r["info"].get("x", np.nan) for r in rows], "host": [r["info"].get("host", np.nan) for r in rows]})
    d["s"] = d.e.map(s)
    return d, [r for r in [*raw, *ae] if "error" in r]


def score(d: pd.DataFrame, err: list) -> dict:
    d = d.assign(n=d.new.isin(T.CANDIDATES), o=d.old.isin(T.CANDIDATES), oh=d.old.isin((*T.CANDIDATES, H.HEAVY)), a=d.ae == "ffp",
                 am=d.ae.isin(A.EVENT), nb=d.new == T.BOUND, ob=d.old == T.BOUND)
    pl = d.kind == "planet"
    w = pl & (d.s >= 2.5)
    groups = {"geniş gezegen": w, "geniş, yıldız görünür": w & (d.host > HOST), "geniş, yıldız görünmez": w & (d.host <= HOST), "yakın gezegen": pl & (d.s < 2.5),
              "serbest": d.kind == "free", "single_rges": d.kind == "single_rges", **{k: d.kind == k for k in SETS}}
    for lo, hi in ((160, 500), (500, 2000), (2000, np.inf)):
        groups[f"geniş, Δχ² {lo}-{hi}"] = w & (d.x > lo) & (d.x <= hi)
    tab = {}
    for k, g in groups.items():
        for md in ("K", "O"):
            z = d[g & (d.md == md)]
            if not len(z):
                continue
            r = {"2.0 aday": rate(z.n), "1.3 aday": rate(z.o), "1.3 aday ya da ağır yoldaş": rate(z.oh), "2.0 BAĞLI": rate(z.nb), "1.3 BAĞLI": rate(z.ob),
                 "2.0 - 1.3 aday": B.paired(z.o, z.n), "2.0 - 1.3 aday ya da ağır": B.paired(z.oh, z.n), "2.0 etiket": z.new.value_counts().to_dict(),
                 "1.3 etiket": z.old.value_counts().to_dict()}
            if z.n.any():
                r["2.0 adayları içinde BAĞLI"] = rate(z.nb[z.n])
            if md == "K":
                r |= {"pyAethra ffp": rate(z.a), "pyAethra ffp ya da microlensing": rate(z.am), "2.0 - pyAethra ffp": B.paired(z.a, z.n),
                      "2.0 - pyAethra ffp ya da microlensing": B.paired(z.am, z.n), "pyAethra etiket": z.ae.value_counts().to_dict()}
            tab[f"{k} {md}"] = r
    g, up = (lambda k, c: tab[f"{k} K"][c]), (lambda k: tab[f"{k} K"]["2.0 aday"][4])
    ok = {"1_genis_artis": g("geniş gezegen", "2.0 - 1.3 aday ya da ağır")[1] >= 0.05, "2_genis_oran": g("geniş gezegen", "2.0 aday")[3] >= 0.65,
          "3_yakin_kayip": g("yakın gezegen", "2.0 - 1.3 aday")[1] >= -0.05, "4_tek_mercek_rges": up("single_rges") <= 0.04, "5_tek_mercek_binml": up("single") <= 0.015,
          "6_cift_yildiz": up("bstar") <= 0.035, "7_cift_kaynak": up("bsource") <= 0.035, "8_duz": up("flat") <= 0.01,
          "9_degisen_parlama": max(up(k) for k in ("eruptive", "flare", "tess", "cv")) <= 0.035,
          "10_serbest_bagli": g("serbest", "2.0 adayları içinde BAĞLI")[4] <= 0.10, "11_yildizi_gorunen_bagli": g("geniş, yıldız görünür", "2.0 adayları içinde BAĞLI")[3] >= 0.85,
          "12_pyaethra": g("geniş gezegen", "2.0 - pyAethra ffp")[1] >= 0.10}
    return {"gecti": {k: bool(x) for k, x in ok.items()}, "tablo": tab, "hatali": err}


def fingerprint() -> dict:
    b = T.REPO / "benchmark"
    fs = [*v1_3.files(), v1_3.MANIFEST, *v2_0.files(), v2_0.MANIFEST, PLAN, TARGETS, B.STARS, *(b / f"{x}.py" for x in (
        "v20_blind_test", "aethra_compare", "aethra_run", "v13_blind_test", "end_fetch", "flare_rows", "heavy_rows", "roman_noise", "vet_binml_rows", "vet_sim",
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
        for x in ("lc", "ae"):
            (a.work / x).mkdir(exist_ok=True)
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
