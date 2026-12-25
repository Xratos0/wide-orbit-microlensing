"""Zincirin test9 olaylarında basit yöntemlerle ve BinML ile karşılaştırılması (plan: docs/arastirma/2026-12-26-karsilastirma-plani.md).

    python -X utf8 -m benchmark.compare_rivals --test9 test9.jsonl --tune train.jsonl heavy_train.jsonl tess_train.jsonl
        --binml-test9 DOSYA --binml-tune DOSYA --psig psig.json psig_tune.json --out karsilastirma.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from astrai.wide import flare as F
from astrai.wide import heavy as H
from astrai.wide import strong as S
from astrai.wide import triage as T
from benchmark.end_fetch import TARGETS
from benchmark.strong_blind_test import per_flare
from benchmark.vet_blind_test import frame

BINML_T = 0.9563422799110413
g = lambda a, b: float(np.sqrt(a * b))  # noqa: E731
N_SINGLE, N_BIN, N_SRC = g(54000, 87700), g(1700, 9800), g(335, 3350)
N_FLARE = 4e5 * (3 / (np.sqrt(80) / 1.13)) * g(1, 2.5) * 0.6
READ = lambda p: [r for r in map(json.loads, open(p, encoding="utf-8")) if "error" not in r]  # noqa: E731


def table(rows, binml, psig) -> pd.DataFrame:
    d = frame(rows)[0]
    f = pd.DataFrame([r["cut"]["fit"] for r in rows])
    d["tE"], d["excess"] = f.tE.to_numpy(), (f.chi2 - f.dof).to_numpy()
    d["run"] = [r.get("run", np.nan) for r in rows]
    d["pts"] = d.n_event_points
    d["pub"] = (d.delta_chi2 >= S.MIN_DCHI2) & (np.where(d.run.notna(), d.run, d.pts) >= S.MIN_RUN)
    d["s"] = [float((r.get("info") or {}).get("s", np.nan) or np.nan) for r in rows]
    d["anom"] = [bool((r.get("info") or {}).get("anomalous")) for r in rows]
    d["x2"] = [float((r.get("info") or {}).get("dchi2", np.nan) or np.nan) for r in rows]
    d["p"] = [binml.get(e, np.nan) for e in d.event_id]
    d["vis"] = np.array([psig.get(e, np.nan) for e in d.event_id]) > 160
    d["ml"] = d.src == "ml"
    return d


def false_count(d, hit, w) -> dict:
    k, ml = d.kind.to_numpy(), d.ml.to_numpy()
    r = lambda z, u=None: float(np.average(hit[z], weights=None if u is None else u[z])) if z.any() else 0.0  # noqa: E731
    a, b = r(ml & (k == "single"), w), r(~ml & (k == "single"))
    fl = 0.975 * per_flare(d.x2.to_numpy()[k == "tess"], hit[k == "tess"]) + 0.025 * per_flare(d.x2.to_numpy()[k == "flare"], hit[k == "flare"])
    c = {"tek mercek": N_SINGLE * (a + b) / 2, "çift yıldız": N_BIN * r((k == "bstar") & ~ml & d.anom.to_numpy()),
         "çift kaynak": N_SRC * r((k == "bsource") & ~ml & d.anom.to_numpy()), "parlama": N_FLARE * fl}
    return {**c, "toplam": sum(c.values())}


def recall(d, hit) -> dict:
    p, out = (d.ml & (d.kind == "planet")).to_numpy(), {}
    for n, z in {"geniş": p & (d.s >= 2.5).to_numpy(), "yakın": p & (d.s < 2.5).to_numpy(), "serbest": (d.kind == "free").to_numpy()}.items():
        if z.any():
            out[n] = [round(v, 3) for v in T.group_ci(hit[z], d.group.to_numpy()[z])]
            if n != "serbest":
                out[n + " görünür"] = [round(v, 3) for v in T.group_ci(hit[z & d.vis.to_numpy()], d.group.to_numpy()[z & d.vis.to_numpy()])]
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test9", required=True)
    ap.add_argument("--tune", nargs="+", required=True)
    ap.add_argument("--binml-test9", required=True)
    ap.add_argument("--binml-tune", required=True)
    ap.add_argument("--psig", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    psig = {}
    for x in a.psig:
        psig.update(json.load(open(x)))
    pm = lambda p: {r["event_id"]: max(v[2] for v in r["p"]) for r in READ(p)}  # noqa: E731
    r9 = READ(a.test9)
    d = table(r9, pm(a.binml_test9), psig)
    w = d.event_id.map(pd.read_csv(TARGETS).set_index("event_id").weight).fillna(1).to_numpy()
    x = pd.concat([d, pd.DataFrame([r["flare"] for r in r9])], axis=1)
    t = S.apply(F.apply(joblib.load(F.MODEL), x, H.apply(joblib.load(H.MODEL), x, frame(r9)[2])[1])[1], d.delta_chi2, d.run)
    chain, heavy = np.isin(t, T.CANDIDATES), np.isin(t, (*T.CANDIDATES, H.HEAVY))
    budget = false_count(d, chain, w)["toplam"]
    bt = pm(a.binml_tune)
    rt = [r for p in a.tune for r in READ(p) if r["event_id"] in bt]
    u = table(rt, bt, psig)
    meta = pd.read_parquet(T.META, columns=["name", "final_weight"])
    import hashlib
    fw = dict(zip(["ev-" + hashlib.sha1(n.encode()).hexdigest()[:16] for n in meta.name], meta.final_weight))
    wu = np.array([fw.get(e, 1.0) for e in u.event_id])
    old = lambda q: np.isin(q.status_full, ["ANOMALİ ADAYI", "KISA OLAY ADAYI"])  # noqa: E731
    b3 = lambda q, R, tau: ((q.excess >= R) | ((q.tE < tau) & q.pub)).to_numpy()  # noqa: E731
    b4 = lambda q, c: (q.p >= c).to_numpy()  # noqa: E731
    b5 = lambda q, c, tau: ((q.p >= c) | ((q.tE < tau) & q.pub)).to_numpy()  # noqa: E731

    def tune(rule, grid):
        best = None
        for par in grid:
            h = rule(u, *par)
            if false_count(u, h, wu)["toplam"] > budget:
                continue
            v = recall(u, h) if best is None else None
            p = (u.ml & (u.kind == "planet") & u.vis).to_numpy()
            s = np.mean([h[p & (u.s >= 2.5).to_numpy()].mean(), h[p & (u.s < 2.5).to_numpy()].mean()])
            if best is None or s > best[0]:
                best = (float(s), par)
            del v
        return best

    R = [*np.geomspace(50, 1e6, 60), np.inf]
    tau = [0.0, *np.geomspace(0.05, 5, 30)]
    c = [*(1 - np.geomspace(1e-4, 0.5, 60)), 1.01]
    best = {"B3": tune(b3, [(i, j) for i in R for j in tau]), "B4": tune(b4, [(i,) for i in c]), "B5": tune(b5, [(i, j) for i in c for j in tau])}
    m = {"Zincir (aday)": chain, "Zincir + AĞIR YOLDAŞ": heavy, "B1 yayın ölçütü": d["pub"].to_numpy(), "B2 eski ana hat": old(d),
         "B3 basit kural, ayarlı": b3(d, *best["B3"][1]), "B4 BinML, kendi eşiği": b4(d, BINML_T), "B4 BinML, ayarlı": b4(d, *best["B4"][1]),
         "B5 BinML + kısa olay, ayarlı": b5(d, *best["B5"][1])}
    res = {"bütçe": budget, "ayar": {k: v and [v[0], [float(z) for z in v[1]]] for k, v in best.items()}, "eksik BinML puanı": int(d.p.isna().sum()),
           "yöntem": {n: {"sahte": {k: round(v) for k, v in false_count(d, h, w).items()}, "yakalama": recall(d, h)} for n, h in m.items()}}
    # betimleyici: test9'da aynı sahte sayısı (eşik test9'da seçilir, rakibin lehine)
    p = (d.ml & (d.kind == "planet") & d.vis).to_numpy()
    wide, close = p & (d.s >= 2.5).to_numpy(), p & (d.s < 2.5).to_numpy()
    res["test9'da en iyi eşik"] = {}
    for n, rule, grid in (("B3", b3, [(i, j) for i in R for j in tau]), ("B4", b4, [(i,) for i in c]), ("B5", b5, [(i, j) for i in c for j in tau])):
        ok = [(h[wide].mean(), h[close].mean(), par) for par in grid for h in [rule(d, *par)] if false_count(d, h, w)["toplam"] <= budget]
        z = max(ok, key=lambda v: v[0]) if ok else None
        res["test9'da en iyi eşik"][n] = z and {"geniş görünür": round(float(z[0]), 3), "yakın görünür": round(float(z[1]), 3), "eşik": [float(v) for v in z[2]]}
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
