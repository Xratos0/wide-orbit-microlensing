"""Dondurulmuş zincirin tek bakışlık uçtan uca kör testi ve saflık hesabı (plan: docs/arastirma/2026-12-25-uctan-uca-plan.md).

    python -X utf8 -m benchmark.end_blind_test --freeze
    python -X utf8 -m benchmark.end_blind_test --rows test9.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from astrai.wide import flare as F
from astrai.wide import heavy as H
from astrai.wide import strong as S
from astrai.wide import triage as T
from benchmark.end_rows import SETS, STARS, TARGETS
from benchmark.strong_blind_test import per_flare
from benchmark.vet_blind_test import FILES, OUT, frame, sha

PLAN = T.REPO / "docs" / "arastirma" / "2026-12-25-uctan-uca-plan.md"
FREEZE, RESULT = OUT / "test9_freeze.json", OUT / "test9_result.json"
N = 20_000   # saflık çekilişi


def fingerprint() -> dict:
    b, w = T.REPO / "benchmark", T.REPO / "astrai" / "wide"
    more = [w / "heavy.py", H.MODEL, w / "flare.py", w / "flare_fit.py", F.MODEL, w / "strong.py", TARGETS, STARS, b / "end_fetch.py", b / "end_rows.py",
            b / "end_blind_test.py", b / "strong_blind_test.py", b / "flare_rows.py", b / "heavy_rows.py", b / "vet_binml_rows.py", b / "vet_blind_test.py", PLAN]
    return {p.relative_to(T.REPO).as_posix(): sha(p) for p in [*FILES, *more]}


def boot(x, w, g, n=1000, seed=0) -> np.ndarray:
    """Ağırlıklı oranın grup bazında yeniden örneklenmiş değerleri; ilk eleman nokta tahmini."""
    a = pd.DataFrame({"a": np.asarray(x, float) * w, "b": w, "g": g}).groupby("g")[["a", "b"]].sum().to_numpy()
    s = a[np.random.default_rng(seed).integers(0, len(a), (n, len(a)))].sum(axis=1)
    return np.r_[a[:, 0].sum() / a[:, 1].sum(), s[:, 0] / s[:, 1]]


def boot_flare(x2, hit, star, n=1000) -> np.ndarray:
    rg, g = np.random.default_rng(0), [np.flatnonzero(star == s) for s in np.unique(star)]
    v = [per_flare(x2, hit)]
    for _ in range(n):
        i = np.concatenate([g[j] for j in rg.integers(0, len(g), len(g))])
        v.append(per_flare(x2[i], hit[i]))
    return np.array(v)


def ci(v) -> list:
    return [round(float(x), 5) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]


def purity(rate) -> dict:
    """rate(tür, etiket) -> boot dizisi. Beklenen sayılar benchmark/purity.py ile aynıdır; oranların hepsi bu testten gelir."""
    r = np.random.default_rng(1)
    log = lambda a, b: np.exp(r.uniform(np.log(a), np.log(b), N))  # noqa: E731
    pick = lambda k, c: r.choice(rate(k, c)[1:], N)  # noqa: E731
    beta = r.uniform(0.8, 1.2, N)
    flares = 4e5 * (3 / (np.sqrt(80) / 1.13)) ** beta * log(1, 2.5) * r.uniform(0.2, 1, N)
    mix, x = r.uniform(0, 0.05, N), r.uniform(0, 1, N)
    bound, free, single, binary, source = log(1000, 1500), log(250, 2836), log(54000, 87700), log(1700, 9800), log(335, 3350)
    out = {}
    for name, c in (("Bağlı gezegen", T.BOUND), ("Kısa sinyal", T.SIGNAL)):
        true = bound * pick("planet", c) + free * pick("free_pub", c)
        false = {"tek mercek": single * (pick("single_ml", c) * (1 - x) + pick("single", c) * x), "çift yıldız": binary * pick("bstar_an", c),
                 "çift kaynak": source * pick("bsource_an", c), "parlama": flares * ((1 - mix) * pick("tess", c) + mix * pick("flare", c))}
        s = sum(false.values())
        q = lambda v, d=0: [round(float(z), d) for z in np.percentile(v, [50, 5, 95])]  # noqa: E731
        out[name] = {"gerçek": q(true), "sahte": q(s), "saflık": q(true / (true + s), 3), "kanal": {k: q(v) for k, v in false.items()}}
    return out


def main(argv=None) -> None:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--rows", type=Path)
    a = ap.parse_args(argv)
    if RESULT.exists():
        sys.exit(f"Test zaten bir kez bakıldı: {RESULT}")
    if a.freeze:
        FREEZE.write_text(json.dumps(fingerprint(), indent=2), encoding="utf-8")
        return
    if json.loads(FREEZE.read_text(encoding="utf-8")) != fingerprint():
        sys.exit("Dondurulan dosyalar değişmiş, test durduruldu.")
    rows, tg = [json.loads(x) for x in open(a.rows, encoding="utf-8")], pd.read_csv(TARGETS)
    want = pd.Series([r["kind"] for r in rows if not r["event_id"].startswith("ev-")]).value_counts().to_dict()
    if sorted(r["event_id"] for r in rows if r["event_id"].startswith("ev-")) != sorted(tg.event_id) or want != SETS:
        sys.exit(f"Olay kümesi plandakiyle aynı değil: {want}")
    bad = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    d, _, t = frame(rows)
    d = pd.concat([d, pd.DataFrame([r["flare"] for r in rows])], axis=1)
    t = F.apply(joblib.load(F.MODEL), d, H.apply(joblib.load(H.MODEL), d, t)[1])[1]
    run, dc = np.array([r["run"] for r in rows]), d.delta_chi2.to_numpy()
    t = S.apply(t, dc, run)
    k, g, ml = d.kind.to_numpy(), d.group.to_numpy(), (d.src == "ml").to_numpy()
    s = np.array([float(r["info"].get("s", np.nan)) for r in rows])
    q = np.array([float(r["info"].get("q", np.nan)) for r in rows])
    an = np.array([bool(r["info"].get("anomalous")) for r in rows])
    x2 = np.array([float(r["info"].get("dchi2", np.nan)) for r in rows])
    w = np.where(ml, d.event_id.map(tg.set_index("event_id").weight).to_numpy(float), 1.0)
    pl, one = ml & (k == "planet"), np.ones(len(d))
    m = {"planet": pl, "planet s>=2.5": pl & (s >= 2.5), "planet s 2.5-5": pl & (s >= 2.5) & (s < 5), "planet s>=5": pl & (s >= 5), "planet s<2.5": pl & (s < 2.5),
         "planet q>=0.003": pl & (q >= 0.003), "free": ml & (k == "free"), "free_pub": ml & (k == "free") & (dc >= S.MIN_DCHI2) & (run >= S.MIN_RUN),
         "single_ml": ml & (k == "single"), **{x: ~ml & (k == x) for x in SETS},
         "bstar_an": ~ml & (k == "bstar") & an, "bsource_an": ~ml & (k == "bsource") & an}
    labels = [T.BOUND, T.SIGNAL, H.HEAVY, S.WEAK, F.FLARE]
    tab, store = {}, {}
    for n, z in m.items():
        tab[n] = {"olay": int(z.sum())}
        for c in labels:
            hit = t == c
            v = boot_flare(x2[z], hit[z], g[z]) if n in ("tess", "flare") else boot(hit[z], w[z], g[z])
            store[n, c] = v
            tab[n][c] = [int(hit[z].sum()), *ci(v)]
        for lab, cs in (("aday", T.CANDIDATES), ("aday ya da ağır yoldaş", (*T.CANDIDATES, H.HEAVY))):
            hit = np.isin(t, cs)
            tab[n][lab] = {"ağırlıksız": ci(boot(hit[z], one[z], g[z])), "ağırlıklı": ci(boot_flare(x2[z], hit[z], g[z]) if n in ("tess", "flare") else boot(hit[z], w[z], g[z]))}
    pur = purity(lambda n, c: store[n, c])
    u = lambda n, i=0, lab="aday": tab[n][lab]["ağırlıksız"][i]  # noqa: E731
    ok = {"1_genis": u("planet s>=2.5", 1, "aday ya da ağır yoldaş") >= 0.70, "2_tek": u("single_ml") <= 0.015, "3_cift_yildiz": u("bstar") <= 0.08,
          "4_degisen": u("eruptive") <= 0.03 and u("lpv") <= 0.03, "5_parlama": tab["tess"]["aday"]["ağırlıklı"][0] <= 0.003,
          "6_saflik": pur["Bağlı gezegen"]["saflık"][0] >= 0.50}
    res = {"gecti": {n: bool(v) for n, v in ok.items()}, "hatali_olay": [[r["event_id"], r["error"]] for r in bad], "saflik": pur, "tablo": tab}
    RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
