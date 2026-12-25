"""Ağır yoldaş basamağının tek bakışlık kör testi (plan: docs/arastirma/2026-12-25-agir-yoldas-basamagi.md).

    python -X utf8 -m benchmark.heavy_blind_test --freeze
    python -X utf8 -m benchmark.heavy_blind_test --rows test5.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from astrai.wide import heavy as H
from astrai.wide import triage as T
from benchmark.heavy_rows import SETS, TARGETS
from benchmark.vet_blind_test import FILES, OUT, frame, sha

PLAN = T.REPO / "docs" / "arastirma" / "2026-12-25-agir-yoldas-basamagi.md"
TARGETS_SHA = "3934330be7fd0733fbd1a6a245f2e635f8917263375e4a13f986bb773e2551e1"
FREEZE, RESULT = OUT / "test5_freeze.json", OUT / "test5_result.json"


def fingerprint() -> dict:
    b, w = T.REPO / "benchmark", T.REPO / "astrai" / "wide"
    more = [w / "heavy.py", H.MODEL, TARGETS, b / "heavy_rows.py", b / "heavy_blind_test.py", b / "vet_binml_rows.py", b / "vet_blind_test.py", PLAN]
    return {p.relative_to(T.REPO).as_posix(): sha(p) for p in [*FILES, *more]}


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
        if sha(TARGETS) != TARGETS_SHA:
            sys.exit("Hedef listesi plandakiyle aynı değil.")
        FREEZE.write_text(json.dumps(fingerprint(), indent=2), encoding="utf-8")
        return
    if json.loads(FREEZE.read_text(encoding="utf-8")) != fingerprint():
        sys.exit("Dondurulan dosyalar değişmiş, test durduruldu.")
    rows = [json.loads(x) for x in open(a.rows, encoding="utf-8")]
    t = pd.read_csv(TARGETS)
    t = t[t.side == "test5"]
    bad = [r for r in rows if "error" in r]
    want = pd.Series([r["kind"] for r in rows if not r["event_id"].startswith("ev-")]).value_counts().to_dict()
    if {r["event_id"] for r in rows if r["event_id"].startswith("ev-")} != set(t.event_id) or want != SETS["test5"][1]:
        sys.exit(f"Olay kümesi plandakiyle aynı değil: {want}")
    rows = [r for r in rows if "error" not in r]
    d, _, second = frame(rows)
    third = H.apply(joblib.load(H.MODEL), d, second)[1]
    cand, new = np.isin(second, T.CANDIDATES), third == H.HEAVY
    ml, k = (d.src == "ml").to_numpy(), d.kind.to_numpy()
    s = np.array([float(r["info"].get("s", np.nan)) for r in rows])
    an = np.array([bool(r["info"].get("anomalous")) for r in rows])
    w = d.event_id.map(t.set_index("event_id").final_weight).to_numpy(float)
    p = ml & (k == "planet")
    sets = {"RGES ağır, hepsi": p, "RGES ağır, s>=2.5": p & (s >= 2.5), "RGES ağır, s 2.5-5": p & (s >= 2.5) & (s < 5),
            "RGES ağır, s>=5": p & (s >= 5), "RGES ağır, s<2.5": p & (s < 2.5)}
    sets.update({f"BinML {x}": ~ml & (k == x) for x in SETS["test5"][1]})
    sets["BinML planet_heavy, s>=2.5"] = ~ml & (k == "planet_heavy") & (s >= 2.5)
    sets["BinML bstar, sapması saptanabilir"] = ~ml & (k == "bstar") & an
    sets["BinML bsource, sapması saptanabilir"] = ~ml & (k == "bsource") & an
    ci = lambda x, m: [round(v, 4) for v in T.group_ci(x[m], d.group.to_numpy()[m])]  # noqa: E731
    tab = {n: {"olay": int(m.sum()), "gezegen adayi": ci(cand, m), "eklenen": ci(new, m), "yakalanan": ci(cand | new, m)}
           for n, m in sets.items()}
    g = lambda n, c, i=0: tab[n][c][i]  # noqa: E731
    ok = {"1_genis": g("RGES ağır, s>=2.5", "yakalanan", 1) >= 0.50 and g("RGES ağır, s>=2.5", "eklenen") >= 0.10,
          "2_hepsi": g("RGES ağır, hepsi", "yakalanan") >= 0.60, "3_binml": g("BinML planet_heavy", "yakalanan") >= 0.75,
          "4_yanlis": all(g(f"BinML {x}", "eklenen") <= lim for x, lim in
                          (("single", 0.01), ("eruptive", 0.01), ("lpv", 0.01), ("flare", 0.02))),
          "5_cift_kaynak": g("BinML bsource", "eklenen") <= 0.05,
          "6_cift_yildiz": g("BinML bstar, sapması saptanabilir", "yakalanan") >= 0.70}
    x = p & (s >= 2.5)
    res = {"gecti": {n: bool(v) for n, v in ok.items()}, "hatali_olay": [[r["event_id"], r["error"]] for r in bad],
           "agirlikli RGES s>=2.5": {"gezegen adayi": round(float(np.average(cand[x], weights=w[x])), 4),
                                     "yakalanan": round(float(np.average((cand | new)[x], weights=w[x])), 4)}, "tablo": tab}
    RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
