"""Eleme basamağının tek bakışlık kör testi (plan: docs/arastirma/2026-12-25-eleme-basamagi.md).

    python -X utf8 -m benchmark.vet_blind_test --rows test4.jsonl

Satırlar benchmark/vet_rows.py ile üretilir (fit, öznitelik, şekil ölçüleri; model çıktısı içermez).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from astrai.microlens import classify
from astrai.wide import triage as T
from astrai.wide import vet as V

OUT = T.REPO / "benchmark" / "microlens_results"
TARGETS = T.REPO / "benchmark" / "microlens_targets_test4.csv"
TARGETS_SHA = "d378733ae297725b14823d7b5124dddfd65985e6e773352516343703f39b258c"
FREEZE, RESULT = OUT / "test4_freeze.json", OUT / "test4_result.json"
N_SIM = {"bstar": 2000, "cv": 800, "bsource": 600}
FILES = [T.REPO / "astrai" / "wide" / n for n in ("triage.py", "vet.py", "shape.py")] + [
    T.MODEL, V.MODEL, T.REPO / "models" / "microlens_xgb.joblib", TARGETS, T.REPO / "benchmark" / "vet_sim.py"]


def sha(p: Path) -> str:
    b = Path(p).read_bytes()
    return hashlib.sha256(b.replace(b"\r\n", b"\n") if Path(p).suffix in (".py", ".csv") else b).hexdigest()


def fingerprint() -> dict:
    return {p.relative_to(T.REPO).as_posix(): sha(p) for p in FILES}


def frame(rows: list[dict]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    d = T._table([{"event_id": r["event_id"], "split": "test4", "truth_cls": "single_lens", "group": r["group"], "error": None,
                   "feat_version": 2, "cuts": {"full": r["cut"]}} for r in rows], classify.load())
    d = pd.concat([d, pd.DataFrame([r["shape"] for r in rows])], axis=1)
    d["kind"], d["src"] = [r["kind"] for r in rows], [r["src"] for r in rows]
    first = np.array(T.predict(joblib.load(T.MODEL), d)[1], dtype=object)
    return d, first, V.apply(joblib.load(V.MODEL), d, first)[1]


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
    n = pd.Series([r["kind"] for r in rows if r["src"] == "sim"]).value_counts().to_dict()
    if {r["event_id"] for r in rows if r["src"] == "ml"} != set(t.event_id) or n != N_SIM:
        sys.exit(f"Olay kümesi plandakiyle aynı değil: benzetim {n}")
    d, first, last = frame(rows)
    d = d.merge(t[["event_id", "s", "final_weight"]], on="event_id", how="left")
    c1, c2 = np.isin(first, T.CANDIDATES), np.isin(last, T.CANDIDATES)
    k, ml = d.kind.to_numpy(), (d.src == "ml").to_numpy()
    wide = ml & (k == "planet") & (d.s >= 2.5).to_numpy()
    sets = {"gezegen s>=2.5": wide, "gezegen s<2.5": ml & (k == "planet") & (d.s < 2.5).to_numpy(), "serbest": ml & (k == "free"),
            "yildiz": ml & (k == "single"), "cift yildiz (sim)": ~ml & (k == "bstar"), "patlayan (sim)": ~ml & (k == "cv"),
            "cift kaynak (sim)": ~ml & (k == "bsource")}
    ci = lambda x, m: [round(v, 4) for v in T.group_ci(x[m], d.event_id.to_numpy()[m])]  # noqa: E731
    tab = {n_: {"olay": int(m.sum()), "ilk": ci(c1, m), "son": ci(c2, m)} for n_, m in sets.items()}
    b = tab["cift yildiz (sim)"]
    ok = {"1_genis": tab["gezegen s>=2.5"]["son"][1] >= 0.78, "2_yildiz": tab["yildiz"]["son"][2] <= 0.05,
          "3_cift_yildiz": 1 - b["son"][0] / b["ilk"][0] >= 0.60, "4_patlayan": tab["patlayan (sim)"]["son"][0] <= 0.03}
    w = d.final_weight.to_numpy(float)
    res = {"gecti": {x: bool(v) for x, v in ok.items()}, "cift_yildiz_azalma": round(1 - b["son"][0] / b["ilk"][0], 3),
           "agirlikli_s>=2.5": {"ilk": round(float(np.average(c1[wide], weights=w[wide])), 4),
                                "son": round(float(np.average(c2[wide], weights=w[wide])), 4)}, "tablo": tab}
    RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
