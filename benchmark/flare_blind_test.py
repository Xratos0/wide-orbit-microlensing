"""Parlama basamağının tek bakışlık kör testi (plan: docs/arastirma/2026-12-25-parlama-basamagi.md).

    python -X utf8 -m benchmark.flare_blind_test --freeze
    python -X utf8 -m benchmark.flare_blind_test --rows test6.jsonl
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
from astrai.wide import triage as T
from benchmark.flare_rows import SETS, TARGETS
from benchmark.vet_blind_test import FILES, OUT, frame, sha

PLAN = T.REPO / "docs" / "arastirma" / "2026-12-25-parlama-basamagi.md"
TARGETS_SHA = "95dedb20a38c9b456164f245acba95a726daa9518156301a865ba993b1697576"
FREEZE, RESULT = OUT / "test6_freeze.json", OUT / "test6_result.json"


def fingerprint() -> dict:
    b, w = T.REPO / "benchmark", T.REPO / "astrai" / "wide"
    more = [w / "heavy.py", H.MODEL, w / "flare.py", w / "flare_fit.py", F.MODEL, TARGETS, OUT / "tess_flare_stars.txt", b / "flare_rows.py",
            b / "flare_blind_test.py", b / "heavy_rows.py", b / "vet_binml_rows.py", b / "vet_blind_test.py", PLAN]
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
    want = pd.Series([r["kind"] for r in rows if not r["event_id"].startswith("ev-")]).value_counts().to_dict()
    if {r["event_id"] for r in rows if r["event_id"].startswith("ev-")} != set(pd.read_csv(TARGETS).event_id) or want != SETS["test6"]:
        sys.exit(f"Olay kümesi plandakiyle aynı değil: {want}")
    bad = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    d, _, second = frame(rows)
    d = pd.concat([d, pd.DataFrame([r["flare"] for r in rows])], axis=1)
    before = H.apply(joblib.load(H.MODEL), d, second)[1]
    after = F.apply(joblib.load(F.MODEL), d, before)[1]
    c1, c2 = np.isin(before, T.CANDIDATES), np.isin(after, T.CANDIDATES)
    k, src, g = d.kind.to_numpy(), d.src.to_numpy(), d.group.to_numpy()
    sets = {"BinML parlama": k == "flare", "TESS parlama": k == "tess", "RGES serbest": (src == "ml") & (k == "free"),
            "RGES geniş gezegen": (src == "ml") & (k == "planet"), "BinML gezegen": (src == "binml") & np.isin(k, ["planet_wide", "planet_close"])}
    ci = lambda x, m: [round(v, 4) for v in T.group_ci(x[m], g[m])]  # noqa: E731
    tab = {n: {"olay": int(m.sum()), "önce": ci(c1, m), "sonra": ci(c2, m), "önce aday": int((c1 & m).sum()),
               "elenen payı": ci(~c2, m & c1)} for n, m in sets.items()}
    e = lambda n: tab[n]["elenen payı"][0]  # noqa: E731
    ok = {"1_binml": e("BinML parlama") >= 0.70 and tab["BinML parlama"]["sonra"][0] <= 0.08, "2_tess": e("TESS parlama") >= 0.65,
          "3_serbest": e("RGES serbest") <= 0.025, "4_genis": e("RGES geniş gezegen") <= 0.02, "5_binml_gezegen": e("BinML gezegen") <= 0.02}
    res = {"gecti": {n: bool(v) for n, v in ok.items()}, "hatali_olay": [[r["event_id"], r["error"]] for r in bad], "tablo": tab}
    RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
