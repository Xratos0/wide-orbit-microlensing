"""Mercek modeli oturtmanın tek bakışlık kör testi (plan: docs/arastirma/2026-12-25-mercek-modeli-plani.md).

    python -X utf8 -m benchmark.lensfit_blind_test --freeze
    python -X utf8 -m benchmark.lensfit_blind_test --rows test8.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from astrai.wide import triage as T
from benchmark.lensfit_rows import TARGETS
from benchmark.vet_blind_test import OUT, sha

PLAN = T.REPO / "docs" / "arastirma" / "2026-12-25-mercek-modeli-plani.md"
FREEZE, RESULT = OUT / "test8_freeze.json", OUT / "test8_result.json"


def fingerprint() -> dict:
    b = T.REPO / "benchmark"
    fs = [T.REPO / "astrai" / "wide" / "lensfit.py", TARGETS, b / "lensfit_rows.py", b / "lensfit_blind_test.py", b / "vet_binml_rows.py", b / "vet_sim.py", PLAN]
    return {p.relative_to(T.REPO).as_posix(): sha(p) for p in fs}


def rate(x) -> list:
    k, n = int(np.sum(x)), len(x)
    return [k, n, round(k / n, 4), round(float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0, 4), round(float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0, 4)]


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
    r, t = pd.DataFrame([json.loads(x) for x in open(a.rows, encoding="utf-8")]), pd.read_csv(TARGETS)
    if sorted(r.event_id) != sorted(t.event_id):
        sys.exit("Olay kümesi plandakiyle aynı değil.")
    d = t.merge(r.rename(columns={"q": "q_fit", "s": "s_fit"}), on="event_id")
    star, fit = d.star.astype(bool), d.fit_ok.fillna(False).astype(bool)
    pl, bi, wide = d.kind == "planet", d.kind == "bstar", d.s >= 2.5
    sets = {"çift yıldız": bi, "çift yıldız, BinML": bi & (d.src == "binml"), "çift yıldız, ikinci simülatör": bi & (d.src == "sim"),
            "gezegen": pl, "gezegen, s>=2.5": pl & wide, "gezegen, s<2.5": pl & ~wide,
            "gezegen, q>=0.003": pl & (d.q >= 0.003), "gezegen, q<0.003": pl & (d.q < 0.003)}
    tab = {n: {"yıldız denen": rate(star[m]), "model oturan": rate(fit[m])} for n, m in sets.items() if m.any()}
    w = d.final_weight.fillna(0).to_numpy()
    tab["gezegen"]["ağırlıklı yıldız denen"] = round(float(np.average(star[pl], weights=w[pl])), 4)
    g = lambda n: tab[n]["yıldız denen"]  # noqa: E731
    ok = {"1_yakalama": g("çift yıldız")[2] >= 0.50, "2_kayip": g("gezegen")[2] <= 0.05 and g("gezegen")[4] <= 0.10, "3_genis": g("gezegen, s>=2.5")[2] <= 0.05}
    err = [] if "error" not in d else d[d.error.notna()][["event_id", "error"]].values.tolist()
    res = {"gecti": {n: bool(v) for n, v in ok.items()}, "hatali_olay": err, "sure_ortanca_sn": float(d.sec.median()), "tablo": tab}
    RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
