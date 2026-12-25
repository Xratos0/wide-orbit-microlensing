"""Bağımsız üretici testinin tek bakışlık puanlaması (plan: docs/arastirma/2026-12-25-bagimsiz-uretici-plani.md).

    python -X utf8 -m benchmark.vet_binml_test --freeze
    python -X utf8 -m benchmark.vet_binml_test --rows binml.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from astrai.wide import triage as T
from benchmark.vet_binml_rows import N
from benchmark.vet_blind_test import FILES, OUT, frame, sha

PLAN = T.REPO / "docs" / "arastirma" / "2026-12-25-bagimsiz-uretici-plani.md"
FREEZE, RESULT = OUT / "binml_freeze.json", OUT / "binml_result.json"


def fingerprint() -> dict:
    b = T.REPO / "benchmark"
    return {p.relative_to(T.REPO).as_posix(): sha(p) for p in [*FILES, b / "vet_binml_rows.py", b / "vet_binml_test.py",
                                                               b / "vet_blind_test.py", PLAN]}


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
    rows = [json.loads(x) for x in open(a.rows, encoding="utf-8")]
    if len({r["event_id"] for r in rows}) != sum(N.values()):
        sys.exit(f"Olay sayısı plandakiyle aynı değil: {len(rows)}")
    bad = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    d, first, last = frame(rows)
    ids, k = d.event_id.to_numpy(), d.kind.to_numpy()
    c1, c2 = np.isin(first, T.CANDIDATES), np.isin(last, T.CANDIDATES)
    info = [r["info"] for r in rows]
    an = np.array([bool(i.get("anomalous")) for i in info])
    sets = {n: k == n for n in N}
    sets.update({"bstar, sapması saptanabilir": (k == "bstar") & an, "bsource, sapması saptanabilir": (k == "bsource") & an})
    sets.update({f"eruptive {x}": np.array([i.get("kind") == x for i in info]) for x in ("DN", "WZSge", "Bumper")})
    ci = lambda x, m: [round(v, 4) for v in T.group_ci(x[m], ids[m])]  # noqa: E731
    tab = {n: {"olay": int(m.sum()), "ilk": ci(c1, m), "son": ci(c2, m)} for n, m in sets.items()}
    red = 1 - c2[k == "bstar"].sum() / max(c1[k == "bstar"].sum(), 1)
    ok = {"1_cift_yildiz": tab["bstar"]["son"][0] <= 0.05, "2_azalma": red >= 0.60, "3_patlayan": tab["eruptive"]["son"][0] <= 0.02,
          "4_genis": tab["planet_wide"]["son"][0] >= 0.74, "5_tek": tab["single"]["son"][0] <= 0.05}
    res = {"gecti": {x: bool(v) for x, v in ok.items()}, "cift_yildiz_azalma": round(float(red), 3),
           "hatali_olay": [[r["event_id"], r["error"]] for r in bad], "tablo": tab}
    RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
