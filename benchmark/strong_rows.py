"""test7 satırları: kısa sinyal şartının (astrai/wide/strong.py) kör testi. Model çıktısı yok.

    python -X utf8 -m benchmark.strong_rows --binml KLASOR --curves KLASOR --out test7.jsonl
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from astrai.wide import triage as T
from astrai.wide.flare_fit import flare_features
from astrai.wide.strong import longest_run
from benchmark import flare_rows as FB
from benchmark import vet_binml_rows as R
from benchmark.vet_rows import _row

TARGETS = T.REPO / "benchmark" / "microlens_targets_strong.csv"
STARS = T.REPO / "benchmark" / "microlens_results" / "tess_flare_stars.txt"
SETS = {"tess": 5000, "flare": 1500, "single": 1000}
TESS_OFFSET, BINML_OFFSET = 100_000, 4_000_000


def _work(j) -> dict:
    kind, x = j
    name = x["event_id"] if isinstance(x, dict) else f"test7-{kind}-{x}"
    try:
        if isinstance(x, dict):
            z = np.load(FB._C["curves"] / f"{name}.npz")
            d = {"t": z["t"], "m": z["m"].astype(float), "e": z["e"].astype(float), "info": {}}
            src, group = "ml", f"ml-{x['rgespit_event_id'] // 50}"
        else:
            d = FB._tess(TESS_OFFSET + x, "test6") if kind == "tess" else R.draw(kind, BINML_OFFSET + x)
            if d is None:
                return {"event_id": name, "kind": kind, "error": "çekiliş bulunamadı"}
            src, group = ("tess", d["info"]["star"]) if kind == "tess" else ("binml", name)
        r = _row(d["t"], d["m"], d["e"], event_id=name, kind=kind, src=src, group=group)
        if r is None:
            return {"event_id": name, "kind": kind, "error": "kısa"}
        return {**r, "info": d["info"], "flare": flare_features(d["t"], d["m"], d["e"]), "run": longest_run(d["t"], d["m"], d["e"])}
    except Exception as e:  # noqa: BLE001 - hatalı olay sayılır, gizlenmez
        return {"event_id": name, "kind": kind, "error": f"{type(e).__name__}: {e}"}


def main(argv=None) -> None:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binml", required=True)
    ap.add_argument("--curves", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    if a.out.exists():
        sys.exit("--out yeni bir dosya olmalı")
    st = STARS.read_text(encoding="utf-8").split()
    stars = {s: [e for e in st if FB.star_side(e) == s] for s in FB.SETS}
    jobs = [(k, i) for k, n in SETS.items() for i in range(n)] + [("free", x) for x in pd.read_csv(TARGETS).to_dict("records")]
    jobs = [jobs[i] for i in np.random.default_rng(0).permutation(len(jobs))]
    with open(a.out, "w", encoding="utf-8") as f, mp.get_context("spawn").Pool(a.workers, FB._init, (a.binml, a.curves, stars)) as p:
        for i, r in enumerate(p.imap_unordered(_work, jobs, chunksize=2), 1):
            f.write(json.dumps(r) + "\n")
            if i % 200 == 0:
                f.flush()
                print(i, len(jobs), flush=True)


if __name__ == "__main__":
    main()
