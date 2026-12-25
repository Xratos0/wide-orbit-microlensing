"""Ağır yoldaş basamağının satırları: BinML üreticisi (vet_binml_rows) ve RGES-PIT ağır gezegenleri. Model çıktısı yok.

    python -X utf8 -m benchmark.heavy_rows --set train --binml KLASOR --curves KLASOR --out heavy_train.jsonl
    python -X utf8 -m benchmark.heavy_rows --set test5 --binml KLASOR --curves KLASOR --out test5.jsonl

`planet_heavy`: q = 10^-2,5–0,03, s 0,2–15. vet_binml_rows'taki uzak geçiş ön elemesi burada uygulanmaz.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from astrai.wide import triage as T
from benchmark import vet_binml_rows as R
from benchmark.vet_rows import _row

TARGETS = T.REPO / "benchmark" / "microlens_targets_heavy.csv"
Q_HEAVY = 10 ** -2.5
SETS = {"train": (1_000_000, {"bstar": 2500, "planet_heavy": 700, "planet_wide": 200, "planet_close": 200, "single": 500,
                              "eruptive": 500, "flare": 500, "lpv": 300, "bsource": 800}),
        "test5": (2_000_000, {"bstar": 1500, "planet_heavy": 700, "single": 700, "eruptive": 600, "flare": 400, "lpv": 300,
                              "bsource": 600})}
_C: dict = {}
_lens0 = R._lens


def _lens(rg, kind):
    if kind != "planet_heavy":
        return _lens0(rg, kind)
    p = R._B["gen"]["NonPSPL"].sample(rg, 72.0)
    p["q"] = R._B["pri"].sample_q(rg, Q_HEAVY, 0.03)
    p["s"] = float(10 ** rg.uniform(math.log10(0.2), math.log10(15.0)))
    return p


def _init(binml: str, curves: str) -> None:
    R._init(binml)
    R._lens = _lens
    R.KINDS = (*R.N, "planet_heavy")
    _C["curves"] = Path(curves)


def _work(j):
    if isinstance(j[1], int):
        return R._work(j)
    kind, x = j
    try:
        z = np.load(_C["curves"] / f"{x['event_id']}.npz")
        r = _row(z["t"], z["m"], z["e"], event_id=x["event_id"], kind=kind, src="ml", group=f"ml-{x['rgespit_event_id'] // 50}")
        return {**r, "info": {k: x[k] for k in ("q", "s", "tE") if x[k] == x[k]}}
    except Exception as e:  # noqa: BLE001 - hatalı olay sayılır, gizlenmez
        return {"event_id": x["event_id"], "kind": kind, "error": f"{type(e).__name__}: {e}"}


def main(argv=None) -> None:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=SETS, required=True)
    ap.add_argument("--binml", required=True)
    ap.add_argument("--curves", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    if a.out.exists():
        sys.exit("--out yeni bir dosya olmalı")
    off, n = SETS[a.set]
    t = pd.read_csv(TARGETS)
    jobs = [(x["kind"], x) for x in t[t.side == a.set].to_dict("records")] + [(k, off + i) for k, m in n.items() for i in range(m)]
    jobs = [jobs[i] for i in np.random.default_rng(0).permutation(len(jobs))]
    with open(a.out, "w", encoding="utf-8") as f, mp.get_context("spawn").Pool(a.workers, _init, (a.binml, a.curves)) as p:
        for i, r in enumerate(p.imap_unordered(_work, jobs, chunksize=2), 1):
            f.write(json.dumps(r) + "\n")
            if i % 200 == 0:
                f.flush()
                print(i, len(jobs), flush=True)


if __name__ == "__main__":
    main()
