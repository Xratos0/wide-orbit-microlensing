"""test9 satırları: dondurulmuş zincirin tamamının kör testi. Model çıktısı yok.

    python -X utf8 -m benchmark.end_rows --binml KLASOR --curves KLASOR --out test9.jsonl

KLASOR'da test9 RGES-PIT eğrileri (benchmark.end_fetch) ve TESS parlama yıldızlarının eğrileri bulunur. Yarıda kalırsa sürer.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from astrai.wide.flare_fit import flare_features
from astrai.wide.strong import longest_run
from benchmark import flare_rows as FB
from benchmark import vet_binml_rows as R
from benchmark.end_fetch import TARGETS
from benchmark.strong_rows import STARS
from benchmark.vet_rows import _row

SETS = {"bstar": 1500, "bsource": 600, "single": 1000, "eruptive": 600, "lpv": 300, "flare": 800, "planet_wide": 250, "planet_close": 250,
        "planet_heavy": 200, "tess": 3000}
TESS_OFFSET, BINML_OFFSET = 200_000, 6_000_000


def _work(j) -> dict:
    kind, x = j
    name = x["event_id"] if isinstance(x, dict) else f"test9-{kind}-{x}"
    try:
        if isinstance(x, dict):
            z = np.load(FB._C["curves"] / f"{name}.npz")
            d = {"t": z["t"], "m": z["m"].astype(float), "e": z["e"].astype(float), "info": {k: x[k] for k in ("q", "s", "tE") if x[k] == x[k]}}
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
    ap.add_argument("--sim-only", action="store_true", help="yalnız benzetim satırları (RGES-PIT eğrileri inerken)")
    a = ap.parse_args(argv)
    done = {json.loads(x)["event_id"] for x in open(a.out, encoding="utf-8")} if a.out.exists() else set()
    st = STARS.read_text(encoding="utf-8").split()
    stars = {s: [e for e in st if FB.star_side(e) == s] for s in FB.SETS}
    jobs = [(k, i) for k, n in SETS.items() for i in range(n)] + [(x["kind"], x) for x in pd.read_csv(TARGETS).to_dict("records")]
    jobs = [jobs[i] for i in np.random.default_rng(0).permutation(len(jobs))]
    total = len(jobs)
    jobs = [j for j in jobs if (j[1]["event_id"] if isinstance(j[1], dict) else f"test9-{j[0]}-{j[1]}") not in done]
    if a.sim_only:
        jobs = [j for j in jobs if not isinstance(j[1], dict)]
    with open(a.out, "a", encoding="utf-8") as f, mp.get_context("spawn").Pool(a.workers, FB._init, (a.binml, a.curves, stars)) as p:
        for i, r in enumerate(p.imap_unordered(_work, jobs, chunksize=2), 1):
            f.write(json.dumps(r) + "\n")
            if i % 200 == 0:
                f.flush()
                print(i + len(done), total, flush=True)


if __name__ == "__main__":
    main()
