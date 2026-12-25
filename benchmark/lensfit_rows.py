"""test8 satırları: mercek modeli oturtmanın (astrai/wide/lensfit.py) kör testi. Gerçek q, s kullanılmaz ve yazılmaz.

    python -X utf8 -m benchmark.lensfit_rows --binml KLASOR --curves KLASOR [KLASOR ...] --out test8.jsonl

Yarıda kalırsa aynı komut kaldığı yerden sürer. İki çekirdekte 400 olay yaklaşık 3 saat.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import signal
import time
from pathlib import Path

import numpy as np
import pandas as pd

from astrai.microlens.bench import runner
from astrai.microlens.schema import MLLightCurve
from astrai.wide import lensfit as L
from astrai.wide import triage as T
from benchmark import vet_binml_rows as R
from benchmark import vet_sim as VS
from benchmark.vet_rows import TE_POOL

TARGETS = T.REPO / "benchmark" / "microlens_targets_lens.csv"
LIMIT = 900  # sn; aşan olay kararsız sayılır
_C: dict = {}


def _init(binml: str, curves: list[str]) -> None:
    import VBMicrolensing
    R._init(binml)
    v = VBMicrolensing.VBMicrolensing()
    v.RelTol = v.Tol = 1e-3
    _C.update(curves=[Path(c) for c in curves], vbm=v, te=np.load(TE_POOL))


def curve(name: str) -> tuple:
    if name.startswith("ev-"):
        p = next(c / f"{name}.npz" for c in _C["curves"] if (c / f"{name}.npz").exists())
        d = np.load(p)
    elif name.startswith("binml-"):
        d = R.draw(name.split("-")[1], int(name.rsplit("-", 1)[1]))
    else:  # sim-<tohum>-<tür>-<no>
        _, seed, kind, i = name.split("-")
        d = VS.draw(kind, np.random.default_rng([int(seed), VS.KINDS.index(kind), int(i)]), _C["te"], _C["vbm"])
    return tuple(np.asarray(d[k], float) for k in "tme")


def guesses(cut: dict) -> list:
    f, s = cut["fit"], cut.get("second") or {}
    g = [(f["t0"], f["u0"], f["tE"])]
    if s.get("t0") and s.get("tE"):
        g.append((s["t0"], s.get("u0") or 0.3, s["tE"]))
    return g


def _alarm(*_):
    raise TimeoutError(f"{LIMIT} sn aşıldı")


def _work(name: str) -> dict:
    t0 = time.time()
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(LIMIT)
    try:
        t, m, e = curve(name)
        cut = runner._cut(MLLightCurve(name, t, m, e, np.full(len(t), "F146", dtype=object)))
        r = L.classify(t, m, e, guesses(cut))
        return {"event_id": name, "pspl_chi2": cut["fit"]["chi2"], **r, "star": L.is_star(r), "sec": round(time.time() - t0, 1)}
    except Exception as x:  # noqa: BLE001 - hatalı olay sayılır, gizlenmez
        return {"event_id": name, "error": f"{type(x).__name__}: {x}", "star": False, "sec": round(time.time() - t0, 1)}
    finally:
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)


def main(argv=None) -> None:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binml", required=True)
    ap.add_argument("--curves", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    done = {json.loads(x)["event_id"] for x in open(a.out, encoding="utf-8")} if a.out.exists() else set()
    jobs = [e for e in pd.read_csv(TARGETS).event_id if e not in done]
    with open(a.out, "a", encoding="utf-8") as f, mp.get_context("spawn").Pool(a.workers, _init, (a.binml, a.curves)) as p:
        for i, r in enumerate(p.imap_unordered(_work, jobs), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 20 == 0:
                print(i + len(done), len(jobs) + len(done), flush=True)


if __name__ == "__main__":
    main()
