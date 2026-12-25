"""Parlama basamağının satırları: BinML parlamaları, tek tek kesilmiş gerçek TESS parlamaları ve RGES-PIT gezegenleri. Model çıktısı yok.

    python -X utf8 -m benchmark.flare_rows --set tess_train --binml KLASOR --curves KLASOR --out DOSYA
    python -X utf8 -m benchmark.flare_rows --set test6 --binml KLASOR --curves KLASOR --out DOSYA

TESS: RGES-PIT/FalsePositives içindeki 200 `fl` yıldızından (Roman kadansına örneklenmiş gerçek eğriler) tek parlama kesilir, kalan her yer
düz bırakılır, BinML'in gürültüsü ve altı sezonluk takvimiyle yeniden gözlenir. Böylece şekil gerçek, yıldız ise tek kez parlamış olur.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from astrai.wide import triage as T
from astrai.wide.flare_fit import flare_features
from benchmark import heavy_rows as HR
from benchmark import vet_binml_rows as R
from benchmark.vet_rows import _row
from benchmark.vet_sim import SEASONS

TARGETS = T.REPO / "benchmark" / "microlens_targets_flare.csv"
OFFSET = 3_000_000
SETS = {"tess_train": {"tess": 3000}, "test6": {"tess": 2400, "flare": 1000, "planet_wide": 250, "planet_close": 250}}
_C: dict = {}


def star_side(event_id: str) -> str:
    return ("tess_train", "test6")[int(hashlib.sha1(f"flare:{event_id}".encode()).hexdigest(), 16) % 2]


def real_flares(t, mag) -> list[tuple[np.ndarray, np.ndarray]]:
    """Eğrideki parlamalar: (tepeye göre süre, tabana göre akı fazlası)."""
    o = np.argsort(t)
    t, f = t[o], 10 ** (-0.4 * (mag[o] - np.median(mag)))
    base = pd.Series(f).rolling(61, center=True, min_periods=5).median().to_numpy()
    r = f / base - 1
    sig, q, out = 1.05 * np.median(np.abs(np.diff(f))), r.copy(), []
    while len(out) < 30:
        i = int(np.nanargmax(q))
        if q[i] < 12 * sig or q[i] < 0.02:
            break
        k = (t > t[i] - 0.06) & (t < t[i] + 0.3)
        if k.sum() > 25 and np.diff(t[k]).max() < 0.012:  # parlama boyunca gözlem boşluğu olmasın
            x, y = t[k] - t[i], np.where(r[k] > 2 * sig, r[k], 0.0)
            y[x < -0.03] = 0.0
            out.append((x, y))
        q[np.abs(t - t[i]) < 0.4] = -9
    return out


def _tess(i: int, side: str) -> dict | None:
    g2, rules = R._B["g2"], R._B["rules"]
    rg = np.random.default_rng([626, i, side == "test6"])
    ref = g2.ROMAN_BANDS_V22["F146"]
    for _ in range(500):
        e = _C["stars"][side][int(rg.integers(len(_C["stars"][side])))]
        if e not in _C["cache"]:
            z = np.load(_C["curves"] / f"{e}.npz")
            _C["cache"][e] = real_flares(z["t"].astype(float), z["m"].astype(float))
        fl = _C["cache"][e]
        if not fl:
            continue
        x, y = fl[int(rg.integers(len(fl)))]
        t = np.concatenate([g2._audited_band_grid(rg, g2.SurveyConfigV2())["F146"] + s for s in SEASONS])
        d = np.interp(t - t[int(rg.integers(len(t)))], x, y, left=0.0, right=0.0) * 10 ** rg.uniform(-0.5, 0.3)
        band = replace(ref, background_e2=ref.background_e2 * 10 ** rg.uniform(math.log10(0.5), 1.0))
        base = float(rg.uniform(17.5, 23.5))
        m = base - 2.5 * np.log10(1 + g2._sample_shared_blending(rg) * d)
        z2 = ((m - base) / R._B["sigma"](band, m)) ** 2
        if z2.sum() < rules.dchi2_impulsive or np.abs(m - base).max() < rules.min_amp_std:
            continue
        ok, mo, me = g2._observe_v2(band, m, rg, 0.0)
        ok &= np.isfinite(mo) & np.isfinite(me)
        return {"t": 11450.0 + t[ok], "m": mo[ok], "e": me[ok], "info": {"star": e, "dchi2": float(z2.sum()), "base": base}}
    return None


def _init(binml: str, curves: str, stars: dict) -> None:
    HR._init(binml, curves)
    _C.update(curves=Path(curves), stars=stars, cache={})


def _work(j) -> dict:
    kind, x, side = j
    name = x["event_id"] if isinstance(x, dict) else f"{'tess' if kind == 'tess' else 'binml'}-{side}-{kind}-{x}"
    try:
        if isinstance(x, dict):
            z = np.load(_C["curves"] / f"{name}.npz")
            d = {"t": z["t"], "m": z["m"].astype(float), "e": z["e"].astype(float), "info": {k: x[k] for k in ("q", "s", "tE") if x[k] == x[k]}}
            src, group = "ml", f"ml-{x['rgespit_event_id'] // 50}"
        else:
            d = _tess(x, side) if kind == "tess" else R.draw(kind, OFFSET + x)
            if d is None:
                return {"event_id": name, "kind": kind, "error": "çekiliş bulunamadı"}
            src, group = ("tess", d["info"]["star"]) if kind == "tess" else ("binml", name)
        r = _row(d["t"], d["m"], d["e"], event_id=name, kind=kind, src=src, group=group)
        return {**r, "info": d["info"], "flare": flare_features(d["t"], d["m"], d["e"])} if r else {"event_id": name, "kind": kind, "error": "kısa"}
    except Exception as e:  # noqa: BLE001 - hatalı olay sayılır, gizlenmez
        return {"event_id": name, "kind": kind, "error": f"{type(e).__name__}: {e}"}


def main(argv=None) -> None:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=SETS, required=True)
    ap.add_argument("--binml", required=True)
    ap.add_argument("--curves", required=True)
    ap.add_argument("--stars", type=Path, default=T.REPO / "benchmark" / "microlens_results" / "tess_flare_stars.txt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    if a.out.exists():
        sys.exit("--out yeni bir dosya olmalı")
    st = a.stars.read_text(encoding="utf-8").split()
    stars = {s: [e for e in st if star_side(e) == s] for s in SETS}
    jobs = [(k, i, a.set) for k, n in SETS[a.set].items() for i in range(n)]
    if a.set == "test6":
        jobs += [(x["kind"], x, a.set) for x in pd.read_csv(TARGETS).to_dict("records")]
    jobs = [jobs[i] for i in np.random.default_rng(0).permutation(len(jobs))]
    with open(a.out, "w", encoding="utf-8") as f, mp.get_context("spawn").Pool(a.workers, _init, (a.binml, a.curves, stars)) as p:
        for i, r in enumerate(p.imap_unordered(_work, jobs, chunksize=2), 1):
            f.write(json.dumps(r) + "\n")
            if i % 200 == 0:
                f.flush()
                print(i, len(jobs), flush=True)


if __name__ == "__main__":
    main()
