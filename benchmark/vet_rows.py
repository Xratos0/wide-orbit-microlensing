"""Eleme basamağının satırlarını üretir (fit, öznitelik, şekil ölçüleri; model çıktısı yok).

    python -X utf8 -m benchmark.vet_rows --fetch --curves KLASOR                  # test4 eğrilerini indirir
    python -X utf8 -m benchmark.vet_rows --curves KLASOR --out test4.jsonl        # test4 + tohum 909 benzetimi, 2 çekirdekte ~13 dk
    python -X utf8 -m benchmark.vet_rows --sim-train --out sim.jsonl              # eğitim tablosunun benzetim bölümü (tohum 101)

VBMicrolensing gerekir. Eğitim tablosunun RGES-PIT bölümü yeniden üretilmez; hazır tablo microlens_results/vet_train.parquet dosyasıdır.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from astrai.microlens.bench import runner
from astrai.microlens.fit import PSPLFit
from astrai.microlens.schema import MLLightCurve
from astrai.wide import triage as T
from astrai.wide.shape import shape_features
from benchmark import vet_sim as VS

TARGETS = T.REPO / "benchmark" / "microlens_targets_test4.csv"
TE_POOL = T.REPO / "benchmark" / "microlens_results" / "vet_te_pool.npy"
N_TEST = {"bstar": 2000, "cv": 800, "bsource": 600}
N_TRAIN = {"planet": 1500, "bstar": 1700, "bsource": 700, "single": 500, "cv": 900}
PLANET_MASS_MAX = T.PLANET_MASS_MAX
_G: dict = {}


def _init(seed: int, curves: str) -> None:
    import VBMicrolensing
    v = VBMicrolensing.VBMicrolensing()
    v.RelTol = v.Tol = 1e-3
    _G.update(vbm=v, seed=seed, te=np.load(TE_POOL), curves=Path(curves))


def _row(t, m, e, **k) -> dict | None:
    lc = MLLightCurve(k["event_id"], t, np.asarray(m, float), np.asarray(e, float), np.full(len(t), "F146", dtype=object))
    c = runner._cut(lc)
    if c is None:
        return None
    return dict(**k, cut=c, shape=shape_features(lc.t, lc.mag, lc.mag_err, PSPLFit(**c["fit"]), c["second"]))


def _work(j) -> dict | None:
    if j[0] == "sim":
        _, kind, i = j
        d = VS.draw(kind, np.random.default_rng([_G["seed"], VS.KINDS.index(kind), i]), _G["te"], _G["vbm"])
        name = f"sim-{_G['seed']}-{kind}-{i}"
        return d and _row(d["t"], d["m"], d["e"], event_id=name, kind=kind, src="sim", group=f"sim-{kind}-{i}")
    x = j[1]
    z = np.load(_G["curves"] / f"{x['event_id']}.npz")
    kind = "planet" if x["cls"] == "planetary_anomaly" else ("free" if x["mass"] < PLANET_MASS_MAX else "single")
    return _row(z["t"], z["m"], z["e"], event_id=x["event_id"], kind=kind, src="ml", group=f"ml-{x['rgespit_event_id'] // 50}")


def _targets() -> list[dict]:
    m = pd.read_parquet(T.META, columns=["name", "Lens_Mass"]).rename(columns={"Lens_Mass": "mass"})
    m["event_id"] = ["ev-" + hashlib.sha1(n.encode()).hexdigest()[:16] for n in m.name]
    return pd.read_csv(TARGETS).merge(m[["event_id", "mass"]], on="event_id").to_dict("records")


def fetch(curves: Path) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    from astrai.microlens.data import rgespit as R
    fs = HfFileSystem()
    path = R._hf_path(R.REPO_ML, R.REVISION, R.OBS_FILE)
    md, _ = R._read_footer(fs, path)
    meta = pq.read_table(T.META, columns=R.META_COLUMNS).to_pandas()
    sel = meta[meta.event_id.isin(set(pd.read_csv(TARGETS).rgespit_event_id))].set_index("event_id", drop=False)
    ep = pq.read_table(T.META.parent / R.EPOCH_FILE, columns=["epoch_id", "bjd"]).to_pandas()
    bjd = np.full(int(ep.epoch_id.max()) + 1, np.nan)
    bjd[ep.epoch_id.to_numpy()] = ep.bjd.to_numpy()
    curves.mkdir(parents=True, exist_ok=True)

    def on(tbl, ids):
        o = tbl.to_pandas()
        o["bjd"] = bjd[o.epoch_id.to_numpy()]
        for lc in R.to_internal(o, sel.loc[ids].reset_index(drop=True))[0]:
            b = lc.band.astype(str) == "F146"
            np.savez(curves / f"{lc.event_id}.npz", t=lc.t[b], m=lc.mag[b].astype("f4"), e=lc.mag_err[b].astype("f4"))

    R._stream_fetch(fs, path, md, R.locate_row_groups(sel.event_id, *R._rg_stats(md, "event_id")), R.OBS_COLUMNS, "event_id", on,
                    workers=3, batch=4)


def main(argv=None) -> None:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--sim-train", action="store_true")
    ap.add_argument("--curves", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--limit", type=int, help="yalnız ilk N iş (deneme için)")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    if not a.sim_train and not a.curves:
        ap.error("--curves gerekir")
    if a.fetch:
        return fetch(a.curves)
    if not a.out or a.out.exists():
        sys.exit("--out yeni bir dosya olmalı")
    n = N_TRAIN if a.sim_train else N_TEST
    jobs = ([] if a.sim_train else [("ml", x) for x in _targets()]) + [("sim", k, i) for k, m in n.items() for i in range(m)]
    jobs = [jobs[i] for i in np.random.default_rng(0).permutation(len(jobs))][: a.limit]
    with open(a.out, "w", encoding="utf-8") as f, mp.get_context("spawn").Pool(
            a.workers, _init, (101 if a.sim_train else 909, str(a.curves or "."))) as p:
        for i, r in enumerate(p.imap_unordered(_work, jobs, chunksize=4), 1):
            if r:
                f.write(json.dumps(r) + "\n")
            if i % 200 == 0:
                print(i, len(jobs), flush=True)


if __name__ == "__main__":
    main()
