"""test9 (uçtan uca test) RGES-PIT eğrilerini indirir: benchmark/microlens_targets_end.csv.

    python -X utf8 -m benchmark.end_fetch --curves KLASOR

Liste, önceki hiçbir listede ve eğitimde bulunmayan, eğitimle ortak kimlik bloğu olmayan ve ObsGroup_0_chi2 > 160 olan olaylardan seçildi.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from astrai.microlens.data import rgespit as R
from astrai.wide import triage as T

TARGETS = T.REPO / "benchmark" / "microlens_targets_end.csv"


def main(argv=None) -> None:
    from huggingface_hub import HfFileSystem
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--curves", type=Path, required=True)
    a = ap.parse_args(argv)
    a.curves.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(TARGETS)
    t = t[[not (a.curves / f"{e}.npz").exists() for e in t.event_id]]
    if t.empty:
        return print("hepsi var")
    fs = HfFileSystem()
    path = R._hf_path(R.REPO_ML, R.REVISION, R.OBS_FILE)
    md, _ = R._read_footer(fs, path)
    meta = pq.read_table(T.META, columns=R.META_COLUMNS).to_pandas()
    sel = meta[meta.event_id.isin(set(t.rgespit_event_id))].set_index("event_id", drop=False)
    ep = pq.read_table(T.META.parent / R.EPOCH_FILE, columns=["epoch_id", "bjd"]).to_pandas()
    bjd = np.full(int(ep.epoch_id.max()) + 1, np.nan)
    bjd[ep.epoch_id.to_numpy()] = ep.bjd.to_numpy()
    n = [0]

    def on(tbl, ids):
        o = tbl.to_pandas()
        o["bjd"] = bjd[o.epoch_id.to_numpy()]
        for lc in R.to_internal(o, sel.loc[ids].reset_index(drop=True))[0]:
            b = lc.band.astype(str) == "F146"
            np.savez(a.curves / f"{lc.event_id}.npz", t=lc.t[b], m=lc.mag[b].astype("f4"), e=lc.mag_err[b].astype("f4"))
            n[0] += 1
        print(n[0], len(sel), flush=True)

    R._stream_fetch(fs, path, md, R.locate_row_groups(sel.event_id, *R._rg_stats(md, "event_id")), R.OBS_COLUMNS, "event_id", on, workers=3, batch=4)


if __name__ == "__main__":
    main()
