"""test12'nin pyAethra ayağı; ayrı ortamda çalışır (pip install pyAethra==0.3.0). Proje kodunu içe aktarmaz.

    python aethra_run.py EGRI_KLASORU cikti.jsonl [isci]

Varsayılan ayarlar, yalnız F146. Yarıda kalırsa sürer.
"""
import json
import multiprocessing as mp
import os
import sys
import tempfile
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
KEEP = ("label", "tE_fit", "u0_fit", "chi2_red_pspl", "t_star_fspl", "finite_source", "bump_snr", "periodic", "recurrent", "is_flare", "t0_fit")


def one(path: str) -> dict:
    import numpy as np
    import pandas as pd
    from pyAethra import run_pipeline_from_dataframe
    name = Path(path).stem
    try:
        z = np.load(path)
        d = pd.DataFrame({"name": name, "bjd": z["t"] + 2450000.0, "mag": z["m"].astype(float), "mag_err": z["e"].astype(float)})
        with tempfile.TemporaryDirectory() as w:
            r = run_pipeline_from_dataframe(d, {"time_col": "bjd", "mag_col": "mag", "err_col": "mag_err", "group_col": "name", "zero_point": 23.9,
                                                "progress": False, "alert_dir": w, "log_dir": w}).iloc[0]
        return {"name": name, **{k: r.get(k) for k in KEEP}}
    except Exception as x:  # noqa: BLE001 - hatalı olay sayılır, gizlenmez
        return {"name": name, "error": repr(x)[:300]}


if __name__ == "__main__":
    out = Path(sys.argv[2])
    done = {json.loads(x)["name"] for x in open(out, encoding="utf-8")} if out.exists() else set()
    todo = sorted(str(p) for p in Path(sys.argv[1]).glob("*.npz") if p.stem not in done)
    with mp.get_context("spawn").Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 2) as p, open(out, "a", encoding="utf-8") as f:
        for i, r in enumerate(p.imap_unordered(one, todo, chunksize=4), 1):
            f.write(json.dumps(r, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")
            f.flush()
            if i % 200 == 0:
                print(i, len(todo), flush=True)
