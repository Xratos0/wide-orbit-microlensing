"""Kaynağı çift yıldız olan olayların satırları. Model çıktısı yok.

    python -X utf8 -m benchmark.pair_rows --jobs DOSYA.csv --curves KLASOR [KLASOR ...] --out DOSYA.jsonl

İş türleri (`jobs.kind`): `planet`, `free`, `single` gerçek RGES-PIT eğrisi olduğu gibi. `twin` gerçek tek mercek eğrisi + ikinci kaynak
(gezegensiz ikiz). `pair` gerçek tek kaynaklı gezegen eğrisi + ikinci kaynak. İkisine aynı işlem uygulanır ki model ekleme işleminin izini
değil gezegeni öğrensin.

İkinci kaynak: akı oranı ve θ_E cinsinden ayrım, RGES-PIT kataloğundaki çift kaynaklı bir olaydan birlikte alınır; ayrımın yönü rastgeledir.
Akı karışımdan (blend) gelir, taban değişmez: fs1 (1 + r) ≤ 1. İkinci kaynak nokta kaynaktır, yıldızı gören tek mercekle büyütülür; gezegenin
ona etkisi, paralaksı ve kaynakların yörünge hareketi yoktur. Eklenen foton gürültüsü akının köküyle büyür.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from astrai.wide import triage as T
from astrai.wide.flare_fit import flare_features
from astrai.wide.strong import longest_run
from benchmark.vet_rows import _row

SEED = 1010
_C: dict = {}


def catalog() -> pd.DataFrame:
    m = pq.read_table(T.META, columns=["name", "t0lens1", "tE_helio", "u0lens1", "fs_F146", "fs2_F146", "Source2_s", "Source_Is_Binary"]).to_pandas()
    m.index = ["ev-" + hashlib.sha1(str(n).encode()).hexdigest()[:16] for n in m.name]
    return m


def _mag(t, t0, u0, tE):
    u2 = u0 * u0 + ((t - t0) / tE) ** 2
    return (u2 + 2) / np.sqrt(u2 * (u2 + 4))


def add_source(rg, t, m, e, p, pool, min_dchi2: float) -> tuple[np.ndarray, np.ndarray, dict] | None:
    """Eğriye ikinci kaynağı ekler. min_dchi2: eklenen sinyalin gürültüsüz en küçük Δχ²'si (0: doğal dağılım)."""
    f = 10 ** (-0.4 * (m - np.median(m)))
    sig = f * e * 0.921034
    for _ in range(300):
        r, xi = pool[int(rg.integers(len(pool)))]
        if p.fs_F146 * (1 + r) > 1:
            continue
        a = rg.uniform(0, 2 * math.pi)
        t2, u2 = p.t0lens1 - 2_450_000 + xi * math.cos(a) * p.tE_helio, p.u0lens1 + xi * math.sin(a)
        d = r * p.fs_F146 * (_mag(t, t2, max(abs(u2), 1e-3), p.tE_helio) - 1)
        new_sig = sig * np.sqrt(np.maximum((np.maximum(f, 1e-6) + d) / np.maximum(f, 1e-6), 1.0))
        x2 = float(((d / new_sig) ** 2).sum())
        if x2 < min_dchi2:
            continue
        n = f + d + rg.normal(0, 1, len(t)) * np.sqrt(np.maximum(new_sig ** 2 - sig ** 2, 0))
        n = np.maximum(n, 1e-6)
        return m - 2.5 * np.log10(n / np.maximum(f, 1e-6)), new_sig / (n * 0.921034), {"ratio": float(r), "xi": float(xi), "u02": float(u2), "dchi2_2": x2}
    return None


def _init(curves: list[str]) -> None:
    c = catalog()
    b = c[c.Source_Is_Binary > 0]
    _C.update(curves=[Path(x) for x in curves], cat=c, pool=np.c_[b.fs2_F146 / b.fs_F146, b.Source2_s])


def _work(x: dict) -> dict:
    name = x["event_id"] if x["kind"] not in ("twin", "pair") else f"{x['kind']}-{x['event_id']}"
    kind = x["kind"]
    try:
        z = np.load(next(c / f"{x['event_id']}.npz" for c in _C["curves"] if (c / f"{x['event_id']}.npz").exists()))
        t, m, e, info = z["t"], z["m"].astype(float), z["e"].astype(float), {k: x[k] for k in ("q", "s", "tE") if x[k] == x[k]}
        if kind in ("twin", "pair"):
            rg = np.random.default_rng([SEED, int(hashlib.sha1(name.encode()).hexdigest()[:8], 16)])
            res = add_source(rg, t, m, e, _C["cat"].loc[x["event_id"]], _C["pool"], float(x["min_dchi2"]))
            if res is None:
                return {"event_id": name, "kind": kind, "error": "ikinci kaynak bulunamadı"}
            m, e, more = res
            info.update(more)
        r = _row(t, m, e, event_id=name, kind=kind, src="ml", group=f"ml-{x['rgespit_event_id'] // 50}")
        if r is None:
            return {"event_id": name, "kind": kind, "error": "kısa"}
        return {**r, "info": info, "flare": flare_features(t, m, e), "run": longest_run(t, m, e)}
    except Exception as ex:  # noqa: BLE001 - hatalı olay sayılır, gizlenmez
        return {"event_id": name, "kind": kind, "error": f"{type(ex).__name__}: {ex}"}


def main(argv=None) -> None:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--curves", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    done = {json.loads(x)["event_id"] for x in open(a.out, encoding="utf-8")} if a.out.exists() else set()
    jobs = pd.read_csv(a.jobs).to_dict("records")
    total = len(jobs)
    jobs = [x for x in jobs if (x["event_id"] if x["kind"] not in ("twin", "pair") else f"{x['kind']}-{x['event_id']}") not in done]
    with open(a.out, "a", encoding="utf-8") as f, mp.get_context("spawn").Pool(a.workers, _init, (a.curves,)) as p:
        for i, r in enumerate(p.imap_unordered(_work, jobs, chunksize=2), 1):
            f.write(json.dumps(r) + "\n")
            if i % 200 == 0:
                f.flush()
                print(i + len(done), total, flush=True)


if __name__ == "__main__":
    main()
