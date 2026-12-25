"""Geniş yörünge katmanının bağımsız denetimi: kendi benzetimimiz, RMDC26 simülasyonunun gözlem takvimi, sentetik gürültü.

    python -X utf8 -m benchmark.wide_independent_sim --n 500 --start 1000 --workers 6

Eğitim verisinden farklı üretici kullanır; model benzetimin izini ezberlediyse burada bozulur. Geniş gezegen iki ayrı
merceğin toplamıdır (s ≫ 1 yaklaşımı, kostik ve sonlu kaynak yok): gerçekten kolay bir durumdur. Parametreler meta
tablosundan gelir; v2 ve test3 hedefleri dışarıda bırakılır.
"""
from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from astrai.microlens import classify
from astrai.microlens.features import FEATURE_VERSION
from astrai.microlens.fit import _magnification
from astrai.microlens.schema import MLLightCurve
from astrai.wide import triage as T

KINDS = ("geniş gezegen", "çift kaynak")
N_POINTS = 46488  # olay başına F146 gözlemi
_IN: dict = {}


def inputs() -> dict:
    ep = np.sort(pq.read_table(T.META.parent / "RMDC26_ML_Data_epoch.parquet", columns=["bjd"])["bjd"].to_numpy())
    u = np.unique(np.round(ep - 2450000.0, 5))
    t = u[np.r_[True, np.diff(u) * 1440 > 1]]
    m = pq.read_table(T.META, columns=["name", "sim_label", "tE_helio", "Planet_q", "Planet_s", "rho", "Lens_Mass",
                                       "final_weight", "ObsGroup_0_chi2"]).to_pandas()
    m["id"] = ["ev-" + hashlib.sha1(n.encode()).hexdigest()[:16] for n in m.name]
    used = {e for f in ("microlens_targets_test3.csv", "microlens_targets_v2.csv")
            for e in pd.read_csv(T.REPO / "benchmark" / f).event_id}
    m = m[~m.id.isin(used)]
    p = m[(m.sim_label == "RMDC26_1S2L_ML") & (m.Planet_s >= 2.5) & (m.ObsGroup_0_chi2 > 160)
          & (m.rho / np.sqrt(m.Planet_q) < 0.3)]
    s = m[(m.sim_label == "RMDC26_1S1L_ML") & (m.Lens_Mass > T.PLANET_MASS_MAX)]
    w = (s.final_weight / s.final_weight.sum()).to_numpy()
    return {"t": np.sort(np.random.default_rng(4).choice(t, N_POINTS, replace=False)),
            "planet": p[["tE_helio", "Planet_q", "Planet_s"]].to_numpy(),
            "tE": np.random.default_rng(3).choice(s.tE_helio.to_numpy(), 20000, p=w)}


def _init(d: dict) -> None:
    _IN.update(d)


def _event(a) -> dict | None:
    from astrai.microlens.bench import runner
    kind, i = a
    rg, t = np.random.default_rng([77, kind, i]), _IN["t"]
    bump = lambda t0, u0, tE: _magnification(t, t0, u0, tE) - 1.0  # noqa: E731
    for _ in range(400):
        noise, frac, t1 = 0.92 * 10 ** rg.uniform(-2, -1), 1 - rg.uniform(0, 0.99), rg.uniform(t[0], t[-1])
        side = rg.choice([-1, 1])
        if kind == 0:
            tE, q, s = _IN["planet"][rg.integers(len(_IN["planet"]))]
            u, up, d = rg.uniform(-1.5, 1.5), rg.uniform(-1, 1), s - 1 / s
            along = np.sqrt(max(d * d - (u - up * np.sqrt(q)) ** 2, 0.0))
            x1, x2 = bump(t1 + side * along * tE, max(abs(u), 1e-3), tE), bump(t1, max(abs(up), 1e-3), np.sqrt(q) * tE)
            weak, limit = x2, 160.0
        else:
            tE, r, xi = rg.choice(_IN["tE"]), 10 ** rg.uniform(-2, 0), 10 ** rg.uniform(0, np.log10(30))
            u1, u2 = rg.uniform(-1, 1, 2)
            along = np.sqrt(max(xi * xi - (u1 - u2) ** 2, 0.0))
            x1 = bump(t1, max(abs(u1), 1e-3), tE) / (1 + r)
            x2 = bump(t1 + side * along * tE, max(abs(u2), 1e-3), tE) * r / (1 + r)
            weak, limit = min(x1, x2, key=lambda x: float(x @ x)), 50.0
        f0 = 1 + frac * (x1 + x2)
        sig = noise * np.sqrt(f0)
        if float(np.sum((frac * weak / sig) ** 2)) >= limit:
            break
    else:
        return None
    f = f0 + rg.normal(0, 1, len(t)) * sig
    ok = f > 0
    lc = MLLightCurve("sim", t[ok], 23.9 - 2.5 * np.log10(f[ok]), 1.0857 * sig[ok] / f[ok],
                      np.full(int(ok.sum()), "F146", dtype=object))
    return {"event_id": f"sim-{kind}-{i}", "split": "sim", "truth_cls": "single_lens", "group": f"{kind}-{i}",
            "error": None, "feat_version": FEATURE_VERSION, "cuts": {"full": runner._cut(lc)}, "sim_kind": kind}


def main(argv=None) -> None:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=500, help="tür başına olay")
    ap.add_argument("--start", type=int, default=0, help="ilk tohum")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    d = inputs()
    jobs = [(k, a.start + i) for i in range(a.n) for k in (0, 1)]
    with mp.get_context("spawn").Pool(a.workers, _init, (d,)) as p:
        rows = [r for r in p.imap_unordered(_event, jobs, chunksize=4) if r]
    x = T._table(rows, classify.load())
    tiers = np.array(T.predict(joblib.load(T.MODEL), x)[1])
    kind = np.array([r["sim_kind"] for r in rows])
    for k, name in enumerate(KINDS):
        q = kind == k
        c = T.group_ci(np.isin(tiers[q], T.CANDIDATES), x.event_id.to_numpy()[q])
        print(f"{name}: {q.sum()} olay; eski ANOMALİ ADAYI {(x.status_full[q] == 'ANOMALİ ADAYI').mean():.3f}; "
              f"aday {c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}]; çift kaynak şüphesi {(tiers[q] == T.SOURCE).mean():.3f}")


if __name__ == "__main__":
    main()
