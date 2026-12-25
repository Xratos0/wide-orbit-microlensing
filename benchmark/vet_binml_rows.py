"""Eleme basamağının bağımsız üreticiyle sınanması: satır üretimi (model çıktısı yok).

    git clone https://github.com/kunalb541/BinML KLASOR   (commit 10b2446; MIT lisansı)
    python -X utf8 -m benchmark.vet_binml_rows --binml KLASOR --out binml.jsonl

Mercek parametreleri, ışık eğrisi şekilleri, karışma (blending), gürültü ve gözlem araları BinML'in değiştirilmemiş
işlevlerinden gelir (Bhatia, arXiv:2612.04300). Eklenenler: altı Roman sezonu, s > 5 gezegen bölgesi, çift kaynak. Değişen
ayarlar: taban kadiri en çok 24,5; S/N ≥ 3 nokta kesimi kapalı; yalnız F146, karışma renksiz. Tam liste:
docs/arastirma/2026-12-25-bagimsiz-uretici-plani.md. VBBinaryLensing gerekir.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmark.vet_rows import _row
from benchmark.vet_sim import SEASONS

SEED = 4242
N = {"bstar": 1500, "planet_wide": 500, "planet_vwide": 250, "planet_close": 300, "single": 1000, "eruptive": 800,
     "flare": 300, "lpv": 300, "bsource": 400}
KINDS = tuple(N)
M_BASE = (17.5, 24.5)  # BinML 26,5'e kadar çeker; en sönük kaynaklar bu testin dışında
_B: dict = {}


def _init(path: str) -> None:
    sys.path.insert(0, path)
    from pipeline.assemble import _pspl_refit_dchi2
    from pipeline.generators import GENERATORS, _espl
    from pipeline.photometry import BulgeExtinction, blend_fraction_in_band, photometric_sigma
    from pipeline.priors import DEFAULT_PRIORS
    from pipeline.v2 import generators_v2 as g2
    v = _espl()
    side = 1.0 if v.BinaryMag2(3.0, 1e-3, 3 - 1 / 3, 0.0, 1e-3) > v.BinaryMag2(3.0, 1e-3, -3 + 1 / 3, 0.0, 1e-3) else -1.0
    _B.update(g2=g2, gen=GENERATORS, pri=DEFAULT_PRIORS, refit=_pspl_refit_dchi2, ext=BulgeExtinction(),
              blend=blend_fraction_in_band, sigma=photometric_sigma, rules=g2.DetectabilityRuleV2(), side=side)


def _lens(rg, kind: str) -> dict | None:
    p = _B["gen"]["NonPSPL"].sample(rg, 72.0)
    lo, hi = (0.03, 1.0) if kind == "bstar" else (1e-6, 0.03)
    p["q"] = _B["pri"].sample_q(rg, lo, hi)
    if kind != "bstar":
        a, b = {"planet_wide": (2.5, 5.0), "planet_vwide": (5.0, 15.0), "planet_close": (0.2, 2.5)}[kind]
        p["s"] = float(10 ** rg.uniform(math.log10(a), math.log10(b)))
        if kind != "planet_close":  # kaynağın gezegene uzak geçtiği çekilişleri pahalı hesaptan önce atla
            x = _B["side"] * (p["s"] - 1 / p["s"])
            if abs(p["u0"] + x * math.sin(p["alpha"])) > 6 * math.sqrt(p["q"]) + 3 * p["rho"]:
                return None
    return p


def _delta(kind: str, rg, t: np.ndarray, first: float) -> tuple[np.ndarray, dict] | None:
    """t: olay sezonunun başına göre gün; first: ilk sezonun başı."""
    g2 = _B["g2"]
    if kind == "bstar" or kind.startswith("planet"):
        p = _lens(rg, kind)
        if p is None:
            return None
        pad = min(0.5 * p["tE"], 36.0)
        p["t0"] = float(rg.uniform(-pad, 72.0 + pad))
        k = np.abs(t - p["t0"]) < (p["s"] + 15) * p["tE"]
        d = np.zeros(len(t))
        d[k] = _B["gen"]["NonPSPL"].delta(t[k], p, "F146")
        p.pop("_delta_cache", None)
        return d, p
    if kind == "bsource":
        tE, u1, u2, r = _B["pri"].sample_tE(rg), rg.uniform(0, 1.5), rg.uniform(0, 1.5), 10 ** rg.uniform(-3, 0)
        rho, sep, t0 = _B["pri"].sample_rho(rg), 10 ** rg.uniform(-1, 1.2) * rg.choice([-1, 1]), rg.uniform(0, 72)
        a = [g2._espl_magnification(t, t0 + x * tE, tE, max(u, 1e-4), y) - 1 for x, u, y in ((0, u1, rho), (sep, u2, rho * r ** 0.3))]
        return (a[0] + r * a[1]) / (1 + r), dict(t0=t0, tE=tE, u0=u1, u02=u2, ratio=r, sep=sep, rho=rho)
    if kind in ("eruptive", "lpv"):
        g = _B["gen"][{"eruptive": "Eruptive", "lpv": "LongPeriodVar"}[kind]]
        p = g.sample(rg, 72.0)
        shift = first if p["kind"] == "DN" else 0.0  # tekrarlayan patlamalar ilk sezondan başlasın
        d = g.delta(t - shift, p, "F146")
        return d, {k: v for k, v in p.items() if isinstance(v, (int, float, str))}
    out, p, _ = g2._eval_class_delta({"single": "PSPL", "flare": "StellarFlare"}[kind], {"F146": t}, rg, 72.0,
                                     teff_k=g2._sample_teff_for_class("StellarFlare", rg))
    return out["F146"], p


def draw(kind: str, i: int) -> dict | None:
    g2, rules = _B["g2"], _B["rules"]
    rg = np.random.default_rng([SEED, KINDS.index(kind), i])
    ref = g2.ROMAN_BANDS_V22["F146"]
    for tries in range(1, 4001):
        j = int(rg.integers(len(SEASONS)))
        seas = [g2._audited_band_grid(rg, g2.SurveyConfigV2())["F146"] + s - SEASONS[j] for s in SEASONS]
        t = np.concatenate(seas)
        res = _delta(kind, rg, t, SEASONS[0] - SEASONS[j])
        if res is None:
            continue
        d, p = res
        band = replace(ref, background_e2=ref.background_e2 * 10 ** rg.uniform(math.log10(0.5), 1.0))
        fs = g2._sample_shared_blending(rg)
        fs = _B["blend"](fs, band, ref, 0.0, _B["ext"], 0.0)
        base = float(rg.uniform(*M_BASE))
        m = base - 2.5 * np.log10(np.maximum(1 + fs * d, 1e-6))
        sg = _B["sigma"](band, m)
        z2 = ((m - base) / sg) ** 2
        limit = rules.dchi2_impulsive if kind == "flare" or p.get("tE", 9) < 1.5 else rules.dchi2_event_std
        if z2.sum() < limit or np.abs(m - base).max() < rules.min_amp_std:
            continue
        info = {"dchi2": float(z2.sum()), "tries": tries, "base": base, "fs": fs, **p}
        if kind == "bstar" or kind.startswith("planet") or kind == "bsource":
            sid = np.repeat(np.arange(6), [len(x) for x in seas])
            k = np.isin(sid, [x for x in range(6) if z2[sid == x].sum() > 25])
            a, amp = _B["refit"](t[k], m[k], sg[k], base, fs, p, multistart=True)
            info.update(anom=float(a), anom_amp=float(amp), anomalous=bool(a >= rules.dchi2_anomaly and amp >= rules.min_amp_anomaly))
            if kind.startswith("planet") and not info["anomalous"]:
                continue
        ok, mo, me = g2._observe_v2(band, m, rg, 0.0)  # zorlanmış fotometri: yalnız pozitif akı koşulu
        ok &= np.isfinite(mo) & np.isfinite(me)
        return {"t": 11450.0 + SEASONS[j] + t[ok], "m": mo[ok], "e": me[ok], "info": info}
    return None


def _work(j) -> dict:
    kind, i = j
    name = f"binml-{kind}-{i}"
    try:
        d = draw(kind, i)
        if d is None:
            return {"event_id": name, "kind": kind, "error": "çekiliş bulunamadı"}
        r = _row(d["t"], d["m"], d["e"], event_id=name, kind=kind, src="binml", group=name)
        return {**r, "info": d["info"]} if r else {"event_id": name, "kind": kind, "error": "eğri çok kısa"}
    except Exception as e:  # noqa: BLE001 - hatalı olay sayılır, gizlenmez
        return {"event_id": name, "kind": kind, "error": f"{type(e).__name__}: {e}"}


def main(argv=None) -> None:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binml", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed-offset", type=int, default=0, help="deneme için olay numarası kayması (asıl test 0)")
    ap.add_argument("--per-kind", type=int, help="sınıf başına olay (deneme için)")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    if a.out.exists():
        sys.exit("--out yeni bir dosya olmalı")
    jobs = [(k, a.seed_offset + i) for k, n in N.items() for i in range(a.per_kind or n)]
    jobs = [jobs[i] for i in np.random.default_rng(0).permutation(len(jobs))]
    with open(a.out, "w", encoding="utf-8") as f, mp.get_context("spawn").Pool(a.workers, _init, (a.binml,)) as p:
        for i, r in enumerate(p.imap_unordered(_work, jobs, chunksize=2), 1):
            f.write(json.dumps(r) + "\n")
            if i % 200 == 0:
                f.flush()
                print(i, len(jobs), flush=True)


if __name__ == "__main__":
    main()
