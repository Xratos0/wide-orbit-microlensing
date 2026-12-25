"""Kısa sinyal şartı: GEZEGEN SİNYALİ ADAYI ancak yayımlanmış serbest gezegen tespit ölçütünü sağlarsa listede kalır.

    python -X utf8 -m astrai.wide.strong --parquet DOSYA --event OLAY        # bütün zincir

Ölçüt (Johnson vd. 2020, arXiv:2006.10760): düz modele göre Δχ² ≥ 300 ve art arda en az 6 nokta 3σ üstünde. Model eğitilmez, eşikler
yayından gelir. Sağlamayanlar ZAYIF KISA SİNYAL olur; silinmez, ayrı listede durur. BAĞLI GEZEGEN ADAYI ve öbür etiketlere dokunulmaz.
Zincir: `triage` -> `vet` -> `heavy` -> `flare` -> bu şart.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from astrai.wide import triage as T

WEAK = "ZAYIF KISA SİNYAL"
MIN_DCHI2, MIN_RUN, SIGMA = 300.0, 6, 3.0
MAX_GAP = 0.5  # gün; daha uzun boşluk art ardalığı bozar


def longest_run(t, mag, err) -> int:
    """Taban (ortanca) üstünde art arda SIGMA'yı aşan en uzun nokta dizisi."""
    o = np.argsort(np.asarray(t, float))
    t, mag, err = (np.asarray(x, float)[o] for x in (t, mag, err))
    if not len(t):
        return 0
    f = 10.0 ** (-0.4 * (mag - np.median(mag)))
    hit = (f - 1.0) / np.maximum(f * err * 0.921034, 1e-9) > SIGMA
    gap = np.r_[True, np.diff(t) > MAX_GAP]
    best = run = 0
    for h, g in zip(hit, gap):
        run = (1 if g else run + 1) if h else 0
        best = max(best, run)
    return int(best)


def apply(tiers, dchi2, run) -> np.ndarray:
    t = np.asarray(tiers, dtype=object).copy()
    ok = (np.asarray(dchi2, float) >= MIN_DCHI2) & (np.asarray(run) >= MIN_RUN)
    t[(t == T.SIGNAL) & ~ok] = WEAK
    return t


def analyze(parquet: Path, event: str) -> dict:
    from astrai.microlens import cli
    from astrai.microlens.fit import _band_mask, fit_pspl
    from astrai.wide import flare
    r = flare.analyze(parquet, event)
    lc = cli.load_curve(parquet, event)
    m = _band_mask(lc, None)
    run, d = longest_run(lc.t[m], lc.mag[m], lc.mag_err[m]), float(fit_pspl(lc).delta_chi2)
    return {**r, "dorduncu_basamak": r["aday"], "aday": str(apply([r["aday"]], [d], [run])[0]), "ardisik_nokta": run, "delta_chi2": round(d, 1)}


def main(argv=None) -> int:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", type=Path, required=True)
    ap.add_argument("--event", required=True)
    a = ap.parse_args(argv)
    print(json.dumps(analyze(a.parquet, a.event), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
