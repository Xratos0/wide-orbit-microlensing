"""İkinci olay kuralının geliştirme ölçümü: kayıtlı tablodan yeniden hesaplanır (saniyeler sürer).

    python -X utf8 -m benchmark.microlens_second_dev

Tablo (second_event_dev.csv) test olmayan yerel olaylardan üretildi: `dev` (v2 dev bölümü), `extra` (v2 tablosunda
olmayan, hiçbir tabloda test olmayan olaylar), `train` (yalnız yanlış alarm için; eski statüleri modelin eğitim
verisidir). status_before: iki olay kuralı olmadan verilen statü. host_dchi2_truth: ilk fitin gerçek ana mercek
zirvesinden 1 tE'den uzak olduğu olaylarda, ana merceğin gerçek parametreleriyle elde edilebilen Δχ².
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from astrai.microlens.vetting import (EVENT_DCHI2, MIN_EVENT_POINTS, SECOND_MAX_MASS_RATIO, SECOND_MIN_DCHI2_VS_SOURCE,
                                      MLStatus)

TABLE = Path("benchmark/microlens_results/second_event_dev.csv")


def rule(f: pd.DataFrame, vs_source: bool = True) -> np.ndarray:
    """vetting._second_check ile aynı koşul (testte karşılaştırılır), tablo sütunlarında. vs_source=False: çift kaynak
    karşılaştırması olmadan (ilk sürüm)."""
    ratio = (np.minimum(f.tE_1, f.tE_2) / np.maximum(f.tE_1, f.tE_2)) ** 2
    n_short = np.where(f.tE_1 < f.tE_2, f.n_event_points_1, f.peak_points_2)
    open_gate = ~f.status_before.isin([MLStatus.NO_EVENT.tr, MLStatus.VARIABLE.tr])
    return (open_gate & (f.dchi2_2 >= EVENT_DCHI2) & (ratio < SECOND_MAX_MASS_RATIO)
            & (n_short >= MIN_EVENT_POINTS)
            & (~pd.Series(vs_source, f.index) | (f.planet_vs_source >= SECOND_MIN_DCHI2_VS_SOURCE))).to_numpy()


def gain(before, after, seed: int = 0, n_boot: int = 4000) -> tuple[float, float, float, float, float]:
    """(önce, sonra, fark, fark alt, fark üst); olay düzeyinde eşli %95 bootstrap."""
    b, a = np.asarray(before, float), np.asarray(after, float)
    i = np.random.default_rng(seed).integers(0, len(b), (n_boot, len(b)))
    lo, hi = np.percentile((a - b)[i].mean(1), [2.5, 97.5])
    return float(b.mean()), float(a.mean()), float((a - b).mean()), float(lo), float(hi)


def main() -> None:
    f = pd.read_csv(TABLE)
    hit = rule(f)
    before = (f.status_before == MLStatus.ANOMALY.tr).to_numpy()
    planet = ((f.truth_cls == "planetary_anomaly") & (f.set != "train")).to_numpy()
    print("| küme | olay | önce | sonra | fark [%95] |\n|---|---|---|---|---|")
    for name, k in (("gezegensel, hepsi", planet), ("s >= 2.5", planet & (f.s_true >= 2.5).to_numpy()),
                    ("s < 2.5", planet & (f.s_true < 2.5).to_numpy())):
        b, a, d, lo, hi = gain(before[k], (before | hit)[k])
        print(f"| {name} | {k.sum()} | {b:.3f} | {a:.3f} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    w = f.final_weight[planet]
    print(f"final_weight ile ağırlıklı yakalama: {np.average(before[planet], weights=w):.3f} -> "
          f"{np.average((before | hit)[planet], weights=w):.3f}")
    for cls in ("single_lens", "variable_or_artifact"):
        k = (f.truth_cls == cls).to_numpy()
        print(f"{cls}: kuralın işaretlediği {hit[k].sum()}/{k.sum()}, bunların yenisi {(hit & ~before)[k].sum()}")
    far = f.host_dchi2_truth.notna()
    visible = f.host_dchi2_truth >= EVENT_DCHI2
    print(f"fit zirvesi ana yıldızdan uzak {far.sum()} olay: ana yıldızın izi ölçülebilir (Δχ² ≥ {EVENT_DCHI2:g}) "
          f"{visible.sum()} ({visible.sum() / far.sum():.3f}); arama bunların {(f.dchi2_2[visible] >= EVENT_DCHI2).sum()}'inde "
          f"ikinci olay buldu, kural {hit[visible.to_numpy()].sum()}'ini işaretledi")


if __name__ == "__main__":
    main()
