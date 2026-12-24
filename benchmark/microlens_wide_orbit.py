"""Dev gezegensel olaylarında PSPL fit zirvesinin kime ait olduğu, gerçek ayrıklık s'ye göre (yalnız dev).

    python -X utf8 -m benchmark.microlens_wide_orbit [--rows <v2 satırları>] [--meta <RGES-PIT meta parquet>]

"Uzak": fit zirvesi gerçek ana mercek zirvesinden 1 tE'den uzak. Simülasyon gerçeği yalnız fit ve statüden sonra,
kırılım için okunur. Test satırları JSON çözülmeden atılır. Bağlam: docs/arastirma/2026-12-24-genis-yorunge-literatur.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from astrai.microlens import vetting
from astrai.microlens.bench.evaluate import build_frame, train_model
from astrai.microlens.data.rgespit import META_FILE, event_id_for
from benchmark.microlens_dev_explore import offset_mask

ROWS = Path("benchmark/microlens_results/microlens_v2.jsonl")
META = Path("data/microlens/cache/raw/a338d5ba") / META_FILE
TARGETS = Path("benchmark/microlens_targets_v2.csv")
BINS = [("s < 0.7", 0, 0.7), ("0.7-1.4", 0.7, 1.4), ("1.4-2.5", 1.4, 2.5), ("2.5-5", 2.5, 5), ("s >= 5", 5, np.inf),
        ("s >= 2.5", 2.5, np.inf), ("hepsi", 0, np.inf)]


def load_non_test(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if '"split": "test"' not in line[:140]:
                rows.append(json.loads(line))
    if any(r["split"] == "test" for r in rows):
        raise ValueError("test satırı okundu; satır biçimi değişmiş")
    return rows


def rate(hit, weight=None, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Oran ve %95 bootstrap aralığı; weight verilirse ağırlıklı."""
    v = np.asarray(hit, float)
    w = np.ones(len(v)) if weight is None else np.asarray(weight, float)
    idx = np.random.default_rng(seed).integers(0, len(v), (n_boot, len(v)))
    boot = (v[idx] * w[idx]).sum(1) / w[idx].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float((v * w).sum() / w.sum()), float(lo), float(hi)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, default=ROWS)
    ap.add_argument("--meta", type=Path, default=META)
    a = ap.parse_args(argv)
    rows = load_non_test(a.rows)
    model = train_model(rows, seed=0)
    dev = [r for r in rows if r["split"] == "dev" and r.get("error") is None and (r.get("cuts") or {}).get("full")]
    df = build_frame(dev, model)
    df = df[df.truth_cls == "planetary_anomaly"]
    t = pd.read_csv(TARGETS)
    t = t.loc[t.split == "dev", ["event_id", "t0", "tE"]].rename(columns={"t0": "t0_true", "tE": "tE_true"})
    meta = pd.read_parquet(a.meta, columns=["name", "Planet_s", "final_weight"])
    meta["event_id"] = [event_id_for(str(n)) for n in meta.name]
    df = df.merge(t, on="event_id", validate="1:1").merge(meta, on="event_id", how="left", validate="1:1")
    far = offset_mask(df.t0_fit, df.t0_true, df.tE_true)
    print(f"dev gezegensel olay: {len(df)}\n")
    print("| s | olay | uzak | uzak (final_weight ağırlıklı) | ANOMALİ ADAYI | KISA OLAY ADAYI |\n|---|---|---|---|---|---|")
    for name, lo, hi in BINS:
        k = ((df.Planet_s >= lo) & (df.Planet_s < hi)).to_numpy()
        plain, wt = rate(far[k]), rate(far[k], df.final_weight[k])
        st = df.status_full[k]
        print(f"| {name} | {k.sum()} | {plain[0]:.3f} [{plain[1]:.3f}, {plain[2]:.3f}] | {wt[0]:.3f} [{wt[1]:.3f}, "
              f"{wt[2]:.3f}] | {(st == vetting.MLStatus.ANOMALY.tr).mean():.3f} | "
              f"{(st == vetting.MLStatus.SHORT_EVENT.tr).mean():.3f} |")


if __name__ == "__main__":
    main()
