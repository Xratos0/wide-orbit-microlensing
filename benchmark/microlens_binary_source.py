"""İkinci olay kuralının çift kaynak (1L2S) yanlış alarmı: tek mercek + iki kaynak yıldız enjeksiyonu. Test olayı okunmaz.

    python -X utf8 -m benchmark.microlens_binary_source --n 600 --out <satırlar.jsonl> [--part 0 --parts 2]
    python -X utf8 -m benchmark.microlens_binary_source --summary benchmark/microlens_results/binary_source_dev.jsonl

Zemin: v2 tablosunun train/dev tek mercek olayları; yayımlanan fit eğriden çıkarılır, gerçek kadans ve gürültü kalır.
Sinyal: aynı merceğin iki kaynağı büyütmesi, F = zemin + fs1·(A(u1) − 1) + fs2·(A(u2) − 1); tE ortaktır (kaynak yörünge
hareketi yok). Dağılımlar (gözlemden değil, taramak için seçildi): tE, meta tablosundaki tek merceklerden final_weight ile;
u1, u2 ~ U(−1, 1); iki kaynağın θ_E cinsinden uzaklığı 1-30 arası, fs2/fs1 0,01-1 arası log-düzgün; fs1 + fs2 zemin olayının fs'i.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from astrai.microlens.bench import runner
from astrai.microlens.bench.evaluate import build_frame, train_model
from astrai.microlens.data.rgespit import META_FILE, iter_cached
from astrai.microlens.features import FEATURE_VERSION
from astrai.microlens.fit import MAG_ZP, PSPLFit, _magnification
from astrai.microlens.schema import MLLightCurve
from astrai.microlens.vetting import EVENT_DCHI2, MLStatus
from benchmark.microlens_wide_orbit import ROWS, load_non_test

CACHE = Path("data/microlens/cache/subset_a338d5ba_1500_0.parquet")
META = Path("data/microlens/cache/raw/a338d5ba") / META_FILE
EARLIER = (Path("benchmark/microlens_targets.csv"), Path("benchmark/microlens_targets_v2.csv"))
SEED = 20261225


def draw(rng, tE_pool, weight, t_span) -> dict:
    tE = float(rng.choice(tE_pool, p=weight))
    xi = 10.0 ** rng.uniform(0.0, np.log10(30.0))
    u1, u2 = rng.uniform(-1, 1, 2)
    along = np.sqrt(max(xi**2 - (u2 - u1) ** 2, 0.0))
    t1 = rng.uniform(*t_span)
    return {"tE": tE, "xi": xi, "u1": float(u1), "u2": float(u2), "t1": float(t1),
            "t2": float(t1 + rng.choice([-1, 1]) * along * tE), "ratio": float(10.0 ** rng.uniform(-2, 0))}


def inject(lc: MLLightCurve, fit: PSPLFit, p: dict, rng) -> tuple[MLLightCurve, float, float]:
    """(eğri, zayıf ve güçlü tümseğin gürültüsüz Δχ²'si); foton gürültüsü akının köküyle büyür."""
    flux = 10.0 ** (-0.4 * (lc.mag - MAG_ZP))
    sig = flux * lc.mag_err * 0.4 * np.log(10.0)
    base = flux - fit.fs * (_magnification(lc.t, fit.t0, fit.u0, fit.tE) - 1.0)
    level = float(np.median(base))
    # F087 / F213 akı düzeyi farklıdır; sinyal yalnız fit bandına eklenir, diğer bantlar atılır
    # Zemin olayının kaynak akısı iki yıldıza bölünür; eklenseydi toplam taban akısını aşabilir (fb < 0) ve fiziksel olmazdı
    fs1 = fit.fs / (1.0 + p["ratio"])
    s1 = fs1 * (_magnification(lc.t, p["t1"], abs(p["u1"]), p["tE"]) - 1.0)
    s2 = p["ratio"] * fs1 * (_magnification(lc.t, p["t2"], abs(p["u2"]), p["tE"]) - 1.0)
    grow = np.maximum((base + s1 + s2) / np.maximum(level, 1e-6), 1.0)
    new_sig = sig * np.sqrt(grow)
    new = base + s1 + s2 + rng.normal(0.0, 1.0, len(flux)) * np.sqrt(new_sig**2 - sig**2)
    ok = new > 0
    out = MLLightCurve(lc.event_id, lc.t[ok], MAG_ZP - 2.5 * np.log10(new[ok]),
                       (new_sig / (np.maximum(new, 1e-9) * 0.4 * np.log(10.0)))[ok], lc.band[ok])
    d = sorted(float(np.sum((s / new_sig) ** 2)) for s in (s1, s2))
    return out, d[0], d[1]


def build(n: int, out: Path, part: int, parts: int) -> None:
    test = {e for p in EARLIER for e, s in pd.read_csv(p)[["event_id", "split"]].itertuples(index=False) if s == "test"}
    fits = {r["event_id"]: r["cuts"]["full"]["fit"] for r in load_non_test(ROWS)
            if r["truth_cls"] == "single_lens" and r["event_id"] not in test and r["cuts"].get("full")}
    meta = pq.read_table(META, columns=["sim_label", "tE_helio", "final_weight"]).to_pandas()
    meta = meta[(meta.sim_label == "RMDC26_1S1L_ML") & (meta.tE_helio > 0) & (meta.final_weight > 0)]
    tE, w = meta.tE_helio.to_numpy(), (meta.final_weight / meta.final_weight.sum()).to_numpy()
    done = 0
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for lc, _ in iter_cached(CACHE):
            fd = fits.get(lc.event_id)
            # Parlak, uzun olayların fit artığı zemine sızar; zayıf ya da kısa olaylar temiz zemin verir
            if fd is None or not fd["converged"] or fd["fs"] <= 0 or fd["chi2_flat"] - fd["chi2"] > 1e5:
                continue
            m = lc.band.astype(str) == "F146"
            lc = MLLightCurve(lc.event_id, lc.t[m], lc.mag[m], lc.mag_err[m], lc.band[m])
            rng = np.random.default_rng([SEED, part, done])
            for _ in range(200):
                p = draw(rng, tE, w, (lc.t[0], lc.t[-1]))
                sim, weak, strong = inject(lc, PSPLFit(**fd), p, rng)
                if weak >= EVENT_DCHI2:  # iki tümsek de ilke olarak ölçülebilir olsun
                    break
            else:
                continue
            row = {"event_id": f"1l2s-{part}-{done}", "split": "sim", "truth_cls": "single_lens", "group": None,
                   "error": None, "feat_version": FEATURE_VERSION, "cuts": {"full": runner._cut(sim)},
                   "sim": {**p, "dchi2_weak": weak, "dchi2_strong": strong}}
            f.write(json.dumps(row, default=float) + "\n")
            f.flush()
            done += 1
            if done >= n // parts:
                return


def summary(paths) -> None:
    rows = [json.loads(line) for p in paths for line in open(p, encoding="utf-8")]
    model = train_model(load_non_test(ROWS), seed=0)
    after = build_frame(rows, model).status_full
    loose = json.loads(json.dumps(rows))
    for r in loose:
        if r["cuts"]["full"]["second"]:
            r["cuts"]["full"]["second"]["planet_vs_source"] = 1e12  # koşul her zaman sağlanmış sayılır
    no_check = build_frame(loose, model).status_full
    for r in rows:
        r["cuts"]["full"] = {**r["cuts"]["full"], "second": None}
    before = build_frame(rows, model).status_full
    a, b = (after == MLStatus.ANOMALY.tr).to_numpy(), (before == MLStatus.ANOMALY.tr).to_numpy()
    print(f"çift kaynak: {len(rows)} olay; ANOMALİ ADAYI önce {b.mean():.3f}, sonra {a.mean():.3f}; "
          f"kuralın eklediği {(a & ~b).sum()} ({(a & ~b).mean():.4f})")
    print(f"çift kaynak karşılaştırması olmasaydı eklenecek: {((no_check == MLStatus.ANOMALY.tr).to_numpy() & ~b).sum()}")
    print("önceki statüler:", before.value_counts().to_dict())
    s = pd.DataFrame([r["sim"] for r in rows])
    for name, k in (("fs2/fs1 < 0,1", s.ratio < 0.1), ("fs2/fs1 ≥ 0,1", s.ratio >= 0.1), ("tE < 5 gün", s.tE < 5)):
        print(f"  {name}: {(a & ~b)[k].sum()}/{k.sum()}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--summary", type=Path, nargs="+")
    a = ap.parse_args(argv)
    if a.summary:
        summary(a.summary)
    elif a.out:
        build(a.n, a.out, a.part, a.parts)
    else:
        ap.error("--out ya da --summary gerekir")


if __name__ == "__main__":
    main()
