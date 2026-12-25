"""Geniş yörüngeli gezegenler için aday katmanı (mevcut mikromercek hattının üstünde).

Neden: s ≥ 2,5 gezegenlerde fit çoğu kez gezegenin kendi kısa tepesine oturur. Hat bu tepeyi buluyor ama ANOMALİ ADAYI
demiyor, çünkü eğri tek bir kısa mercek olayı gibi görünür. Bu katman "eğride gezegen sinyali var mı" sorusunu öğrenir
(yıldıza bağlı gezegen ya da gezegen kütleli tek mercek) ve iki basamaklı aday verir:

    BAĞLI GEZEGEN ADAYI          mevcut hat ana yıldızın izini görüyor (ANOMALİ ADAYI, ikinci olay kuralı dahil)
    GEZEGEN SİNYALİ ADAYI        model gezegen sinyali görüyor; gezegenin bağlı mı serbest mi olduğu bilinmiyor

    ÇİFT KAYNAK ŞÜPHESİ          mevcut hat ANOMALİ ADAYI diyor ama puan düşük ve ikinci olay aramasındaki model
                                 karşılaştırması gezegeni desteklemiyor: iki kaynak yıldız olabilir, aday listesine girmez

    python -X utf8 -m astrai.wide.triage --train                       # model + geliştirme ölçümü
    python -X utf8 -m astrai.wide.triage --parquet DOSYA --event OLAY  # tek olay

Eğitim etiketi: gezegenli olay (ana merceği yıldızdır) ya da kütlesi 13 Jüpiter'den küçük tek mercek. Puan bu yüzden
merceğin kütlesini ölçmez. Satır dosyasındaki test satırları okunup hemen atılır; eğitime, eşiğe ve
ölçüme girmez. Simüle çift kaynaklar (1L2S, benchmark/microlens_binary_source.py) negatif örnektir. Gerçek değerler yalnız etikette ve ölçümde
kullanılır, özniteliğe girmez. Eşikler train satırları ile simüle
çift kaynakların 5 katlı grup çapraz doğrulama puanlarından seçilir; çift kaynakların zemini train ve dev eğrilerindendir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold

from astrai.microlens.features import FEATURE_NAMES_BY_VERSION
from astrai.microlens.vetting import EVENT_DCHI2, SECOND_MIN_DCHI2_VS_SOURCE, MLStatus

REPO = Path(__file__).resolve().parents[2]
ROWS = REPO / "benchmark" / "microlens_results" / "microlens_v2.jsonl"
BINARY_SOURCE = REPO / "benchmark" / "microlens_results" / "binary_source_dev.jsonl"
META = REPO / "data" / "microlens" / "cache" / "raw" / "a338d5ba" / "RMDC26_ML_Data_meta.parquet"
MODEL = REPO / "models" / "wide_triage.joblib"
FEATURES = FEATURE_NAMES_BY_VERSION[2]

PLANET_MASS_MAX = 13 * 9.546e-4  # M_güneş: döteryum yanma sınırı
STELLAR_FLAG_MAX = 0.02          # train'de yıldız/kahverengi cüce merceklere izin verilen aday oranı (ağırlıksız)
VARIABLE_FLAG_MAX = 0.005
SOURCE_FLAG_MAX = 0.05
SOURCE_WEIGHT = 3.0              # çift kaynak örneği az (801) olduğu için eğitimdeki ağırlığı
BOUND_LOSS = 0.02                # ikinci kapı: train'de ANOMALİ ADAYI gezegenlerin bu payı puanla şüpheliye düşer
MIN_POINTS = 3                   # ana hattın 5'inden gevşek: en kısa gezegen tepeleri birkaç nokta sürer
FOLDS = 5
BOUND, SIGNAL, NONE = "BAĞLI GEZEGEN ADAYI", "GEZEGEN SİNYALİ ADAYI", "ADAY DEĞİL"
SOURCE = "ÇİFT KAYNAK ŞÜPHESİ"
CANDIDATES = (BOUND, SIGNAL)
NOTICE = "Ön eleme sonucudur; gezegen onayı değildir."


@dataclass
class WideModel:
    clf: xgb.XGBClassifier
    threshold: float
    bound_threshold: float
    features: list[str]


def _new_clf(seed: int = 0) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(objective="binary:logistic", n_estimators=400, max_depth=5, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=2, verbosity=0)


def measurable(delta_chi2, n_event_points):
    """Eğride yeterince noktaya dayanan bir olay var mı."""
    return (np.asarray(delta_chi2, float) >= EVENT_DCHI2) & (np.asarray(n_event_points, float) >= MIN_POINTS)


def tier(status_tr: str, score: float, threshold: float, bound_threshold: float, is_measurable: bool,
         planet_vs_source: float | None = None) -> str:
    """planet_vs_source: ikinci olay aramasının χ²(çift kaynak) − χ²(gezegen) farkı; aranmadıysa None/NaN."""
    if status_tr == MLStatus.ANOMALY.tr:
        physics = planet_vs_source is not None and planet_vs_source >= SECOND_MIN_DCHI2_VS_SOURCE
        return BOUND if score >= bound_threshold or physics else SOURCE
    if status_tr in (MLStatus.NO_EVENT.tr, MLStatus.VARIABLE.tr) or not is_measurable or not score >= threshold:
        return NONE
    return SIGNAL


def kind_of(truth_cls: str, lens_mass: float) -> str:
    """Ölçüm için gerçek sınıf: planet / free / stellar / variable."""
    if truth_cls == "planetary_anomaly":
        return "planet"
    if truth_cls == "single_lens":
        if not np.isfinite(lens_mass):
            raise ValueError("Tek merceğin kütlesi bilinmiyor")
        return "free" if lens_mass < PLANET_MASS_MAX else "stellar"
    return "variable"


def pick_threshold(score, kind, ok) -> float:
    """Yıldız, değişen yıldız ve (varsa) çift kaynak sınırlarını birlikte sağlayan en küçük eşik."""
    score, kind, ok = np.asarray(score), np.asarray(kind), np.asarray(ok, bool)
    for t in np.arange(0.3, 1.0, 0.0025):
        f = ok & (score >= t)
        if all(not (kind == k).any() or f[kind == k].mean() <= m for k, m in
               (("stellar", STELLAR_FLAG_MAX), ("variable", VARIABLE_FLAG_MAX), ("source", SOURCE_FLAG_MAX))):
            return float(t)
    raise ValueError("Hiçbir eşik yanlış alarm sınırını sağlamıyor")


def _table(rows: list[dict], base) -> pd.DataFrame:
    from astrai.microlens.bench.evaluate import build_frame
    st = build_frame(rows, base)
    feats = pd.DataFrame([r["cuts"]["full"]["feats"] for r in rows])[FEATURES]
    d = pd.concat([st[["event_id", "split", "truth_cls", "group", "status_full", "delta_chi2"]], feats], axis=1)
    d["ok"] = measurable(d.delta_chi2, d.n_event_points)
    d["planet_vs_source"] = pd.to_numeric(pd.Series(
        [(r["cuts"]["full"].get("second") or {}).get("planet_vs_source") for r in rows], dtype=object), errors="coerce")
    return d


def load_tables(rows_path: Path, meta_path: Path, source_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train + dev satırları, simüle çift kaynaklar). Test satırları hemen atılır."""
    import pyarrow.parquet as pq

    from astrai.microlens.bench.evaluate import load_rows, train_model
    rows = [r for r in load_rows([rows_path]) if r["split"] in ("train", "dev") and r["error"] is None
            and r["cuts"].get("full")]
    base = train_model(rows)
    meta = pq.read_table(meta_path, columns=["name", "Lens_Mass", "Planet_s", "final_weight"]).to_pandas()
    meta["event_id"] = ["ev-" + hashlib.sha1(n.encode()).hexdigest()[:16] for n in meta.pop("name")]
    d = _table(rows, base).merge(meta, on="event_id", how="left")
    d["kind"] = [kind_of(c, x) for c, x in zip(d.truth_cls, d.Lens_Mass)]
    b = _table([r for r in load_rows([source_path]) if r["error"] is None and r["cuts"].get("full")], base)
    b["kind"], b["group"] = "source", b.event_id
    return d, b


def fit_model(train: pd.DataFrame, sources: pd.DataFrame) -> WideModel:
    j = pd.concat([train, sources], ignore_index=True)
    y, kind = j.kind.isin(["planet", "free"]).to_numpy(int), j.kind.to_numpy()
    X, w = j[FEATURES], np.where(kind == "source", SOURCE_WEIGHT, 1.0)
    oof = np.zeros(len(j))
    for a, b in GroupKFold(FOLDS).split(X, y, j.group):
        oof[b] = _new_clf().fit(X.iloc[a], y[a], sample_weight=w[a]).predict_proba(X.iloc[b])[:, 1]
    known = (j.status_full == MLStatus.ANOMALY.tr).to_numpy() & (kind == "planet")
    return WideModel(_new_clf().fit(X, y, sample_weight=w), pick_threshold(oof, kind, j.ok),
                     float(np.quantile(oof[known], BOUND_LOSS)), list(FEATURES))


def predict(model: WideModel, d: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    p = model.clf.predict_proba(d[model.features])[:, 1]
    ok = measurable(d.delta_chi2, d.n_event_points)
    return p, [tier(s, v, model.threshold, model.bound_threshold, o, x)
               for s, v, o, x in zip(d.status_full, p, ok, d.planet_vs_source)]


def source_check(train: pd.DataFrame, sources: pd.DataFrame, seed: int = 5) -> np.ndarray:
    """Çift kaynakların basamağı, her olay eğitimine girmediği modelle (iki yarı, çapraz)."""
    perm = np.random.default_rng(seed).permutation(len(sources))
    halves = np.array_split(perm, 2)
    out = np.empty(len(sources), dtype=object)
    for a, b in (halves, halves[::-1]):
        out[b] = predict(fit_model(train, sources.iloc[a]), sources.iloc[b])[1]
    return out


def group_ci(x, group, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    g = pd.DataFrame({"x": np.asarray(x, float), "g": np.asarray(group)}).groupby("g").x.agg(["sum", "size"]).to_numpy()
    i = np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))
    s = g[i].sum(axis=1)
    lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
    return float(np.mean(x)), float(lo), float(hi)


def report(d: pd.DataFrame, tiers: list[str]) -> str:
    t = np.array(tiers)
    new = np.isin(t, CANDIDATES)
    old = (d.status_full == MLStatus.ANOMALY.tr).to_numpy()
    either = old | (d.status_full == MLStatus.SHORT_EVENT.tr).to_numpy()
    pl, s = (d.kind == "planet").to_numpy(), d.Planet_s.to_numpy(float)
    sets = [("gezegen, s ≥ 2,5", pl & (s >= 2.5)), ("gezegen, 2,5 ≤ s < 5", pl & (s >= 2.5) & (s < 5)),
            ("gezegen, s ≥ 5", pl & (s >= 5)), ("gezegen, s < 2,5", pl & (s < 2.5)),
            ("serbest gezegen", (d.kind == "free").to_numpy()), ("yıldız / kahverengi cüce", (d.kind == "stellar").to_numpy()),
            ("değişen yıldız", (d.kind == "variable").to_numpy())]
    f = lambda x, k: "{:.3f} [{:.3f}, {:.3f}]".format(*group_ci(x[k], d.group.to_numpy()[k]))  # noqa: E731
    out = ["| küme | olay | ANOMALİ ADAYI | ANOMALİ + KISA OLAY | yeni katman |", "|---|---|---|---|---|"]
    out += [f"| {n} | {k.sum()} | {f(old, k)} | {f(either, k)} | {f(new, k)} |" for n, k in sets if k.any()]
    return "\n".join(out)


def analyze(parquet: Path, event: str, model: WideModel) -> dict:
    from astrai.microlens import classify, cli
    from astrai.microlens.features import extract, is_event
    from astrai.microlens.fit import fit_pspl_pair
    from astrai.microlens.second import search
    lc = cli.load_curve(parquet, event)
    old = cli.analyze(lc, classify.load())
    fit, robust = fit_pspl_pair(lc, when=is_event)
    feats = extract(lc, fit, robust=robust)
    p = float(model.clf.predict_proba(pd.DataFrame([feats])[model.features].astype(float))[0, 1])
    ok = bool(measurable(fit.delta_chi2, feats["n_event_points"]))
    second = search(lc, fit) if is_event(fit) else None
    diff = second.planet_vs_source if second else None
    return {"event_id": event, "aday": tier(old["status_tr"], p, model.threshold, model.bound_threshold, ok, diff),
            "puan": round(p, 4), "esik": model.threshold, "gezegen_cift_kaynak_farki": diff, "eski_statu": old["status_tr"], "tE_gun": fit.tE, "t0": fit.t0, "not": NOTICE}


def main(argv=None) -> int:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--rows", type=Path, default=ROWS)
    ap.add_argument("--meta", type=Path, default=META)
    ap.add_argument("--sources", type=Path, default=BINARY_SOURCE)
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--parquet", type=Path)
    ap.add_argument("--event")
    a = ap.parse_args(argv)
    if a.train:
        d, src = load_tables(a.rows, a.meta, a.sources)
        train = d[d.split == "train"].reset_index(drop=True)
        model = fit_model(train, src)
        a.model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, a.model)
        dev = d[d.split == "dev"].reset_index(drop=True)
        print(f"eşik {model.threshold:.4f}, ikinci kapı {model.bound_threshold:.4f} (train + simüle çift kaynak)\n\n"
              "Geliştirme bölümü, %95 grup bootstrap:\n")
        print(report(dev, predict(model, dev)[1]))
        old = (src.status_full == MLStatus.ANOMALY.tr).to_numpy()
        t = source_check(train, src)
        print(f"\nçift kaynak ({len(src)} simüle olay, eğitime girmediği modelle): eski ANOMALİ ADAYI {old.mean():.3f}; "
              + "; ".join(f"{k} {(t == k).mean():.3f}" for k in (BOUND, SIGNAL, SOURCE)))
        return 0
    if a.parquet and a.event:
        if not a.model.is_file():
            ap.error(f"{a.model} yok; önce --train çalıştırın")
        print(json.dumps(analyze(a.parquet, a.event, joblib.load(a.model)), ensure_ascii=False, indent=2))
        return 0
    ap.error("--train ya da --parquet ile --event gerekir")


if __name__ == "__main__":
    # `python -m` ile modül __main__ olur; model dosyası her yerden açılabilsin diye asıl modül adıyla kaydedilir.
    from astrai.wide.triage import main as _main
    sys.exit(_main())
