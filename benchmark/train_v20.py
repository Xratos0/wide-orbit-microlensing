"""Sürüm 2.0'ın eğitimi, baştan: tek tablo, tek komut. Dondurulmuş hiçbir dosyayı değiştirmez.

    python -X utf8 -m benchmark.train_v20                    # eğitir, eşikleri yeniden seçer, dondurulmuş modelle karşılaştırır (~5 dk)
    python -X utf8 -m benchmark.train_v20 --out KLASOR       # yeni modeli başka klasöre yazar

Girdi: benchmark/microlens_results/v20_train.parquet (34.746 ışık eğrisinin 53 özniteliği, türü, kaynağı, grubu ve ana yıldızının Δχ²'si).
Gerçek gürültülü 17.711 satır ham eğrilerden `benchmark/v13_study/gen13.py` ile, ana yıldız Δχ²'leri `benchmark/v20_study/host20.py` ile
üretildi; o iki betik buluttaki geçici klasörlere bağlıdır ve burada yeniden çalışmaz. Benzetim gürültülü 17.035 satır önceki sürümlerin
`benchmark/microlens_results/heavy_train.parquet` tablosundan alındı. Yani bu betik öznitelik tablosundan sonraki her adımı yeniden üretir, öncesini üretmez.

Yöntem `benchmark/v20_study/{v2dev,fit20}.py` ile aynıdır:
- Bulucu: üç sınıflı XGBoost (öbür / gezegenli / serbest), 5 tohum. Gezegen ve sahte ağırlıkları resmî sette ve öbür kaynaklarda ayrı ayrı eşit.
- Bulucu eşiği: gruplu 5 katlı çapraz doğrulamada dört sahte türünün ortalama yanlış aday oranı 0,01.
- Yıldız ayrımı: ikili XGBoost, 5 tohum; doğru cevap ana yıldızın Δχ²'si > 160. Eşik: serbest gezegen adaylarının en çok 0,05'ine BAĞLI denir.

XGBoost'un rastgele örneklemesi işletim sistemine göre değişebilir. Aynı ortamda sonuç birebir, başka ortamda yakın olmalıdır; betik farkı yazar.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold

from astrai.wide import triage as T
from astrai.wide import v2_0 as W

TABLE = T.REPO / "benchmark" / "microlens_results" / "v20_train.parquet"
TABLE_SHA = "24312bc976b91c267556a26dfaddcc36f95b31ac906d0ac62fca682f39dab4cb"
OUT = T.REPO / "benchmark" / "results" / "v20_retrain"           # git dışında
SEEDS, FOLDS, FALSE, FREE_AS_BOUND, HOST = range(5), 5, 0.01, 0.05, 160.0
CONTAMINANTS = (("single", "ml"), ("single", "binml"), ("bstar", "binml"), ("bsource", "binml"))
COMMON = dict(learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, min_child_weight=3, n_jobs=2, verbosity=0)


def table() -> pd.DataFrame:
    if hashlib.sha256(TABLE.read_bytes()).hexdigest() != TABLE_SHA:
        raise SystemExit(f"Eğitim tablosu beklenen dosya değil: {TABLE}")
    return pd.read_parquet(TABLE)


def finder(seed: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(objective="multi:softprob", n_estimators=600, max_depth=6, random_state=seed, **COMMON)


def host(seed: int) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(objective="binary:logistic", n_estimators=300, max_depth=4, random_state=seed, **COMMON)


def target(d: pd.DataFrame) -> np.ndarray:
    return np.where(d.kind == "planet", 1, np.where(d.kind == "free", 2, 0))


def weights(d: pd.DataFrame) -> np.ndarray:
    """Resmî sette ve öbür kaynaklarda gezegenlerin ve sahtelerin toplam ağırlığı eşit (dört grup, her biri dörtte bir)."""
    pos, ml, w = target(d) > 0, (d.src == "ml").to_numpy(), np.zeros(len(d))
    for a in (ml, ~ml):
        for b in (pos, ~pos):
            w[a & b] = 1 / (a & b).sum() * len(d) / 4
    return w


def threshold(score: np.ndarray, groups: list[np.ndarray]) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(50):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if np.mean([(score[g] > m).mean() for g in groups]) > FALSE else (lo, m)
    return hi


def host_rows(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(yıldız modelinin satırları, doğru cevap, ağırlık). Yalnız resmî setin yeni satırları."""
    z = (d.new == 1).to_numpy() & (d.src == "ml").to_numpy() & ((d.kind == "free") | d.host_dchi2.notna()).to_numpy()
    y = (d.host_dchi2.to_numpy(float) > HOST)[z].astype(int)
    return z, y, np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))


def train(d: pd.DataFrame) -> dict:
    x, c, w, t0 = d[W.FEATURES].astype(float), target(d), weights(d), time.time()
    p = np.zeros(len(d))
    for k, (a, b) in enumerate(GroupKFold(FOLDS).split(x, groups=d.group), 1):
        for s in SEEDS:
            p[b] += 1 - finder(s).fit(x.iloc[a], c[a], sample_weight=w[a]).predict_proba(x.iloc[b])[:, 0]
        print(f"bulucu, kat {k}/{FOLDS} ({time.time() - t0:.0f} sn)", flush=True)
    score = p / len(SEEDS) * T.measurable(d.delta_chi2, d.n_event_points)
    new = (d.new == 1).to_numpy()
    fakes = [new & ((d.kind == k) & (d.src == s)).to_numpy() for k, s in CONTAMINANTS]
    th = threshold(score, fakes)
    z, y, wh = host_rows(d)
    xh, ph = x[z].reset_index(drop=True), np.zeros(z.sum())
    for a, b in GroupKFold(FOLDS).split(xh, groups=d.group[z].to_numpy()):
        for s in SEEDS:
            ph[b] += host(s).fit(xh.iloc[a], y[a], sample_weight=wh[a]).predict_proba(xh.iloc[b])[:, 1] / len(SEEDS)
    free = (d.kind == "free").to_numpy()[z] & (score[z] > th)
    print("son modeller", flush=True)
    return {"find": [finder(s).fit(x, c, sample_weight=w) for s in SEEDS], "host": [host(s).fit(xh, y, sample_weight=wh) for s in SEEDS],
            "find_threshold": float(th), "host_threshold": float(np.quantile(ph[free], 1 - FREE_AS_BOUND)),
            "cv_false": {f"{k}/{s}": round(float((score[g] > th).mean()), 4) for (k, s), g in zip(CONTAMINANTS, fakes)}}


def compare(d: pd.DataFrame, m: dict) -> dict:
    """Yeni ve dondurulmuş modelin eğitim satırlarındaki puan ve etiket farkı. Başarı ölçüsü değildir, yalnız aynılık denetimidir."""
    x, old = d[W.FEATURES].astype(float), W.load()
    p = (1 - np.mean([a.predict_proba(x)[:, 0] for a in m["find"]], axis=0)) * T.measurable(d.delta_chi2, d.n_event_points)
    h = np.mean([a.predict_proba(x)[:, 1] for a in m["host"]], axis=0)
    p0, h0 = W.scores(d)
    lab = np.where(p > m["find_threshold"], np.where(h > m["host_threshold"], T.BOUND, T.SIGNAL), T.NONE)
    return {"satir": len(d), "bulucu_puani_en_buyuk_fark": float(np.abs(p - p0).max()), "yildiz_puani_en_buyuk_fark": float(np.abs(h - h0).max()),
            "farkli_etiket": int((lab != W.tiers(d)).sum()), "bulucu_esigi": [old["find_threshold"], m["find_threshold"]],
            "yildiz_esigi": [old["host_threshold"], m["host_threshold"]], "capraz_dogrulama_yanlis_aday": m["cv_false"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if a.out.resolve() == W.MODEL.parent.resolve():
        ap.error("models/ klasörüne yazılmaz: 2.0 dondurulmuştur")
    d = table()
    m = train(d)
    r = compare(d, m)
    a.out.mkdir(parents=True, exist_ok=True)
    raw = {k: [bytes(b.get_booster().save_raw("ubj")) for b in m[k]] for k in ("find", "host")}
    joblib.dump({**raw, "find_threshold": m["find_threshold"], "host_threshold": m["host_threshold"]}, a.out / "wide_v20_yeniden.joblib",
                compress=("lzma", 6))
    (a.out / "karsilastirma.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(r, indent=2, ensure_ascii=False))
    print("Birebir aynı." if r["bulucu_puani_en_buyuk_fark"] < 1e-5 and r["yildiz_puani_en_buyuk_fark"] < 1e-5 and not r["farkli_etiket"] else
          "Birebir aynı değil: kütüphane sürümü ya da işletim sistemi farkı olabilir; farkın büyüklüğü yukarıda.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
