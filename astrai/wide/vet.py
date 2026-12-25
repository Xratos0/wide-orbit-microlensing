"""Eleme basamağı: `triage` adaylarından çift yıldız merceği, çift kaynak ve patlayan yıldız gibi sahteleri ayıklar.

    python -X utf8 -m astrai.wide.vet --train                          # kayıtlı tablodan (saniyeler)
    python -X utf8 -m astrai.wide.vet --parquet DOSYA --event OLAY     # tek olay

triage modeli değiştirilmez; bu basamak yalnız onun adaylarını ELENDİ yapabilir, yeni aday üretmez. Girdi: hattın 22 özniteliği
ve şekil ölçüleri (`shape.py`). Eğitim: RGES-PIT gezegen ve tek mercekleri, aynı gürültüyle benzetilen beş sınıf
(`benchmark/vet_sim.py`) ve gürültüsü eşitlenmiş RGES-PIT değişen yıldızları. Tablo: benchmark/microlens_results/vet_train.parquet
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold

from astrai.wide import triage as T
from astrai.wide.shape import NAMES, shape_features

TABLE = T.REPO / "benchmark" / "microlens_results" / "vet_train.parquet"
MODEL = T.REPO / "models" / "wide_vet.joblib"
FEATURES = [*T.FEATURES, *NAMES]
KEEP = 0.95                                       # RGES-PIT gezegen adaylarının korunacak payı (çapraz doğrulama puanlarıyla)
WEIGHTS = {"bstar": 5.0, "cv": 4.0, "bsource": 4.0}  # yalnız triage'ı geçen sahtelere; asıl zor örnekler onlar
REJECTED = "ELENDİ (gezegen dışı şekil)"


@dataclass
class VetModel:
    clf: xgb.XGBClassifier
    threshold: float
    features: list[str]


def _new(seed: int = 0) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(objective="binary:logistic", n_estimators=500, max_depth=5, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.7, min_child_weight=3, random_state=seed, n_jobs=2, verbosity=0)


def fit_model(d: pd.DataFrame) -> VetModel:
    y = d.kind.isin(["planet", "free"]).to_numpy()
    X, cand = d[FEATURES].astype(float), d.cand.to_numpy(bool)
    w = np.where(cand, d.kind.map(WEIGHTS).fillna(1.0), 1.0)
    oof = np.zeros(len(d))
    for a, b in GroupKFold(5).split(X, y, d.group):
        oof[b] = _new().fit(X.iloc[a], y[a], sample_weight=w[a]).predict_proba(X.iloc[b])[:, 1]
    ref = cand & y & (d.src == "ml").to_numpy()
    return VetModel(_new().fit(X, y, sample_weight=w), float(np.quantile(oof[ref], 1 - KEEP)), list(FEATURES))


def apply(model: VetModel, d: pd.DataFrame, tiers) -> tuple[np.ndarray, np.ndarray]:
    """(puan, son basamak): aday olmayanlar aynen kalır; puanı eşiğin altındaki adaylar ELENDİ olur."""
    p = model.clf.predict_proba(d[model.features].astype(float))[:, 1]
    t = np.asarray(tiers, dtype=object).copy()
    t[np.isin(t, T.CANDIDATES) & (p < model.threshold)] = REJECTED
    return p, t


def analyze(parquet: Path, event: str) -> dict:
    from astrai.microlens import cli
    from astrai.microlens.features import extract, is_event
    from astrai.microlens.fit import _band_mask, fit_pspl_pair
    from astrai.microlens.second import search
    first = T.analyze(parquet, event, joblib.load(T.MODEL))
    lc = cli.load_curve(parquet, event)
    fit, robust = fit_pspl_pair(lc, when=is_event)
    sec = search(lc, fit) if is_event(fit) else None
    m = _band_mask(lc, None)
    row = {**extract(lc, fit, robust=robust),
           **shape_features(lc.t[m], lc.mag[m], lc.mag_err[m], fit, sec.to_dict() if sec else None)}
    p, t = apply(joblib.load(MODEL), pd.DataFrame([row]), [first["aday"]])
    return {**first, "ilk_basamak": first["aday"], "aday": str(t[0]), "eleme_puani": round(float(p[0]), 4)}


def main(argv=None) -> int:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--parquet", type=Path)
    ap.add_argument("--event")
    a = ap.parse_args(argv)
    if a.train:
        m = fit_model(pd.read_parquet(TABLE))
        joblib.dump(m, MODEL)
        print(f"eleme eşiği {m.threshold:.4f} -> {MODEL}")
        return 0
    if a.parquet and a.event:
        print(json.dumps(analyze(a.parquet, a.event), ensure_ascii=False, indent=2))
        return 0
    ap.error("--train ya da --parquet ile --event gerekir")


if __name__ == "__main__":
    from astrai.wide.vet import main as _main
    sys.exit(_main())
