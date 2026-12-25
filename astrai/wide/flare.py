"""Parlama basamağı: gezegen adaylarından yıldız parlaması gibi görünenleri ayıklar.

    python -X utf8 -m astrai.wide.flare --train
    python -X utf8 -m astrai.wide.flare --parquet DOSYA --event OLAY

Zincirin son halkasıdır: `triage` -> `vet` -> `heavy` -> bu basamak. Yalnız gezegen adaylarını PARLAMA ŞÜPHESİ yapabilir, yeni aday üretmez
ve AĞIR YOLDAŞ ADAYI olanlara dokunmaz. Girdi yalnız `flare_fit.py` ölçüleridir. Eğitim: BinML parlamaları, tek tek kesilmiş gerçek TESS
parlamaları ve karşılarında gezegen / mercek adayları. Tablo: benchmark/microlens_results/flare_train.parquet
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
from astrai.wide.flare_fit import NAMES, flare_features

TABLE = T.REPO / "benchmark" / "microlens_results" / "flare_train.parquet"
MODEL = T.REPO / "models" / "wide_flare.joblib"
FLARE = "PARLAMA ŞÜPHESİ"
LOSS = 0.01  # RGES-PIT gezegen ve serbest gezegen adaylarında kabul edilen kayıp (çapraz doğrulama)


@dataclass
class FlareModel:
    clf: xgb.XGBClassifier
    threshold: float
    features: list[str]


def _new() -> xgb.XGBClassifier:
    return xgb.XGBClassifier(objective="binary:logistic", n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=5, random_state=0, n_jobs=2, verbosity=0)


def oof_scores(d: pd.DataFrame) -> np.ndarray:
    X, y, p = d[NAMES].astype(float), d.is_flare.to_numpy(bool), np.zeros(len(d))
    for a, b in GroupKFold(5).split(X, y, d.group):
        p[b] = _new().fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]
    return p


def fit_model(d: pd.DataFrame) -> FlareModel:
    ref = ((d.src == "ml") & d.kind.isin(["free", "planet"])).to_numpy()
    th = float(np.quantile(oof_scores(d)[ref], 1 - LOSS))
    return FlareModel(_new().fit(d[NAMES].astype(float), d.is_flare.to_numpy(bool)), th, list(NAMES))


def apply(model: FlareModel, d: pd.DataFrame, tiers) -> tuple[np.ndarray, np.ndarray]:
    """(parlama puanı, son basamak): puanı eşiği geçen gezegen adayları FLARE olur, öbür etiketler aynen kalır."""
    p = model.clf.predict_proba(d[model.features].astype(float))[:, 1]
    t = np.asarray(tiers, dtype=object).copy()
    t[np.isin(t, T.CANDIDATES) & (p >= model.threshold)] = FLARE
    return p, t


def analyze(parquet: Path, event: str) -> dict:
    from astrai.microlens import cli
    from astrai.microlens.fit import _band_mask
    from astrai.wide import heavy
    r = heavy.analyze(parquet, event)
    lc = cli.load_curve(parquet, event)
    m = _band_mask(lc, None)
    p, t = apply(joblib.load(MODEL), pd.DataFrame([flare_features(lc.t[m], lc.mag[m], lc.mag_err[m])]), [r["aday"]])
    return {**r, "ucuncu_basamak": r["aday"], "aday": str(t[0]), "parlama_puani": round(float(p[0]), 4)}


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
        print(f"parlama eşiği {m.threshold:.4f} -> {MODEL}")
        return 0
    if a.parquet and a.event:
        print(json.dumps(analyze(a.parquet, a.event), ensure_ascii=False, indent=2))
        return 0
    ap.error("--train ya da --parquet ile --event gerekir")


if __name__ == "__main__":
    from astrai.wide.flare import main as _main
    sys.exit(_main())
