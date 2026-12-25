"""Ağır yoldaş basamağı: aday kalmayan olaylarda gerçek bir yoldaş (ikinci mercek cismi) izi arar.

    python -X utf8 -m astrai.wide.heavy --train
    python -X utf8 -m astrai.wide.heavy --parquet DOSYA --event OLAY

`triage` ve `vet` değişmez; onların gezegen adayları aynen kalır. Kalan olaylardan yoldaş izi taşıyanlar AĞIR YOLDAŞ ADAYI olur.
Bu etiket "yoldaş var, ama gezegen mi, kahverengi cüce mi, yıldız mı şekilden belli değil" demektir; gezegen adayı değildir.
Kütle oranı ancak ikili mercek modeli fitiyle bulunur. Tablo: benchmark/microlens_results/heavy_train.parquet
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
from astrai.wide import vet as V

TABLE = T.REPO / "benchmark" / "microlens_results" / "heavy_train.parquet"
MODEL = T.REPO / "models" / "wide_heavy.joblib"
HEAVY = "AĞIR YOLDAŞ ADAYI"
POSITIVE = ("planet", "bstar")
# Sınıf (ve kaynak) başına bu basamağın ekleyebileceği en yüksek yanlış aday payı; eşik hepsini sağlayan en düşük değerdir
LIMITS = {"single": 0.01, "free": 0.05, "cv": 0.01, "eruptive": 0.01, "lpv": 0.01, "variable": 0.01, "flare": 0.02, "bsource": 0.03}


@dataclass
class HeavyModel:
    clf: xgb.XGBClassifier
    threshold: float
    features: list[str]


def _new(seed: int = 0) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(objective="binary:logistic", n_estimators=600, max_depth=5, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.7, min_child_weight=3, random_state=seed, n_jobs=2, verbosity=0)


def oof_scores(d: pd.DataFrame) -> np.ndarray:
    X, y, w = d[V.FEATURES].astype(float), d.kind.isin(POSITIVE).to_numpy(), _weights(d)
    p = np.zeros(len(d))
    for a, b in GroupKFold(5).split(X, y, d.group):
        p[b] = _new().fit(X.iloc[a], y[a], sample_weight=w[a]).predict_proba(X.iloc[b])[:, 1]
    return p


def _weights(d: pd.DataFrame) -> np.ndarray:
    return np.where(d.final_cand.to_numpy(bool), 1.0, 3.0)  # bu basamak yalnız aday kalmayanlarda karar verir


def pick_threshold(d: pd.DataFrame, p: np.ndarray) -> float:
    left, th = ~d.final_cand.to_numpy(bool), 0.5
    for (kind, _), i in d.groupby(["kind", "src"]).indices.items():
        if kind in LIMITS:
            q = np.sort(np.where(left[i], p[i], 0.0))[::-1]
            th = max(th, float(np.nextafter(q[int(LIMITS[kind] * len(q))], 1.0)))
    return th


def fit_model(d: pd.DataFrame) -> HeavyModel:
    th = pick_threshold(d, oof_scores(d))
    return HeavyModel(_new().fit(d[V.FEATURES].astype(float), d.kind.isin(POSITIVE), sample_weight=_weights(d)), th, list(V.FEATURES))


def apply(model: HeavyModel, d: pd.DataFrame, tiers) -> tuple[np.ndarray, np.ndarray]:
    """(yoldaş puanı, son basamak): gezegen adayları aynen kalır, öbürlerinden puanı eşiği geçenler HEAVY olur."""
    p = model.clf.predict_proba(d[model.features].astype(float))[:, 1]
    t = np.asarray(tiers, dtype=object).copy()
    t[~np.isin(t, T.CANDIDATES) & (p >= model.threshold)] = HEAVY
    return p, t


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
        print(f"yoldaş eşiği {m.threshold:.4f} -> {MODEL}")
        return 0
    if a.parquet and a.event:
        print(json.dumps(analyze(a.parquet, a.event), ensure_ascii=False, indent=2))
        return 0
    ap.error("--train ya da --parquet ile --event gerekir")


def analyze(parquet: Path, event: str) -> dict:
    from astrai.microlens import cli
    from astrai.microlens.features import extract, is_event
    from astrai.microlens.fit import _band_mask, fit_pspl_pair
    from astrai.microlens.second import search
    from astrai.wide.shape import shape_features
    r = V.analyze(parquet, event)
    lc = cli.load_curve(parquet, event)
    fit, robust = fit_pspl_pair(lc, when=is_event)
    sec = search(lc, fit) if is_event(fit) else None
    m = _band_mask(lc, None)
    row = {**extract(lc, fit, robust=robust),
           **shape_features(lc.t[m], lc.mag[m], lc.mag_err[m], fit, sec.to_dict() if sec else None)}
    p, t = apply(joblib.load(MODEL), pd.DataFrame([row]), [r["aday"]])
    out = {**r, "ikinci_basamak": r["aday"], "aday": str(t[0]), "yoldas_puani": round(float(p[0]), 4)}
    if t[0] == HEAVY:
        out["not"] = "Yoldaş izi var; gezegen mi yıldız mı şekilden belli değil. İkili mercek fiti gerekir."
    return out


if __name__ == "__main__":
    from astrai.wide.heavy import main as _main
    sys.exit(_main())
