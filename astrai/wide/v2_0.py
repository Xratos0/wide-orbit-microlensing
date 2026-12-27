"""Sürüm 2.0 adayı: 1.3'ün altı basamaklı zinciri yerine iki karar.

    python -X utf8 -m astrai.wide.v2_0 --parquet DOSYA --event OLAY
    python -X utf8 -m astrai.wide.v2_0 --check

1. Bulucu: eğride gezegen kütleli mercek sinyali var mı? Beş tohumlu üç sınıflı XGBoost (öbür / gezegenli / serbest); puan = 1 - P(öbür).
2. Yıldız ayrımı (yalnız adaylarda): gezegenin yıldızı eğride görünüyor mu? Görünüyorsa BAĞLI GEZEGEN ADAYI, görünmüyorsa GEZEGEN SİNYALİ
   ADAYI. İkincisi serbest gezegen de olabilir, yıldızı eğride iz bırakmayan geniş yörüngeli gezegen de; ikisi tek eğriden ayrılamaz.

Hazırlık (`prepare2`) ve öznitelikler 1.3 ile aynıdır. 1.3'ün hiçbir dosyası değişmez; kör test (test14) geçilene kadar geçerli sürüm 1.3'tür.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from astrai.wide import flare as F
from astrai.wide import triage as T
from astrai.wide import v1, v1_3
from astrai.wide import vet as V

M = T.REPO / "models"
MODEL, MANIFEST, GOLDEN = M / "wide_v20.joblib", M / "wide_v2_0.json", M / "wide_v20_golden.json"
FEATURES = list(dict.fromkeys([*T.FEATURES, *V.FEATURES, *F.NAMES, "delta_chi2", "run"]))
CODE = ("triage", "vet", "shape", "flare", "flare_fit", "strong", "prepare", "prepare2", "v1", "v1_3", "v2_0")
_C: dict = {}


def load() -> dict:
    """{'find': [Booster], 'host': [Booster], 'find_threshold', 'host_threshold'}; ağaçlar XGBoost'un taşınabilir biçiminde saklanır."""
    if not _C:
        import xgboost as xgb
        d = joblib.load(MODEL)
        for k in ("find", "host"):
            _C[k] = []
            for raw in d[k]:
                b = xgb.Booster({"nthread": 2})
                b.load_model(bytearray(raw))
                _C[k].append(b)
        _C.update({k: d[k] for k in ("find_threshold", "host_threshold")})
    return _C


def scores(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(gezegen sinyali puanı, yıldız puanı). Ölçülebilir olay yoksa ilk puan 0'dır."""
    m = load()
    x = d.reindex(columns=FEATURES).apply(pd.to_numeric, errors="coerce").astype(float)
    find = 1 - np.mean([b.inplace_predict(x)[:, 0] for b in m["find"]], axis=0)
    return find * T.measurable(d.delta_chi2, d.n_event_points), np.mean([b.inplace_predict(x) for b in m["host"]], axis=0)


def tiers(d: pd.DataFrame) -> np.ndarray:
    m, (p, h) = load(), scores(d)
    return np.where(p > m["find_threshold"], np.where(h > m["host_threshold"], T.BOUND, T.SIGNAL), T.NONE).astype(object)


def features(t, mag, err) -> dict | None:
    """Hazırlanmış eğriden öznitelikler. Oturtulamayan eğride None."""
    from astrai.microlens.features import extract, is_event
    from astrai.microlens.fit import fit_pspl_pair
    from astrai.microlens.schema import MLLightCurve
    from astrai.microlens.second import search
    from astrai.wide.flare_fit import flare_features
    from astrai.wide.shape import shape_features
    from astrai.wide.strong import longest_run
    lc = MLLightCurve("x", t, np.asarray(mag, float), np.asarray(err, float), np.full(len(t), "F146", dtype=object))
    fit, robust = fit_pspl_pair(lc, when=is_event)
    if fit is None:
        return None
    sec = search(lc, fit) if is_event(fit) else None
    return {**extract(lc, fit, robust=robust), **shape_features(lc.t, lc.mag, lc.mag_err, fit, sec.to_dict() if sec else None),
            **flare_features(lc.t, lc.mag, lc.mag_err), "delta_chi2": fit.delta_chi2, "run": longest_run(lc.t, lc.mag, lc.mag_err),
            "t0": fit.t0, "tE_gun": fit.tE}


def analyze(parquet: Path, event: str) -> dict:
    from astrai.microlens import cli
    from astrai.microlens.fit import _band_mask
    lc, info = v1_3.clean_curve(cli.load_curve(parquet, event))
    k = _band_mask(lc, None)
    r = features(lc.t[k], lc.mag[k], lc.mag_err[k])
    out = {"event_id": event, "surum": "v2.0 adayı", "hazirlik": info, "not": T.NOTICE}
    if r is None:
        return {**out, "aday": T.NONE, "neden": "eğri oturtulamadı"}
    d, m = pd.DataFrame([r]), load()
    p, h = scores(d)
    return {**out, "aday": str(tiers(d)[0]), "puan": round(float(p[0]), 4), "esik": round(m["find_threshold"], 4), "yildiz_puani": round(float(h[0]), 4),
            "yildiz_esigi": round(m["host_threshold"], 4), "t0": r["t0"], "tE_gun": r["tE_gun"]}


def files() -> list[Path]:
    a = T.REPO / "astrai"
    return [a / "wide" / f"{n}.py" for n in CODE] + [a / "microlens" / f"{n}.py" for n in ("features", "fit", "second")] + [MODEL, GOLDEN]


def changed() -> list[str]:
    old, new = json.loads(MANIFEST.read_text(encoding="utf-8"))["dosyalar"], {p.relative_to(T.REPO).as_posix(): v1.sha(p) for p in files()}
    return sorted(k for k in {*old, *new} if old.get(k) != new.get(k))


def self_test(tol: float = 1e-5) -> list[str]:
    try:
        g = json.loads(GOLDEN.read_text(encoding="utf-8"))
        s = scores(pd.DataFrame(g["X"], columns=g["columns"]))
        return [f"{n}: puanlar farklı (en büyük fark {d:.2e})" for n, d in zip(("bulucu", "yıldız"), (float(np.abs(a - np.array(b)).max()) for a, b in zip(s, g["p"])))
                if not d < tol]
    except Exception as e:  # noqa: BLE001
        return [f"açılamadı ({type(e).__name__}: {str(e)[:120]})"]


def main(argv=None) -> int:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", type=Path)
    ap.add_argument("--event")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.check:
        c, b = changed(), self_test()
        print("Sürüm 2.0 adayı dondurulduğu gibi." if not c else "Değişen dosyalar:\n" + "\n".join(c))
        print("Modeller bu bilgisayarda doğru çalışıyor." if not b else "Model sorunları:\n" + "\n".join(b))
        return int(bool(c or b))
    if not (a.parquet and a.event):
        ap.error("--parquet ve --event gerekir (ya da --check)")
    print(json.dumps(analyze(a.parquet, a.event), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
