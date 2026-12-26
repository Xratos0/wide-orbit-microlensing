"""Sürüm 1.3 adayı: `prepare2` + gerçek Roman gürültüsüyle yeniden eğitilmiş triage, vet, heavy ve flare modelleri. Sıra 1.2 ile aynıdır.

    python -X utf8 -m astrai.wide.v1_3 --parquet DOSYA --event OLAY [--hizli]
    python -X utf8 -m astrai.wide.v1_3 --check

1.2'nin hiçbir dosyası değişmez. Kör test (test12) geçilirse geçerli sürüm olur; o zamana kadar geçerli sürüm 1.2'dir.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from astrai.wide import flare as F
from astrai.wide import heavy as H
from astrai.wide import strong as S
from astrai.wide import triage as T
from astrai.wide import v1
from astrai.wide import vet as V
from astrai.wide.prepare2 import prepare

M = T.REPO / "models"
MANIFEST, GOLDEN = M / "wide_v1_3.json", M / "wide_v13_golden.json"
STAGES = {"triage": T, "vet": V, "heavy": H, "flare": F}
MODELS = {k: M / f"wide_{k}_v13.joblib" for k in STAGES}


def files() -> list[Path]:
    a = T.REPO / "astrai"
    return [a / "wide" / f"{n}.py" for n in (*v1.CODE, "prepare", "prepare2", "v1_3")] + [a / "microlens" / f"{n}.py" for n in v1.BASE] + [
        M / "microlens_xgb.joblib", *MODELS.values(), GOLDEN]


def changed() -> list[str]:
    old, new = json.loads(MANIFEST.read_text(encoding="utf-8"))["dosyalar"], {p.relative_to(T.REPO).as_posix(): v1.sha(p) for p in files()}
    return sorted(k for k in {*old, *new} if old.get(k) != new.get(k))


def self_test(tol: float = 1e-5) -> list[str]:
    bad = []
    for k, g in json.loads(GOLDEN.read_text(encoding="utf-8")).items():
        try:
            m = joblib.load(MODELS[k])
            d = float(np.abs(m.clf.predict_proba(pd.DataFrame(g["X"], columns=g["features"])[m.features].astype(float))[:, 1] - np.array(g["p"])).max())
            if not d < tol:
                bad.append(f"{k}: puanlar farklı (en büyük fark {d:.2e})")
        except Exception as e:  # noqa: BLE001
            bad.append(f"{k}: açılamadı ({type(e).__name__}: {str(e)[:120]})")
    return bad


def tiers(d: pd.DataFrame, run) -> np.ndarray:
    """Öznitelik tablosundan `finite` öncesi etiketler (toplu çalışma için)."""
    m = {k: joblib.load(p) for k, p in MODELS.items()}
    t = np.array(T.predict(m["triage"], d)[1], dtype=object)
    for k in ("vet", "heavy", "flare"):
        t = STAGES[k].apply(m[k], d, t)[1]
    return S.apply(t, d.delta_chi2.to_numpy(), np.asarray(run))


def clean_curve(lc):
    band, parts, info = lc.band.astype(str), [], {}
    for b in np.unique(band):
        g = band == b
        t, m, e, info[b] = prepare(lc.t[g], lc.mag[g], lc.mag_err[g])
        parts.append((t, m, e, np.full(len(t), b, dtype=object)))
    t, m, e, b = (np.concatenate(x) for x in zip(*parts))
    o = np.argsort(t, kind="stable")
    return dataclasses.replace(lc, t=t[o], mag=m[o], mag_err=e[o], band=b[o]), info


def analyze(parquet: Path, event: str, fast: bool = False) -> dict:
    from astrai.microlens import cli
    raw, info, old = cli.load_curve, {}, {k: s.MODEL for k, s in STAGES.items()}

    def load(p, e):
        lc, i = clean_curve(raw(p, e))
        info.update(i)
        return lc
    try:                                  # basamaklar eğriyi cli.load_curve'den, modeli kendi MODEL yolundan okur
        cli.load_curve = load
        for k, s in STAGES.items():
            s.MODEL = MODELS[k]
        r = v1.analyze(parquet, event, fast)
    finally:
        cli.load_curve = raw
        for k, s in STAGES.items():
            s.MODEL = old[k]
    return {**r, "hazirlik": info, "surum": "v1.3 adayı"}


def main(argv=None) -> int:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", type=Path)
    ap.add_argument("--event")
    ap.add_argument("--hizli", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.check:
        c, b = changed(), self_test()
        print("Sürüm 1.3 adayı dondurulduğu gibi." if not c else "Değişen dosyalar:\n" + "\n".join(c))
        print("Modeller bu bilgisayarda doğru çalışıyor." if not b else "Model sorunları:\n" + "\n".join(b))
        return int(bool(c or b))
    if not (a.parquet and a.event):
        ap.error("--parquet ve --event gerekir (ya da --check)")
    print(json.dumps(analyze(a.parquet, a.event, a.hizli), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
