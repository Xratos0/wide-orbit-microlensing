"""Sürüm 1.1: dondurulmuş geniş yörünge zinciri, tek girişten.

    python -X utf8 -m astrai.wide.v1 --parquet DOSYA --event OLAY           # bütün zincir
    python -X utf8 -m astrai.wide.v1 --check                                # dosyalar dondurulan hâlinde mi, modeller doğru çalışıyor mu

Sıra: `triage` -> `vet` -> `heavy` -> `flare` -> `strong` -> `finite`. Sonunda, yalnız BAĞLI GEZEGEN ADAYI'nda, `lensfit` çalışır ve bir işaret
koyar: `cift_yildiz_olabilir`. İşaret adayı silmez ve etiketi değiştirmez, çünkü eleyici olarak kör testte (test10) geniş yörünge ölçütünü
geçemedi. `lensfit` bir adayda 1-5 dakika sürebilir; `--hizli` atlar (işaret null olur).

1.0 ile 1.1 arasındaki tek fark model dosyalarının saklanma biçimidir (`portable.py`): 1.0 dosyaları Windows'ta açılmıyordu. Ağaçlar aynıdır.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from astrai.wide import finite as FI
from astrai.wide import triage as T

MANIFEST = T.REPO / "models" / "wide_v1_1.json"
GOLDEN = T.REPO / "models" / "wide_golden.json"           # örnek girdiler ve beklenen model puanları
CODE = ("triage", "vet", "shape", "heavy", "flare", "flare_fit", "strong", "finite", "lensfit", "portable", "v1")
BASE = ("classify", "features", "fit", "second")          # zincirin üstüne kurulduğu eski sistem
MODELS = ("microlens_xgb", "wide_triage", "wide_vet", "wide_heavy", "wide_flare")


def files() -> list[Path]:
    a = T.REPO / "astrai"
    return [a / "wide" / f"{n}.py" for n in CODE] + [a / "microlens" / f"{n}.py" for n in BASE] + [T.REPO / "models" / f"{n}.joblib" for n in MODELS] + [GOLDEN]


def sha(p: Path) -> str:
    b = p.read_bytes()
    return hashlib.sha256(b.replace(b"\r\n", b"\n") if p.suffix == ".py" else b).hexdigest()


def fingerprint() -> dict:
    return {p.relative_to(T.REPO).as_posix(): sha(p) for p in files()}


def changed() -> list[str]:
    """Dondurulan hâlinden farklı dosyalar (boşsa sürüm 1 bozulmamıştır)."""
    old, new = json.loads(MANIFEST.read_text(encoding="utf-8"))["dosyalar"], fingerprint()
    return sorted(k for k in {*old, *new} if old.get(k) != new.get(k))


def self_test(tol: float = 1e-5) -> list[str]:
    """Modelleri gerçekten yükler ve örnek girdilerde beklenen puanla karşılaştırır. Dönen: sorunlar (boşsa iyi)."""
    import joblib
    import pandas as pd

    from astrai.microlens import classify
    bad = []
    try:
        classify.load()
    except Exception as e:  # noqa: BLE001
        bad.append(f"microlens_xgb: açılamadı ({type(e).__name__}: {e})")
    for n, g in json.loads(GOLDEN.read_text(encoding="utf-8")).items():
        try:
            m = joblib.load(T.REPO / "models" / f"{n}.joblib")
            p = m.clf.predict_proba(pd.DataFrame(g["X"], columns=g["features"])[m.features].astype(float))[:, 1]
        except Exception as e:  # noqa: BLE001
            bad.append(f"{n}: açılamadı ({type(e).__name__}: {str(e)[:120]})")
            continue
        d = float(np.abs(p - np.array(g["p"])).max())
        if not d < tol:
            bad.append(f"{n}: puanlar farklı (en büyük fark {d:.2e})")
    return bad


def guesses(fit: dict, second: dict | None) -> list[tuple]:
    g, s = [(fit["t0"], fit["u0"], fit["tE"])], second or {}
    if s.get("t0") and s.get("tE"):
        g.append((s["t0"], s.get("u0") or 0.3, s["tE"]))
    return g


def followup(t, mag, err, tier: str, fit: dict, second: dict | None, fast: bool = False) -> dict:
    """Zincirin `strong` sonrası bölümü. fit, second: PSPL ve ikinci tepe çözümleri."""
    out = {"aday": str(tier), "cift_yildiz_olabilir": None}
    if tier != T.BOUND:
        return out
    out["aday"] = str(FI.apply([tier], [FI.espl_fit(t, mag, err, fit)])[0])
    if out["aday"] != T.BOUND or fast:
        return out
    from astrai.wide import lensfit as L
    r = L.classify(t, mag, err, guesses(fit, second))
    out["cift_yildiz_olabilir"] = L.is_star(r) if r["fit_ok"] else None      # model veriyi açıklamıyorsa karar yok
    out["mercek_modeli"] = {k: r[k] for k in ("q_planet", "q_star", "dchi", "red", "fit_ok")}
    return out


def analyze(parquet: Path, event: str, fast: bool = False) -> dict:
    from astrai.microlens import cli
    from astrai.microlens.features import is_event
    from astrai.microlens.fit import _band_mask, fit_pspl_pair
    from astrai.microlens.second import search
    from astrai.wide import strong
    r = strong.analyze(parquet, event)
    lc = cli.load_curve(parquet, event)
    m = _band_mask(lc, None)
    fit = fit_pspl_pair(lc, when=is_event)[0]
    second = search(lc, fit) if is_event(fit) else None
    t, mag, err = (np.asarray(x[m], float) for x in (lc.t, lc.mag, lc.mag_err))
    f = followup(t, mag, err, r["aday"], {"t0": fit.t0, "u0": fit.u0, "tE": fit.tE}, second.to_dict() if second else None, fast)
    return {**r, "besinci_basamak": r["aday"], **f, "surum": "v1.1"}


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
        print("Sürüm 1.1 dondurulduğu gibi." if not c else "Değişen dosyalar:\n" + "\n".join(c))
        print("Modeller bu bilgisayarda doğru çalışıyor." if not b else "Model sorunları:\n" + "\n".join(b))
        return int(bool(c or b))
    if not (a.parquet and a.event):
        ap.error("--parquet ve --event gerekir (ya da --check)")
    print(json.dumps(analyze(a.parquet, a.event, a.hizli), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
