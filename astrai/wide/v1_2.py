"""Sürüm 1.2 adayı: `prepare` (hata ölçekleme + tek nokta temizliği) + sürüm 1.1. Modeller ve eşikler 1.1 ile aynıdır.

    python -X utf8 -m astrai.wide.v1_2 --parquet DOSYA --event OLAY [--hizli]
    python -X utf8 -m astrai.wide.v1_2 --check

Gerçek Roman gürültüsündeki kör test (test11) geçilirse 1.1'in yerini alır; o zamana kadar geçerli sürüm 1.1'dir.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

from astrai.wide import triage as T
from astrai.wide import v1
from astrai.wide.prepare import prepare

MANIFEST = T.REPO / "models" / "wide_v1_2.json"


def files() -> list[Path]:
    return [*v1.files(), v1.MANIFEST, T.REPO / "astrai" / "wide" / "prepare.py", T.REPO / "astrai" / "wide" / "v1_2.py"]


def fingerprint() -> dict:
    return {p.relative_to(T.REPO).as_posix(): v1.sha(p) for p in files()}


def changed() -> list[str]:
    old, new = json.loads(MANIFEST.read_text(encoding="utf-8"))["dosyalar"], fingerprint()
    return sorted(k for k in {*old, *new} if old.get(k) != new.get(k))


def clean_curve(lc):
    """Her bandı ayrı temizler. Dönen: yeni eğri, bant başına özet."""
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
    raw, info = cli.load_curve, {}

    def load(p, e):
        lc, i = clean_curve(raw(p, e))
        info.update(i)
        return lc
    cli.load_curve = load                 # basamakların hepsi eğriyi buradan okur
    try:
        r = v1.analyze(parquet, event, fast)
    finally:
        cli.load_curve = raw
    return {**r, "hazirlik": info, "surum": "v1.2 adayı"}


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
        c, b = changed(), v1.self_test()
        print("Sürüm 1.2 adayı dondurulduğu gibi." if not c else "Değişen dosyalar:\n" + "\n".join(c))
        print("Modeller bu bilgisayarda doğru çalışıyor." if not b else "Model sorunları:\n" + "\n".join(b))
        return int(bool(c or b))
    if not (a.parquet and a.event):
        ap.error("--parquet ve --event gerekir (ya da --check)")
    print(json.dumps(analyze(a.parquet, a.event, a.hizli), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
