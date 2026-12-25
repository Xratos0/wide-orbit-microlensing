"""Dış test: 2018 WFIRST/Roman veri yarışması (plan: docs/arastirma/2026-12-25-dis-test-2018-plani.md).

    git clone https://github.com/microlensing-data-challenge/data-challenge-1.git <klasör>
    tar xzf <klasör>/lc.tar.gz -C <klasör>
    python -X utf8 -m benchmark.wide_external_2018 --data <klasör> --workers 4

Sonuç dosyası varsa yeniden hesaplamaz. Model ve kod test3 dondurmasıyla karşılaştırılır.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from astrai.microlens import classify
from astrai.microlens.features import FEATURE_VERSION
from astrai.microlens.schema import MLLightCurve
from astrai.microlens.vetting import MLStatus
from astrai.wide import triage as T
from benchmark.wide_blind_test import OUT, check_frozen

ROWS, RESULT = OUT / "external_2018.jsonl", OUT / "external_2018_result.json"
TYPES = {"dccv": "cv", "ombin": "cift_yildiz", "omcassan": "bagli_gezegen"}
LIMITS = {"gezegen": 0.70, "cv": 0.10, "yildiz": 0.10}


def read_truth(master: Path) -> pd.DataFrame:
    """Sütunlar: Answers/wfirstColumnNumbers.txt ve additional_columns.txt."""
    out = []
    for line in master.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        a = line.split()
        kind = re.search(r"\b(dccv|ombin|omcassan|dcnormffp)_\d+_\d+_\d+\b", line).group(1)
        mp_, q, s, te = float(a[42]), float(a[46]), float(a[47]), float(a[33])
        label = TYPES.get(kind) or ("serbest_gezegen" if mp_ < T.PLANET_MASS_MAX else "yildiz")
        out.append({"event_id": f"dc18-{int(a[-1]):03d}", "no": int(a[-1]), "kind": label, "q": q, "s": s, "tE": te,
                    "dchi2_truth": float(a[75])})
    return pd.DataFrame(out).sort_values("no").reset_index(drop=True)


def read_curve(folder: Path, no: int) -> MLLightCurve:
    parts = []
    for name, band in (("W149", "F146"), ("Z087", "F087")):
        x = np.loadtxt(folder / f"ulwdc1_{no:03d}_{name}.txt")
        parts.append((x[:, 0] - 2450000.0, x[:, 1], x[:, 2], np.full(len(x), band, dtype=object)))
    return MLLightCurve(f"dc18-{no:03d}", *(np.concatenate(c) for c in zip(*parts)))


def _work(a) -> dict:
    from astrai.microlens.bench import runner
    folder, no = a
    try:
        cut, err = runner._cut(read_curve(folder, no)), None
    except Exception as e:  # noqa: BLE001
        cut, err = None, f"{type(e).__name__}: {e}"
    # truth_cls yalnız tablo biçimi için; gerçek sınıf ayrı tutulur ve modele girmez
    return {"event_id": f"dc18-{no:03d}", "split": "ext2018", "truth_cls": "single_lens", "group": f"dc18-{no:03d}",
            "error": err, "feat_version": FEATURE_VERSION, "cuts": {"full": cut}}


def score(rows: list[dict], truth: pd.DataFrame) -> dict:
    d = T._table(rows, classify.load()).merge(truth, on="event_id")
    tiers = np.array(T.predict(joblib.load(T.MODEL), d)[1])
    cand = np.isin(tiers, T.CANDIDATES)
    k = d.kind.to_numpy()
    planet = np.isin(k, ["bagli_gezegen", "serbest_gezegen"])
    sets = {"gezegen": planet, **{n: k == n for n in ("bagli_gezegen", "serbest_gezegen", "yildiz", "cift_yildiz", "cv")}}
    ci = lambda x, m: [round(v, 3) for v in T.group_ci(x[m], d.event_id.to_numpy()[m])]  # noqa: E731
    old = (d.status_full == MLStatus.ANOMALY.tr).to_numpy()
    res = {n: {"olay": int(m.sum()), "aday": ci(cand, m), "eski_anomali": ci(old, m),
               "basamak": pd.Series(tiers[m]).value_counts().to_dict(),
               "eski_statu": d.status_full[m].value_counts().to_dict()} for n, m in sets.items()}
    ok = {"gezegen": res["gezegen"]["aday"][0] >= LIMITS["gezegen"], "cv": res["cv"]["aday"][0] <= LIMITS["cv"],
          "yildiz": res["yildiz"]["aday"][0] <= LIMITS["yildiz"]}
    return {"n": len(d), "gecti": {a: bool(b) for a, b in ok.items()}, "siniflar": res}


def main(argv=None) -> None:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    check_frozen()
    if RESULT.exists():
        sys.exit(f"Bu test zaten yapıldı: {RESULT}")
    truth = read_truth(a.data / "Answers" / "master_file.txt")
    with mp.get_context("spawn").Pool(a.workers) as p:
        rows = list(p.imap(_work, [(a.data / "lc", int(n)) for n in truth.no], chunksize=4))
    bad = [r["event_id"] for r in rows if r["error"] or not r["cuts"]["full"]]
    if bad:
        sys.exit(f"İşlenemeyen olaylar: {bad[:5]} (toplam {len(bad)}); sonuç hesaplanmadı.")
    ROWS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    res = score(rows, truth)
    RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
