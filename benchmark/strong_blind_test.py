"""Kısa sinyal şartının tek bakışlık kör testi (plan: docs/arastirma/2026-12-25-kisa-sinyal-sarti.md).

    python -X utf8 -m benchmark.strong_blind_test --freeze
    python -X utf8 -m benchmark.strong_blind_test --rows test7.jsonl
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
from astrai.wide import heavy as H
from astrai.wide import strong as S
from astrai.wide import triage as T
from benchmark.strong_rows import SETS, STARS, TARGETS
from benchmark.vet_blind_test import FILES, OUT, frame, sha

PLAN = T.REPO / "docs" / "arastirma" / "2026-12-25-kisa-sinyal-sarti.md"
FREEZE, RESULT = OUT / "test7_freeze.json", OUT / "test7_result.json"
EDGES = np.array([80, 120, 200, 400, 1000, 4000, np.inf])


def fingerprint() -> dict:
    b, w = T.REPO / "benchmark", T.REPO / "astrai" / "wide"
    more = [w / "heavy.py", H.MODEL, w / "flare.py", w / "flare_fit.py", F.MODEL, w / "strong.py", TARGETS, STARS, b / "strong_rows.py",
            b / "strong_blind_test.py", b / "flare_rows.py", b / "heavy_rows.py", b / "vet_binml_rows.py", b / "vet_blind_test.py", PLAN]
    return {p.relative_to(T.REPO).as_posix(): sha(p) for p in [*FILES, *more]}


def per_flare(x2, hit) -> float:
    """Parlaklık dağılımı N(>S) ~ 1/S iken (S² = Δχ²) parlama başına ortalama oran."""
    w = 1 / np.sqrt(EDGES[:-1]) - 1 / np.sqrt(EDGES[1:])
    k = np.digitize(x2, EDGES) - 1
    return float(sum(w[i] * hit[k == i].mean() for i in range(6) if (k == i).any()) / w.sum())


def boot(x2, hit, star, n=1000):
    rg, g = np.random.default_rng(0), [np.flatnonzero(star == s) for s in np.unique(star)]
    v = []
    for _ in range(n):
        i = np.concatenate([g[j] for j in rg.integers(0, len(g), len(g))])
        v.append(per_flare(x2[i], hit[i]))
    return [round(per_flare(x2, hit), 6), *(round(float(q), 6) for q in np.percentile(v, [2.5, 97.5]))]


def main(argv=None) -> None:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--rows", type=Path)
    a = ap.parse_args(argv)
    if RESULT.exists():
        sys.exit(f"Test zaten bir kez bakıldı: {RESULT}")
    if a.freeze:
        FREEZE.write_text(json.dumps(fingerprint(), indent=2), encoding="utf-8")
        return
    if json.loads(FREEZE.read_text(encoding="utf-8")) != fingerprint():
        sys.exit("Dondurulan dosyalar değişmiş, test durduruldu.")
    rows = [json.loads(x) for x in open(a.rows, encoding="utf-8")]
    tg = pd.read_csv(TARGETS)
    want = pd.Series([r["kind"] for r in rows if not r["event_id"].startswith("ev-")]).value_counts().to_dict()
    if {r["event_id"] for r in rows if r["event_id"].startswith("ev-")} != set(tg.event_id) or want != SETS:
        sys.exit(f"Olay kümesi plandakiyle aynı değil: {want}")
    bad = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    d, _, t = frame(rows)
    d = pd.concat([d, pd.DataFrame([r["flare"] for r in rows])], axis=1)
    t = F.apply(joblib.load(F.MODEL), d, H.apply(joblib.load(H.MODEL), d, t)[1])[1]
    run, dc = np.array([r["run"] for r in rows]), d.delta_chi2.to_numpy()
    u = S.apply(t, dc, run)
    before, after, bound = t == T.SIGNAL, u == T.SIGNAL, u == T.BOUND
    k, g = d.kind.to_numpy(), d.group.to_numpy()
    x2 = np.array([r["info"].get("dchi2", np.nan) for r in rows])
    tab = {}
    for n in ("tess", "flare"):
        m = k == n
        tab[n] = {"olay": int(m.sum()), "sinyal önce": int(before[m].sum()), "sinyal sonra": int(after[m].sum()), "bağlı": int(bound[m].sum()),
                  "parlama başına önce": boot(x2[m], before[m], g[m]), "parlama başına sonra": boot(x2[m], after[m], g[m]),
                  "parlama başına bağlı": boot(x2[m], bound[m], g[m])}
    m = k == "single"
    tab["single"] = {"olay": int(m.sum()), "sinyal önce": int(before[m].sum()), "sinyal sonra": int(after[m].sum()), "bağlı": int(bound[m].sum())}
    f = k == "free"
    w = d.event_id.map(tg.set_index("event_id").final_weight).to_numpy(float)
    pub = f & (dc >= S.MIN_DCHI2) & (run >= S.MIN_RUN)
    ci = lambda x, q: [round(v, 4) for v in T.group_ci(x[q], g[q])]  # noqa: E731
    tab["free"] = {"olay": int(f.sum()), "sinyal önce": int(before[f].sum()), "sinyal sonra": int(after[f].sum()), "yayın ölçütünü geçen": int(pub.sum()),
                   "geçenlerde aday oranı (sinyal ya da bağlı)": ci(after | bound, pub),
                   "geçenlerde ağırlıklı aday oranı": round(float(np.average((after | bound)[pub], weights=w[pub])), 4)}
    cut = lambda n: 1 - tab[n]["parlama başına sonra"][0] / tab[n]["parlama başına önce"][0]  # noqa: E731
    ok = {"1_tess": cut("tess") >= 0.60, "2_binml": cut("flare") >= 0.60, "3_serbest": tab["free"]["geçenlerde aday oranı (sinyal ya da bağlı)"][0] >= 0.60,
          "4_tek": after[k == "single"].mean() <= 0.01}
    res = {"gecti": {n: bool(v) for n, v in ok.items()}, "azalma": {n: round(cut(n), 3) for n in ("tess", "flare")},
           "hatali_olay": [[r["event_id"], r["error"]] for r in bad], "tablo": tab}
    RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
