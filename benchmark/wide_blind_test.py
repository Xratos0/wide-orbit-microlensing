"""Tek bakışlık kör test (test3): ikinci olay kuralı ve geniş yörünge katmanı aynı olaylarda.

    python -X utf8 -m benchmark.wide_blind_test --freeze             # 1. modeli ve kodu dondur (özetler dosyaya yazılır)
    python -X utf8 -m benchmark.wide_blind_test --run --workers 4    # 2. eğrileri indir ve fit et (kaldığı yerden sürer)
    python -X utf8 -m benchmark.wide_blind_test --final              # 3. TEK BAKIŞ: ölçütleri hesapla ve yaz

--run hiçbir ölçüt göstermez. --final bir kez çalışır: önce günlüğe satır yazar, sonuç dosyası varsa durur.
Eğriler diske kaydedilmez; indirme row group'lar hâlinde bellekten akar.

Ölçütler sonuç görülmeden yazıldı:
  Kural (docs/arastirma/2026-12-24-ikinci-olay-test-plani.md): s ≥ 2,5'te ANOMALİ ADAYI artışının %95 alt sınırı ≥ 0,05;
  tek merceklerde eklenen yanlış aday ≤ 0,005.
  Katman (docs/arastirma/2026-12-25-genis-yorunge-katmani.md): s ≥ 2,5'te aday oranının %95 alt sınırı ≥ 0,80;
  yıldız / kahverengi cüce merceklerde aday oranının üst sınırı ≤ 0,06.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from astrai.core.bench import append_jsonl, prune_jsonl
from astrai.microlens.features import FEATURE_VERSION
from astrai.microlens.vetting import MLStatus
from astrai.wide import triage as T

REPO = Path(__file__).resolve().parents[1]
TARGETS = REPO / "benchmark" / "microlens_targets_test3.csv"
TARGETS_SHA = "5efd22d8374527ac4d8007ffd69b2c00cfb599bb1cf611ccffaf8c807f629f81"
OUT = REPO / "benchmark" / "microlens_results"
ROWS, FREEZE, RESULT = OUT / "test3.jsonl", OUT / "test3_freeze.json", OUT / "test3_result.json"
LOG = REPO / "benchmark" / "microlens_dev_log.md"
BASE_MODEL = REPO / "models" / "microlens_xgb.joblib"
CODE = [REPO / "astrai" / "wide" / "triage.py", Path(__file__).resolve(), REPO / "astrai" / "core" / "bench.py",
        *(REPO / "astrai" / "microlens" / n for n in ("_kernel.py", "cadence.py", "classify.py", "features.py", "fit.py",
                                                      "schema.py", "second.py", "vetting.py")),
        *(REPO / "astrai" / "microlens" / "bench" / n for n in ("evaluate.py", "runner.py")),
        REPO / "astrai" / "microlens" / "data" / "rgespit.py"]
RULE_GAIN_MIN, RULE_FALSE_MAX = 0.05, 0.005
LAYER_RECALL_MIN, LAYER_STELLAR_MAX = 0.80, 0.06


def sha(path: Path) -> str:
    """Metin dosyalarında satır sonu farkı (Windows/Linux) özeti değiştirmesin."""
    b = Path(path).read_bytes()
    if Path(path).suffix in (".py", ".csv"):
        b = b.replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def fingerprint() -> dict:
    files = [*CODE, BASE_MODEL, T.MODEL, TARGETS]
    return {p.relative_to(REPO).as_posix(): sha(p) for p in files}


def check_frozen() -> None:
    if not FREEZE.exists():
        sys.exit("Önce --freeze çalıştırın.")
    old, now = json.loads(FREEZE.read_text(encoding="utf-8"))["files"], fingerprint()
    diff = sorted(k for k in old.keys() | now.keys() if old.get(k) != now.get(k))
    if diff:
        sys.exit("Dondurulan dosyalar değişmiş, test durduruldu:\n  " + "\n  ".join(diff))


def freeze() -> None:
    if ROWS.exists() or RESULT.exists():
        sys.exit("Test başlamış; dondurma artık değiştirilemez.")
    if sha(TARGETS) != TARGETS_SHA:
        sys.exit("Hedef listesi planda yazılı listeyle aynı değil.")
    m = joblib.load(T.MODEL)
    if not hasattr(m, "bound_threshold"):
        sys.exit("models/wide_triage.joblib eski sürüm. Önce: python -X utf8 -m astrai.wide.triage --train")
    OUT.mkdir(parents=True, exist_ok=True)
    FREEZE.write_text(json.dumps({"utc": _now(), "files": fingerprint(), "threshold": m.threshold,
                                  "bound_threshold": m.bound_threshold}, indent=2), encoding="utf-8")
    print(f"Donduruldu: {FREEZE}")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")


def _work(a) -> dict:
    from astrai.microlens.bench import runner
    lc, eid, cls = a
    t0 = time.perf_counter()
    try:
        cut, err = runner._cut(lc), None
    except Exception as e:  # noqa: BLE001 - tek olay koşuyu düşürmesin
        cut, err = None, f"{type(e).__name__}: {e}"
    return {"event_id": eid, "split": "test3", "truth_cls": cls, "group": eid, "cuts": {"full": cut}, "error": err,
            "runtime_s": time.perf_counter() - t0, "feat_version": FEATURE_VERSION}


def run(workers: int) -> None:
    check_frozen()
    if RESULT.exists():
        sys.exit("Sonuç zaten yazılmış.")
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    from astrai.microlens.data import rgespit as R
    t = pd.read_csv(TARGETS)
    done = prune_jsonl(ROWS, key="event_id")
    t = t[~t.event_id.isin(done)]
    print(f"{len(done)} olay hazır, {len(t)} olay kaldı.")
    if t.empty:
        return
    raw, key = T.META.parent, R.COLUMN_MAP["obs"]["event_key"]
    meta = pq.read_table(T.META, columns=R.META_COLUMNS).to_pandas()
    pool = R.select_events(meta, 10**12, 0)
    mkey = R.COLUMN_MAP["meta"]["event_key"]
    sel = pool[pool[mkey].isin(set(t.rgespit_event_id))].set_index(mkey, drop=False)
    if len(sel) != len(t):
        sys.exit(f"Meta tablosunda {len(t) - len(sel)} hedef bulunamadı.")
    ep = pq.read_table(raw / R.EPOCH_FILE, columns=["epoch_id", "bjd"]).to_pandas()
    bjd = np.full(int(ep.epoch_id.max()) + 1, np.nan)
    bjd[ep.epoch_id.to_numpy()] = ep.bjd.to_numpy()
    fs, path = HfFileSystem(), R._hf_path(R.REPO_ML, R.REVISION, R.OBS_FILE)
    md, _ = R._read_footer(fs, path)
    wanted = R.locate_row_groups(sel[mkey], *R._rg_stats(md, key))
    print(f"İndirilecek: {R._planned_bytes(md, wanted, R.OBS_COLUMNS) / 1e9:.1f} GB")
    n, start = [0], time.time()
    with mp.get_context("spawn").Pool(workers) as p:
        def on_events(tbl, ids):
            obs = tbl.to_pandas()
            obs["bjd"] = bjd[obs["epoch_id"].to_numpy()]
            lcs, labels = R.to_internal(obs, sel.loc[ids].reset_index(drop=True))
            jobs = [(lc, lb.event_id, lb.cls.value) for lc, lb in zip(lcs, labels)]
            for row in p.imap_unordered(_work, jobs):
                append_jsonl(ROWS, row)
                n[0] += 1
            left = (time.time() - start) / n[0] * (len(t) - n[0]) / 60
            print(f"{n[0]}/{len(t)} olay, kalan ~{left:.0f} dk", flush=True)
        R._stream_fetch(fs, path, md, wanted, R.OBS_COLUMNS, key, on_events, workers=4, batch=4)


def _gain(before, after, seed: int = 0, n_boot: int = 4000):
    d = np.asarray(after, float) - np.asarray(before, float)
    i = np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))
    lo, hi = np.percentile(d[i].mean(1), [2.5, 97.5])
    return [round(float(v), 4) for v in (d.mean(), lo, hi)]


def score(rows: list[dict], truth: pd.DataFrame, base, wide) -> dict:
    """rows: test satırları; truth: event_id, Lens_Mass, s, final_weight."""
    d = T._table(rows, base)
    no2 = [{**r, "cuts": {"full": {**r["cuts"]["full"], "second": None}}} for r in rows]
    before = T._table(no2, base).status_full
    d = d.merge(truth, on="event_id", how="left")
    d["kind"] = [T.kind_of(c, x) for c, x in zip(d.truth_cls, d.Lens_Mass)]
    an, short = MLStatus.ANOMALY.tr, MLStatus.SHORT_EVENT.tr
    a0, a1 = (before == an).to_numpy(), (d.status_full == an).to_numpy()
    tiers = np.array(T.predict(wide, d)[1])
    cand = np.isin(tiers, T.CANDIDATES)
    sl, pl, s = (d.truth_cls == "single_lens").to_numpy(), (d.kind == "planet").to_numpy(), d.s.to_numpy(float)
    wide_k, close_k = pl & (s >= 2.5), pl & (s < 2.5)
    ci = lambda x, k: [round(v, 4) for v in T.group_ci(x[k], d.event_id.to_numpy()[k])]  # noqa: E731
    sets = {"s>=2.5": wide_k, "2.5<=s<5": wide_k & (s < 5), "s>=5": pl & (s >= 5), "s<2.5": close_k,
            "serbest": (d.kind == "free").to_numpy(), "yildiz": (d.kind == "stellar").to_numpy()}
    gain, false = _gain(a0[wide_k], a1[wide_k]), float((a1 & ~a0)[sl].mean())
    layer, star = ci(cand, wide_k), ci(cand, sets["yildiz"])
    w = d.final_weight.to_numpy(float)
    return {"n": len(d), "kural": {"kazanc_s>=2.5": gain, "tek_mercekte_eklenen_yanlis": round(false, 5),
                                   "gecti": bool(gain[1] >= RULE_GAIN_MIN and false <= RULE_FALSE_MAX)},
            "katman": {"aday_s>=2.5": layer, "aday_yildiz": star,
                       "gecti": bool(layer[1] >= LAYER_RECALL_MIN and star[2] <= LAYER_STELLAR_MAX)},
            "tablo": {k: {"olay": int(m.sum()), "anomali_kuralsiz": ci(a0, m), "anomali_kuralli": ci(a1, m),
                          "anomali_ya_da_kisa": ci(a1 | (d.status_full == short).to_numpy(), m), "katman": ci(cand, m)}
                      for k, m in sets.items() if m.any()},
            "agirlikli_s>=2.5": round(float(np.average(cand[wide_k], weights=w[wide_k])), 4)}


def final() -> None:
    check_frozen()
    if RESULT.exists():
        sys.exit(f"Test zaten bir kez bakıldı: {RESULT}")
    if not ROWS.exists():
        sys.exit("Henüz fit edilmiş olay yok. Önce --run çalıştırın.")
    from astrai.microlens import classify
    from astrai.microlens.bench.evaluate import load_rows
    t, rows = pd.read_csv(TARGETS), load_rows([ROWS])
    bad = [r["event_id"] for r in rows if r["error"] is not None or not r["cuts"].get("full")]
    if {r["event_id"] for r in rows} != set(t.event_id) or bad:
        sys.exit(f"Eksik ya da hatalı olay var ({len(rows)}/{len(t)}, hatalı {len(bad)}). --run komutunu yineleyin.")
    import pyarrow.parquet as pq
    meta = pq.read_table(T.META, columns=["name", "Lens_Mass"]).to_pandas()
    meta["event_id"] = ["ev-" + hashlib.sha1(n.encode()).hexdigest()[:16] for n in meta.pop("name")]
    truth = t[["event_id", "s", "final_weight"]].merge(meta, on="event_id", how="left")
    base, wide = classify.load(BASE_MODEL), joblib.load(T.MODEL)
    with open(LOG, "a", encoding="utf-8") as f:  # bakış, sonuç hesaplanmadan kaydedilir
        f.write(f"- {_now()} split=test3 (ikinci olay kuralı + geniş yörünge katmanı) n={len(rows)} "
                f"satır sha256={sha(ROWS)} dondurma sha256={sha(FREEZE)}\n")
    res = score(rows, truth, base, wide)
    RESULT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


def main(argv=None) -> None:
    from astrai.microlens.console import utf8_console
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    for n in ("freeze", "run", "final"):
        g.add_argument(f"--{n}", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    if a.freeze:
        freeze()
    elif a.run:
        run(a.workers)
    else:
        final()


if __name__ == "__main__":
    main()
