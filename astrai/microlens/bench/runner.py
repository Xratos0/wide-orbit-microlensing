"""Ağır geçiş: her olay için fit_pspl + dayanıklı fit + extract, dört kesitte. Model yok.

Kesitler: full (tüm eğri), m5 / 0 / p5 (t0_gerçek + {-5, 0, +5} gün; yalnızca değerlendirme için
kesit zamanı seçer, fite girmez). Eğitim bölümü yalnız `full`. < 20 noktalı kesit None.
Gerçek t0'ı olmayan olaylarda (yanlış pozitifler) yalnız `full` hesaplanır.
Statü ve olasılık burada hesaplanmaz; bkz. evaluate.py. Her olay tek satır JSONL; satır
`feat_version` taşır (features.FEATURE_VERSION). `fit` alanı standart fittir (statü kuralları onu
okur); dayanıklı fit yalnız özniteliklere girer. `robust` alanı dayanıklı fitin durumunu yazar
(meta veri, öznitelik değil; geri düşme oranı ölçülebilsin diye): computed (olay dışı kesitte
atlanır), converged, usable, tE, at_bound, chi2 ve robust_used (sürüm 2 alanları ondan mı).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from astrai.core.bench import append_jsonl, prune_jsonl
from astrai.microlens import _kernel
from astrai.microlens.cadence import truncate
from astrai.microlens.console import utf8_console
from astrai.microlens.features import FEATURE_VERSION, _usable, extract, is_event, robust_used
from astrai.microlens.fit import PSPLFit, fit_pspl_pair
from astrai.microlens.schema import MLLabel, MLLightCurve
from astrai.microlens.second import find_second

MIN_CUT_POINTS = 20
CUT_OFFSETS = {"m5": -5.0, "0": 0.0, "p5": 5.0}
CUT_NAMES = ("full", *CUT_OFFSETS)
MAX_CONSECUTIVE_BREAKS = 3  # art arda bu kadar olay işçi sürecini düşürürse koşu durur
FIT_FIELDS = ("t0", "u0", "tE", "fs", "fb", "chi2", "chi2_flat", "dof", "converged", "at_bound")


def _fit_dict(fit: PSPLFit) -> dict:
    d = {k: getattr(fit, k) for k in FIT_FIELDS}
    for k in ("converged", "at_bound"):
        d[k] = bool(d[k])
    d["dof"] = int(d["dof"])
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()}


def _cut(lc: MLLightCurve) -> dict | None:
    if len(lc.t) < MIN_CUT_POINTS:
        return None
    fit, robust = fit_pspl_pair(lc, when=is_event)   # olay dışı kesitte dayanıklı fit atlanır
    feats = extract(lc, fit, robust=robust)
    second = find_second(lc, fit) if is_event(fit) else None
    return {"fit": _fit_dict(fit), "feats": {k: float(v) for k, v in feats.items()},
            "robust": _robust_dict(fit, robust), "second": second.to_dict() if second else None}


def _num(x) -> float | None:
    """Sonlu değilse None (satır geçerli JSON kalsın)."""
    return float(x) if x is not None and math.isfinite(float(x)) else None


def _robust_dict(fit: PSPLFit, robust: PSPLFit | None) -> dict:
    if robust is None:
        return {"computed": False, "converged": False, "usable": False, "tE": None,
                "at_bound": None, "chi2": None, "robust_used": False}
    return {"computed": True, "converged": bool(robust.converged), "usable": bool(_usable(robust)),
            "tE": _num(robust.tE), "at_bound": bool(robust.at_bound), "chi2": _num(robust.chi2),
            "robust_used": bool(robust_used(fit, robust))}


def run_event(lc: MLLightCurve, label: MLLabel, split: str, group: str | None = None) -> dict:
    """Bir olayın ağır satırı. Hata yakalanır, `error`a yazılır (prune_jsonl yeniden dener)."""
    t_start = time.perf_counter()
    cuts: dict = {}
    error = None
    try:
        cuts["full"] = _cut(lc)
        t0 = label.t0
        if split != "train" and t0 is not None and math.isfinite(t0):
            for name, dt in CUT_OFFSETS.items():
                cuts[name] = _cut(truncate(lc, t0 + dt))
        elif split != "train":
            cuts.update({name: None for name in CUT_OFFSETS})
    except Exception as e:  # noqa: BLE001 - tek olay tüm koşuyu düşürmesin
        cuts, error = {}, f"{type(e).__name__}: {e}"
    return {"event_id": label.event_id, "split": split, "truth_cls": label.cls.value, "group": group,
            "cuts": cuts, "runtime_s": time.perf_counter() - t_start, "error": error,
            "feat_version": FEATURE_VERSION}


def _work(args) -> dict:
    return run_event(*args)


def _error_row(eid: str, split: str, err: Exception, truth_cls: str | None = None,
               group: str | None = None) -> dict:
    return {"event_id": eid, "split": split, "truth_cls": truth_cls, "group": group, "cuts": {},
            "runtime_s": None, "error": f"{type(err).__name__}: {err}", "feat_version": FEATURE_VERSION}


class WorkersKeepDying(RuntimeError):
    """İşçi süreçleri olaydan bağımsız olarak düşüyor (ör. bellek yetmiyor): koşuyu sürdürmek anlamsız."""


@dataclass
class _Job:
    args: tuple  # (lc, label, split, group); havuz çökerse yeniden gönderilir
    future: Future | None = None


class _Pool:
    """İşçi süreci ölünce (ör. bellek yetersizliği) takılmayan sıralı havuz.

    multiprocessing.Pool ölen işçinin görevini hiç tamamlamaz ve get() sonsuza dek bekler.
    ProcessPoolExecutor ise o anda bekleyen tüm görevleri BrokenProcessPool ile düşürür; hangi
    olayın işçiyi öldürdüğü belli olmaz. Bu yüzden çökmede bitmemiş olaylar yeni havuzda tek tek
    koşulur: hata satırı yalnız tek başınayken de havuzu düşüren olaya yazılır."""

    def __init__(self, workers: int, write):
        self.workers, self.write = workers, write
        self.pending: deque[_Job] = deque()
        self.breaks = 0  # art arda, tek başına havuzu düşüren olay sayısı
        self.ex = ProcessPoolExecutor(workers)

    def submit(self, args: tuple) -> None:
        job = _Job(args)
        try:
            job.future = self.ex.submit(_work, args)
        except BrokenProcessPool:  # havuz, sonuç beklenmezken çökmüş
            self._recover()
            self._resubmit(job)
        self.pending.append(job)

    def _resubmit(self, job: _Job) -> None:
        """Bekleyen işi olmayan havuza verir. İşçi iki iş arasında ölmüşse submit'in kendisi düşer: olay hiç
        başlamamıştır, bu yüzden hata satırı yazılmaz ve çökme sayılmaz; yeni havuzda yeniden verilir."""
        for _ in range(MAX_CONSECUTIVE_BREAKS):
            try:
                job.future = self.ex.submit(_work, job.args)
                return
            except BrokenProcessPool:
                self._renew()
        raise WorkersKeepDying(f"İşçi süreci art arda {MAX_CONSECUTIVE_BREAKS} kez iş almadan sonlandı (ör. bellek "
                               "yetersiz). Koşu durduruldu; daha az --workers ile aynı komut kaldığı yerden devam "
                               "eder.")

    def drain(self, n_keep: int) -> None:
        while len(self.pending) > n_keep:
            job = self.pending[0]
            try:
                self._write_result(job)
            except BrokenProcessPool:
                self._recover()
            else:
                self.pending.popleft()

    def _write_result(self, job: _Job) -> None:
        """Olayın satırını yazar; havuz çökmüşse BrokenProcessPool fırlatır (satır yazılmaz)."""
        try:
            row = job.future.result()
        except BrokenProcessPool:
            raise
        except Exception as e:  # noqa: BLE001 - işçide yakalanmayan Python hatası
            row = _job_error(job, e)
        self.write(row)
        self.breaks = 0

    def _renew(self) -> None:
        self.ex.shutdown(wait=False, cancel_futures=True)
        self.ex = ProcessPoolExecutor(self.workers)

    def _recover(self) -> None:
        jobs, self.pending = self.pending, deque()
        print(f"UYARI: işçi süreci beklenmedik şekilde sonlandı; {len(jobs)} bekleyen olay tek tek "
              "yeniden deneniyor.", file=sys.stderr)
        redo = []
        for job in jobs:  # önce çökmeden önce bitenler
            try:
                self._write_result(job)
            except BrokenProcessPool:
                redo.append(job)
        self._renew()
        for job in redo:
            self._resubmit(job)
            try:
                self._write_result(job)
            except BrokenProcessPool as e:
                self.write(_job_error(job, e))
                self.breaks += 1
                if self.breaks >= MAX_CONSECUTIVE_BREAKS:
                    raise WorkersKeepDying(
                        f"İşçi süreci art arda {self.breaks} olayda sonlandı (ör. bellek yetersiz). "
                        "Koşu durduruldu; daha az --workers ile aynı komut kaldığı yerden devam eder."
                    ) from e
                self._renew()

    def close(self, ok: bool) -> None:
        self.ex.shutdown(wait=ok, cancel_futures=not ok)


def _job_error(job: _Job, err: Exception) -> dict:
    _, label, split, group = job.args
    return _error_row(label.event_id, split, err, truth_cls=label.cls.value, group=group)


def run_events(events, meta: dict[str, tuple[str, str]], out: Path, workers: int = 1,
               limit: int | None = None) -> int:
    """`events`: (MLLightCurve, MLLabel) akışı; `meta`: event_id → (split, grup) yalnızca koşulacaklar.

    Çıktıda tamamlanmış olaylar atlanır (hatalı satırlar silinip yeniden denenir). Bellekte en çok
    ~2×workers eğri bulunur. Bu koşuda yazılan satır sayısını döndürür. İşçi süreçleri art arda
    düşerse WorkersKeepDying fırlatır (o ana kadarki satırlar yazılmıştır)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    todo = set(meta) - prune_jsonl(out, key="event_id")
    written = 0

    def write(row: dict) -> None:
        nonlocal written
        append_jsonl(out, row)
        written += 1

    pool = None
    if workers > 1 and todo:
        _kernel.warm_up()  # işçiler aynı çekirdeği aynı anda derlemesin, önbellekten okusun
        pool = _Pool(workers, write)
    ok = False
    try:
        for lc, label in events:
            n_open = len(pool.pending) if pool else 0
            if not todo or (limit is not None and written + n_open >= limit):
                break
            if label.event_id not in todo:
                continue
            todo.discard(label.event_id)
            split, group = meta[label.event_id]
            if pool:
                pool.submit((lc, label, split, group))
                pool.drain(2 * workers)
            else:
                write(run_event(lc, label, split, group))
        if pool:
            pool.drain(0)
        ok = True
    finally:
        if pool:
            pool.close(ok)
    return written


def _existing_rows(out: Path) -> list[dict]:
    """Çıktıdaki geçerli JSON satırları (yırtık satır atlanır)."""
    if not Path(out).exists():
        return []
    rows = []
    with open(out, "rb") as f:  # bkz. prune_jsonl: satır çok baytlı bir karakterin ortasında kesilmiş olabilir
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and "event_id" in row:
                rows.append(row)
    return rows


def _refuse_old_version(out: Path) -> None:
    """prune_jsonl feat_version'a bakmaz: eski sürüm satırları bitmiş sayılır, dosya karışırdı."""
    old = {r.get("feat_version", 1) for r in _existing_rows(out) if r.get("error") is None}
    if old - {FEATURE_VERSION}:
        sys.exit(f"{out}: öznitelik sürümü {sorted(old, key=str)} satırları var, kod sürüm "
                 f"{FEATURE_VERSION} üretiyor. Dosya değiştirilmedi; --out için yeni bir yol verin.")
    if any("second" not in c for r in _existing_rows(out) for c in (r.get("cuts") or {}).values() if c):
        sys.exit(f"{out}: ikinci olay aramasından önceki satırlar var; aynı dosyada iki kural karışırdı. "
                 "Dosya değiştirilmedi; --out için yeni bir yol verin.")


def iter_events(n_per_class: int, n_fp: int, seed: int, cache_dir: Path):
    """Önbellekteki ML ve FP olaylarını tek tek verir (cache_dir uçtan uca geçer)."""
    from astrai.microlens.data import rgespit
    yield from rgespit.iter_subset(n_per_class, seed, cache_dir=cache_dir)
    yield from rgespit.iter_false_positives(n_fp, seed, cache_dir=cache_dir)


def main(argv=None) -> None:
    utf8_console()
    ap = argparse.ArgumentParser(description="Kör benchmark ağır geçişi (kaldığı yerden devam eder).")
    ap.add_argument("--targets", type=Path, default=Path("benchmark/microlens_targets.csv"))
    ap.add_argument("--split", choices=["all", "train", "dev", "test", "ext2018"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--cache-dir", type=Path, default=Path("data/microlens/cache"))
    ap.add_argument("--n-per-class", type=int, default=1500)
    ap.add_argument("--n-fp", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0, help="altküme tohumu")
    ap.add_argument("--limit", type=int, default=None, help="bu koşuda en çok K olay")
    a = ap.parse_args(argv)

    if a.split == "ext2018":
        from astrai.microlens.data import challenge2018
        lcs, labels = challenge2018.load()
        meta = {lb.event_id: ("ext2018", "ext2018") for lb in labels}
        events = iter(zip(lcs, labels))
    else:
        import pandas as pd  # yalnız burada: işçi süreçleri yüklemesin

        t = pd.read_csv(a.targets)
        if a.split != "all":
            t = t[t.split == a.split]
        meta = {r.event_id: (r.split, r.group) for r in t.itertuples()}
        events = iter_events(a.n_per_class, a.n_fp, a.seed, a.cache_dir)
    _refuse_old_version(a.out)
    t_wall = time.perf_counter()
    try:
        n = run_events(events, meta, a.out, workers=a.workers, limit=a.limit)
    except WorkersKeepDying as e:
        sys.exit(f"Hata: {e}")
    print(f"{n} olay yazildi, {time.perf_counter() - t_wall:.1f} s -> {a.out}")
    if a.limit is None:
        missing = set(meta) - {r["event_id"] for r in _existing_rows(a.out)}
        if missing:
            sys.exit(f"UYARI: {len(missing)} hedef olay önbellekte bulunamadı (--n-per-class "
                     f"{a.n_per_class}, --n-fp {a.n_fp}, --seed {a.seed}, --cache-dir {a.cache_dir}). "
                     "Ayarlar hedef tablosunu üreten select komutuyla aynı olmalı.")


if __name__ == "__main__":
    main()
