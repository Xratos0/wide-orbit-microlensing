import json

import numpy as np

from astrai.microlens.fit import PSPLFit
from astrai.microlens.schema import MLLightCurve
from benchmark.microlens_binary_source import inject

BASE = PSPLFit(500.0, 0.3, 2.0, 0.9, 0.1, 0.0, 100.0, 100, True)


def test_injection_removes_the_old_event_and_keeps_the_flux_budget():
    t = np.arange(0.0, 72.0, 0.02)
    lc = MLLightCurve("ev-x", t, np.full(t.size, 22.0), np.full(t.size, 1e-3), np.full(t.size, "F146"))
    p = dict(tE=10.0, u1=0.5, u2=-0.4, t1=20.0, t2=55.0, ratio=1.0)
    out, weak, strong = inject(lc, BASE, p, np.random.default_rng(0))
    flux = 10 ** (-0.4 * (out.mag - 22.0))
    assert 50 < weak < strong
    # iki eşit kaynak 0,9'luk kaynak akısını paylaşır: tek kaynağın zirve artışı 0,45·(A − 1)
    a = (0.25 + 2) / np.sqrt(0.25 * 4.25)
    assert flux[np.argmin(np.abs(t - 20.0))] < 1.0 + 0.9 * (a - 1.0)
    assert flux.min() > 0.98


def test_recorded_events_are_simulated_not_test_events():
    rows = [json.loads(line) for line in open("benchmark/microlens_results/binary_source_dev.jsonl", encoding="utf-8")]
    assert len(rows) == 801 and all(r["event_id"].startswith("1l2s-") and r["split"] == "sim" for r in rows)
