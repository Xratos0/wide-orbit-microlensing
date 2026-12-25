import numpy as np

from astrai.wide import strong as S
from astrai.wide import triage as T


def _curve(bright, n=400):
    t = np.arange(n) * 12.1 / 1440
    f = np.ones(n)
    f[list(bright)] = 1.1
    return t, 22 - 2.5 * np.log10(f), np.full(n, 0.01)


def test_run_counts_only_consecutive_points():
    assert S.longest_run(*_curve(range(100, 107))) == 7
    assert S.longest_run(*_curve([100, 101, 103, 104, 105])) == 3
    assert S.longest_run(*_curve([])) == 0


def test_run_is_broken_by_a_long_gap_and_ignores_input_order():
    t, m, e = _curve(range(100, 108))
    t[104:] += 1.0
    assert S.longest_run(t, m, e) == 4
    p = np.random.default_rng(0).permutation(len(t))
    assert S.longest_run(t[p], m[p], e[p]) == 4


def test_apply_needs_both_conditions_and_only_touches_signal():
    t = S.apply([T.SIGNAL, T.SIGNAL, T.SIGNAL, T.BOUND, T.NONE], [300, 299, 900, 10, 10], [6, 20, 5, 0, 0])
    assert t.tolist() == [T.SIGNAL, S.WEAK, S.WEAK, T.BOUND, T.NONE]
    assert S.WEAK not in T.CANDIDATES
