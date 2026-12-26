import numpy as np

from astrai.wide import v1_2
from astrai.wide.prepare import prepare


def curve(seed=0, scatter=1.0):
    t = np.arange(0, 60, 0.0084)
    e = np.full(len(t), 0.02)
    return t, 20 + np.random.default_rng(seed).normal(0, 0.02 * scatter, len(t)), e


def test_clean_noise_is_left_alone():
    t, m, e = curve()
    a = prepare(t, m, e)
    assert a[3]["atilan"] <= 1 and a[3]["hata_olcegi"] < 1.05


def test_underestimated_errors_are_scaled_up_never_down():
    t, m, e = curve(1, 3.0)
    assert 2.8 < prepare(t, m, e)[3]["hata_olcegi"] < 3.2
    t, m, e = curve(1, 0.3)
    assert prepare(t, m, e)[3]["hata_olcegi"] == 1.0


def test_lonely_spikes_go_but_short_bump_stays():
    t, m, e = curve(2)
    m[[500, 2000, 4000]] -= 0.5                            # tek nokta fırlamaları
    m[5000:5006] -= np.array([0.15, 0.3, 0.45, 0.45, 0.3, 0.15])   # altı noktalık tepe (yaklaşık 1 saat)
    c = prepare(t, m, e)
    assert not np.isin(t[[500, 2000, 4000]], c[0]).any()
    assert np.isin(t[5000:5006], c[0]).all()


def test_candidate_version_is_frozen():
    assert v1_2.changed() == []
