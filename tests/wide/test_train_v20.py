import numpy as np
import pytest

from astrai.wide import v2_0 as W
from benchmark import train_v20 as B


@pytest.fixture(scope="module")
def d():
    return B.table()


def test_table_is_the_frozen_training_set(d):
    assert len(d) == 34746 and int(d.new.sum()) == 17711
    assert set(W.FEATURES) <= set(d.columns)
    z, y, _ = B.host_rows(d)
    assert z.sum() == 7658 and d[z & (d.kind == "planet").to_numpy()].host_dchi2.notna().all()


def test_weights_are_balanced(d):
    w, pos, ml = B.weights(d), B.target(d) > 0, (d.src == "ml").to_numpy()
    assert np.allclose([w[a & b].sum() for a in (ml, ~ml) for b in (pos, ~pos)], len(d) / 4)


def test_refuses_to_write_into_models():
    with pytest.raises(SystemExit):
        B.main(["--out", str(W.MODEL.parent)])
