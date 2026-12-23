import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from astrai.microlens.classify import save, train
from astrai.microlens.features import FEATURE_NAMES, extract
from astrai.microlens.fit import fit_pspl
from astrai.microlens.schema import MLClass
from tests.microlens.synth_ml import make_pspl, make_variable

ROOT = Path(__file__).resolve().parents[2]
CAD = 60.0


def _curves():
    return [make_pspl(t0=36.0, u0=0.1, tE=20.0, cadence_min=12.1, seed=1, event_id="ev_single"),
            make_variable(period=3.0, amp_mag=0.3, cadence_min=12.1, seed=2, event_id="ev_var")]


@pytest.fixture(scope="module")
def parquet(tmp_path_factory):
    d = tmp_path_factory.mktemp("cli")
    frames = [pd.DataFrame({"event_id": lc.event_id, "t": lc.t, "mag": lc.mag,
                            "mag_err": lc.mag_err, "band": lc.band}) for lc in _curves()]
    p = d / "obs.parquet"
    pd.concat(frames).to_parquet(p)
    return p


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    rng = np.random.default_rng(0)
    rows, y = [], []
    for i in range(30):
        s = int(rng.integers(1 << 30))
        lc = make_pspl(t0=rng.uniform(25, 45), u0=rng.uniform(0.05, 0.8), tE=rng.uniform(5, 30),
                       cadence_min=CAD, seed=s)
        rows.append(extract(lc, fit_pspl(lc))); y.append(MLClass.SINGLE_LENS)
        lc = make_variable(period=rng.uniform(1, 15), amp_mag=rng.uniform(0.1, 0.5),
                           cadence_min=CAD, seed=s)
        rows.append(extract(lc, fit_pspl(lc))); y.append(MLClass.VARIABLE_OR_ARTIFACT)
        # Üçüncü sınıf yalnızca modelin çok sınıflı olması için (xgboost 2 sınıfta num_class hatası
        # veriyor); etiket anlamsal değil, CLI testinde modelin doğruluğu aranmaz.
        lc = make_pspl(t0=rng.uniform(25, 45), u0=rng.uniform(0.01, 0.05), tE=rng.uniform(0.5, 3),
                       cadence_min=CAD, seed=s)
        rows.append(extract(lc, fit_pspl(lc))); y.append(MLClass.PLANETARY_ANOMALY)
    m = train(pd.DataFrame(rows, columns=FEATURE_NAMES), y, seed=0)
    p = tmp_path_factory.mktemp("model") / "m.joblib"
    save(m, p)
    return p


def _run(*args):
    return subprocess.run([sys.executable, "-X", "utf8", "-m", "astrai.microlens.cli", *map(str, args)],
                          capture_output=True, text=True, encoding="utf-8", cwd=ROOT)


def test_cli_json_on_synthetic(parquet, model_path):
    r = _run("--parquet", parquet, "--event", "ev_single", "--model", model_path, "--json")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["status_code"] in {"no_event", "variable", "artifact_suspect", "single_lens",
                                "short_event", "anomaly"}
    assert d["fit"]["tE"] > 0 and abs(sum(d["probs"].values()) - 1) < 1e-6
    assert d["checks"] and isinstance(d["status"], str)


def test_cli_text(parquet, model_path):
    r = _run("--parquet", parquet, "--event", "ev_single", "--model", model_path)
    assert r.returncode == 0, r.stderr
    assert "Statü:" in r.stdout and "Kontrol tablosu" in r.stdout
    low = r.stdout.lower()
    assert "gezegen bulundu" not in low and "confirmed" not in low and "onaylı" not in low


def test_cli_errors(parquet, model_path, tmp_path):
    r = _run("--parquet", parquet, "--event", "yok", "--model", model_path)
    assert r.returncode == 3 and "Olay bulunamadı" in r.stderr
    r = _run("--parquet", tmp_path / "x.parquet", "--event", "a", "--model", model_path)
    assert r.returncode == 1 and "Dosya bulunamadı" in r.stderr
    r = _run("--parquet", parquet, "--event", "ev_single", "--model", tmp_path / "yok.joblib")
    assert r.returncode == 4 and "Model dosyası bulunamadı" in r.stderr


# --- UTF-8 olmayan konsol: Windows'ta yönlendirilmiş stdout cp1252 olur -----------------------

def _plain_env():
    """-X utf8 yok, PYTHONIOENCODING yok, UTF-8 kipi kapalı: Windows'ta borunun kodlaması cp1252."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}
    env["PYTHONUTF8"] = "0"
    return env


HELP_MODULES = ["astrai.microlens.cli", "astrai.microlens.bench.evaluate", "astrai.microlens.bench.select",
                "astrai.microlens.bench.runner", "astrai.microlens.bench.rowgroups"]


@pytest.mark.parametrize("module", HELP_MODULES)
def test_help_without_utf8_mode(module):
    r = subprocess.run([sys.executable, "-m", module, "--help"], capture_output=True, env=_plain_env(),
                       cwd=ROOT)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    assert r.stdout.decode("utf-8")          # UTF-8 yazıldı (Türkçe karakterler bozulmadan)


def test_cli_json_to_pipe_without_utf8_mode(parquet, model_path):
    r = subprocess.run([sys.executable, "-m", "astrai.microlens.cli", "--parquet", str(parquet),
                        "--event", "ev_single", "--model", str(model_path), "--json"],
                       capture_output=True, env=_plain_env(), cwd=ROOT)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    d = json.loads(r.stdout.decode("utf-8"))
    assert d["status_tr"] and d["notice"].startswith("Ön eleme")


# --- Bozuk hata çubuğu: tek nokta olayı silmemeli ----------------------------------------------

def _one_curve(path, lc, eid="ev_single"):
    pd.DataFrame({"event_id": eid, "t": lc.t, "mag": lc.mag, "mag_err": lc.mag_err,
                  "band": lc.band}).to_parquet(path)
    return path


def _main(capsys, *args):
    from astrai.microlens import cli
    rc = cli.main([str(a) for a in args])
    out = capsys.readouterr()
    return rc, out.out, out.err


@pytest.mark.parametrize("bad", [0.0, -0.01, float("nan")])
def test_cli_bad_error_point_is_dropped_and_reported(tmp_path, model_path, capsys, bad):
    from astrai.microlens.schema import MLLightCurve
    lc = _curves()[0]
    keep = np.arange(len(lc.t)) != 100
    clean = _one_curve(tmp_path / "clean.parquet", MLLightCurve(
        "ev_single", lc.t[keep], lc.mag[keep], lc.mag_err[keep], lc.band[keep]))
    df = pd.DataFrame({"event_id": "ev_single", "t": lc.t, "mag": lc.mag,
                       "mag_err": np.where(keep, lc.mag_err, bad), "band": lc.band})
    dirty = tmp_path / "dirty.parquet"
    df.to_parquet(dirty)
    args = ("--event", "ev_single", "--model", model_path, "--json")
    rc0, out0, err0 = _main(capsys, "--parquet", clean, *args)
    rc1, out1, err1 = _main(capsys, "--parquet", dirty, *args)
    assert rc0 == rc1 == 0
    a, b = json.loads(out0), json.loads(out1)
    assert (a.pop("n_dropped"), b.pop("n_dropped")) == (0, 1)
    assert a == b and a["fit"]["converged"]
    assert "atıldı" not in err0
    assert "1 nokta atıldı (sonlu olmayan değer ya da mag_err ≤ 0)" in err1


# --- Model denetimi ve çıkış kodları -----------------------------------------------------------

def test_cli_wrong_model_type(parquet, tmp_path, capsys):
    import joblib
    p = tmp_path / "dict.joblib"
    joblib.dump({"a": 1}, p)
    rc, out, err = _main(capsys, "--parquet", parquet, "--event", "ev_single", "--model", p)
    assert rc == 4 and out == "" and "beklenen türde değil" in err


def test_cli_checks_model_before_reading_curve(tmp_path, capsys, monkeypatch):
    from astrai.microlens import cli
    monkeypatch.setattr(cli, "load_curve", lambda *a: pytest.fail("eğri modelden önce okundu"))
    rc, _, err = _main(capsys, "--parquet", tmp_path / "x.parquet", "--event", "a",
                       "--model", tmp_path / "yok.joblib")
    assert rc == 4 and "Model dosyası bulunamadı" in err


def test_cli_too_few_points(tmp_path, model_path, capsys):
    from astrai.microlens.schema import MLLightCurve
    lc = _curves()[0]
    p = _one_curve(tmp_path / "few.parquet", MLLightCurve(
        "ev_single", lc.t[:19], lc.mag[:19], lc.mag_err[:19], lc.band[:19]))
    rc, _, err = _main(capsys, "--parquet", p, "--event", "ev_single", "--model", model_path)
    assert rc == 5 and "Veri yetersiz: 19" in err


def test_cli_unexpected_error_is_not_a_traceback(parquet, model_path, capsys, monkeypatch):
    from astrai.microlens import cli

    def boom(*a, **k):
        raise ZeroDivisionError("x")

    monkeypatch.setattr(cli, "analyze", boom)
    rc, _, err = _main(capsys, "--parquet", parquet, "--event", "ev_single", "--model", model_path)
    assert rc == 5 and "Olay işlenemedi (ZeroDivisionError): x" in err


# --- Önbellek dosyası: footer ile tek olay okuma -----------------------------------------------

@pytest.fixture()
def cache_file(tmp_path):
    from astrai.microlens.data.rgespit import _save_cache
    from astrai.microlens.schema import MLLabel, MLLightCurve
    rng = np.random.default_rng(0)
    lcs, labels = [], []
    for i, n in enumerate((130, 70, 0, 250, 40)):
        lcs.append(MLLightCurve(f"ev-{i}", np.sort(rng.uniform(0, 9, n)), rng.normal(20, 1, n),
                                rng.uniform(0.01, 0.1, n), np.array(["F146", "F087"] * n)[:n]))
        labels.append(MLLabel(f"ev-{i}", MLClass.SINGLE_LENS, 1.0, 0.1, 5.0, None, None, None, "gizli"))
    p = tmp_path / "cache.parquet"
    _save_cache(p, lcs, labels, row_group_size=100)          # olaylar satır gruplarını aşar
    return p


def _same(a, b):
    for k in ("t", "mag", "mag_err", "band"):
        x, y = getattr(a, k), getattr(b, k)
        assert x.dtype == y.dtype and np.array_equal(x, y), k


def test_footer_read_matches_filtered_read(cache_file, monkeypatch):
    from astrai.microlens import cli
    real = pd.read_parquet
    for eid, n in (("ev-0", 130), ("ev-1", 70), ("ev-3", 250), ("ev-4", 40)):
        monkeypatch.setattr(cli.pd, "read_parquet", lambda *a, **k: pytest.fail("süzerek okundu"))
        fast = cli.load_curve(cache_file, eid)
        monkeypatch.setattr(cli.pd, "read_parquet", real)
        monkeypatch.setattr(cli, "_read_by_footer", lambda *a: None)
        slow = cli.load_curve(cache_file, eid)
        monkeypatch.undo()
        assert len(fast.t) == n
        _same(fast, slow)
        assert "gizli" not in repr(fast.meta)


def test_footer_read_missing_or_empty_event(cache_file):
    from astrai.microlens import cli
    for eid in ("yok", "ev-2"):
        with pytest.raises(cli.CLIError, match="Olay bulunamadı") as e:
            cli.load_curve(cache_file, eid)
        assert e.value.code == 3


@pytest.mark.parametrize("eid", ["ev-1", "yok"])
def test_cache_file_without_a_column_gives_the_schema_error(cache_file, tmp_path, eid):
    import pyarrow.parquet as pq

    from astrai.microlens import cli
    p = tmp_path / "eksik.parquet"
    t = pq.read_table(cache_file).drop_columns(["mag_err"])
    footer = {k: v for k, v in pq.read_metadata(cache_file).metadata.items() if k.startswith(b"astrai.")}
    assert b"astrai.event_ids" in footer
    pq.write_table(t.replace_schema_metadata(footer), p, row_group_size=100)
    with pytest.raises(cli.CLIError, match="Beklenen kolonlar") as e:
        cli.load_curve(p, eid)
    assert e.value.code == 1


@pytest.mark.parametrize("broken", ["lengths", "order", "duplicate", "absent"])
def test_inconsistent_footer_falls_back_to_filtered_read(cache_file, tmp_path, broken):
    import pyarrow.parquet as pq

    from astrai.microlens import cli
    want = cli.load_curve(cache_file, "ev-1")
    t = pq.read_table(cache_file)
    ids, lens = ["ev-0", "ev-1", "ev-2", "ev-3", "ev-4"], [130, 70, 0, 250, 40]
    if broken == "lengths":
        lens = [130, 70, 0, 250, 41]
    elif broken == "order":                                  # toplam doğru, sıra yanlış
        lens = [70, 130, 0, 250, 40]
    elif broken == "duplicate":
        ids[4] = "ev-1"
    kv = {} if broken == "absent" else {"astrai.event_ids": json.dumps(ids), "astrai.lengths": json.dumps(lens)}
    p = tmp_path / "bozuk.parquet"
    pq.write_table(t.replace_schema_metadata(kv), p, row_group_size=100)
    _same(cli.load_curve(p, "ev-1"), want)
