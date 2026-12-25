"""BinML'in (kunalb541/BinML, commit 10b2446) "gapaware" modelini test9 ve ayar olaylarında çalıştırır.

    python -m binml.onnx_export --weights gapaware --out binml-gapaware.onnx      # torch ve onnx kurulu bir ortamda, BinML klasöründe
    python -X utf8 -m benchmark.binml_scores --binml KLASOR --onnx binml-gapaware.onnx --curves KLASOR [KLASOR ...] --events DOSYA --out DOSYA.jsonl

Her sezon ayrı verilir (30 günden uzun boşlukla ayrılır, en az 1000 nokta, ilk 72 gün); taban bütün eğrinin ortancası; yalnız F146.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

from benchmark import end_rows as ER
from benchmark import flare_rows as FB
from benchmark import vet_binml_rows as R
from benchmark.strong_rows import STARS

_M: dict = {}


def _init(binml: str, onnx: str, curves: list[str], stars: dict) -> None:
    FB._init(binml, curves[0], stars)
    import binml as B
    _M.update(B=B, clf=B.Classifier(weights=onnx, backend="onnx", intra_op_threads=1), curves=[Path(c) for c in curves])


def curve(name: str):
    if name.startswith("ev-"):
        d = np.load(next(c / f"{name}.npz" for c in _M["curves"] if (c / f"{name}.npz").exists()))
        return d["t"].astype(float), d["m"].astype(float)
    p = name.split("-")
    if p[0] == "test9":
        d = FB._tess(ER.TESS_OFFSET + int(p[2]), "test6") if p[1] == "tess" else R.draw(p[1], ER.BINML_OFFSET + int(p[2]))
    elif p[0] == "tess":
        d = FB._tess(int(p[3]), p[1])
    else:
        d = R.draw(p[1], int(p[2]))
    return d["t"], d["m"]


def _work(name: str) -> dict:
    try:
        t, m = curve(name)
        o = np.argsort(t)
        t, m = t[o], m[o]
        base, cut, tok, idx = float(np.median(m)), np.r_[0, np.flatnonzero(np.diff(t) > 30) + 1, len(t)], [], []
        for a, b in zip(cut[:-1], cut[1:]):
            k = t[a:b] <= t[a] + 72.0
            if k.sum() >= 1000:
                tok.append(_M["B"].to_tokens({"F146": (t[a:b][k] - t[a], m[a:b][k])}, m_base_ref=base, t_start=0.0))
                idx.append(float(t[a]))
        p = _M["clf"].predict_probs_batch(tok)
        return {"event_id": name, "start": idx, "p": np.round(p, 4).tolist()}
    except Exception as e:  # noqa: BLE001 - hatalı olay sayılır, gizlenmez
        return {"event_id": name, "error": f"{type(e).__name__}: {e}"}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binml", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--curves", nargs="+", required=True)
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    done = {json.loads(x)["event_id"] for x in open(a.out, encoding="utf-8")} if a.out.exists() else set()
    ev = [e for e in a.events.read_text(encoding="utf-8").split() if e not in done]
    st = STARS.read_text(encoding="utf-8").split()
    stars = {s: [e for e in st if FB.star_side(e) == s] for s in FB.SETS}
    sys.path.insert(0, a.binml)
    with open(a.out, "a", encoding="utf-8") as f, mp.get_context("spawn").Pool(a.workers, _init, (a.binml, a.onnx, a.curves, stars)) as p:
        for i, r in enumerate(p.imap_unordered(_work, ev, chunksize=4), 1):
            f.write(json.dumps(r) + "\n")
            if i % 500 == 0:
                f.flush()
                print(i, len(ev), flush=True)


if __name__ == "__main__":
    main()
