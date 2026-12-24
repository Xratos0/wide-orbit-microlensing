"""İkinci olay kuralının tek bakışlık testi (test3) için hedef seçimi. Hiçbir ışık eğrisi okunmaz.

    python -X utf8 -m benchmark.microlens_test3_select

Havuz: RGES-PIT meta tablosunda, select_events süzgecinden geçen olaylar (gezegenselde ObsGroup_0_chi2 > 160, tek
kaynak). Önceki iki hedef tablosunda adı geçen olaylar ve onlarla aynı grubu (event_id // 50) paylaşanlar atılır.
Seçim: cluster_select, sınıf başına N, tohum SEED. Row group sınırları için yalnız parquet alt bilgisi okunur (ağ).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from astrai.microlens.data import rgespit as R
from astrai.microlens.schema import MLClass

SEED = 20261224
N = 1500
OUT = Path("benchmark/microlens_targets_test3.csv")
META = Path("data/microlens/cache/raw") / R.REVISION[:8] / R.META_FILE
USED = (Path("benchmark/microlens_targets.csv"), Path("benchmark/microlens_targets_v2.csv"))


def fresh_pool(meta: pd.DataFrame, used_ids: set[str]) -> pd.DataFrame:
    """Kullanılmış olaylar ve onların 50'lik grupları dışında kalan adaylar."""
    pool = R.select_events(meta, 10**12, 0)
    group = pool[R.COLUMN_MAP["meta"]["event_key"]] // 50
    all_ids = meta[R.COLUMN_MAP["meta"]["event_id"]].map(lambda n: R.event_id_for(str(n)))
    used_groups = set(meta.loc[all_ids.isin(used_ids).to_numpy(), R.COLUMN_MAP["meta"]["event_key"]] // 50)
    return pool[~group.isin(used_groups)].reset_index(drop=True)


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} var; liste dondurulmuştur, üzerine yazılmaz.")
    meta = pq.read_table(META, columns=R.META_COLUMNS).to_pandas()
    used = set().union(*(pd.read_csv(p).event_id for p in USED))
    pool = fresh_pool(meta, used)
    print("taze havuz:", pool.cls.value_counts().to_dict())
    md, _ = R._read_footer(HfFileSystem(), R._hf_path(R.REPO_ML, R.REVISION, R.OBS_FILE))
    emin, emax = R._rg_stats(md, R.COLUMN_MAP["obs"]["event_key"])
    pool = pool[pool.cls.isin([MLClass.PLANETARY_ANOMALY, MLClass.SINGLE_LENS])]
    sel, _ = R.cluster_select(pool, emin, emax, N, SEED)
    key = R.COLUMN_MAP["meta"]["event_key"]
    size = R._planned_bytes(md, R.locate_row_groups(sel[key], emin, emax), R.OBS_COLUMNS)
    cm = R.COLUMN_MAP["meta"]
    out = pd.DataFrame({"event_id": [R.event_id_for(str(n)) for n in sel[cm["event_id"]]],
                        "rgespit_event_id": sel[key].astype(int), "cls": [c.value for c in sel.cls],
                        "t0": sel[cm["t0"]] - R.TIME_OFFSET, "tE": sel[cm["tE"]], "q": sel[cm["q"]], "s": sel[cm["s"]],
                        "final_weight": sel[cm["weight"]], "split": "test3"})
    assert not set(out.event_id) & used
    out.to_csv(OUT, index=False, float_format="%.10g", lineterminator="\n")
    print(out.cls.value_counts().to_dict(), f"s >= 2.5: {(out.s >= 2.5).sum()}, indirilecek {size / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
