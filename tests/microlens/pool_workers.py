"""Koşucu havuzu testlerinin sahte işleri. Ayrı ve hafif modül: her işçi süreci bunu içe aktarır
(test_bench'i içe aktarmak pandas, sklearn ve xgboost'u her süreçte yeniden yüklerdi)."""
import os


def ok_row(label, split, group):
    return {"event_id": label.event_id, "split": split, "truth_cls": label.cls.value, "group": group,
            "cuts": {}, "runtime_s": 0.0, "error": None, "feat_version": 2}


def raises(args):
    raise RuntimeError("işçi hatası")


def kills_bad(args):
    """Kimliği "bad" ile başlayan olay süreci öldürür (bellek yetersizliğindeki gibi, istisnasız)."""
    _, label, split, group = args
    if label.event_id.startswith("bad"):
        os._exit(9)
    return ok_row(label, split, group)
