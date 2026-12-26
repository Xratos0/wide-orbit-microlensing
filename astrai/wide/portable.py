"""XGBoost modelini işletim sisteminden bağımsız saklar.

Pickle/joblib, XGBoost'un bellek görüntüsünü yazar; bu görüntü taşınabilir değildir ve Linux'ta kaydedilen modeller Windows'ta açılmadı
("input stream corrupted"). Burada yalnız XGBoost'un kendi JSON model biçimi saklanır ve ilk kullanımda yüklenir.
"""
from __future__ import annotations

import numpy as np


class PortableClf:
    """`XGBClassifier.predict_proba` ile aynı çıktıyı veren, metin olarak saklanan ikili sınıflandırıcı."""

    def __init__(self, raw: str, n_jobs: int = 2):
        self.raw, self.n_jobs, self._b = raw, n_jobs, None

    @classmethod
    def of(cls, clf) -> "PortableClf":
        return cls(clf.get_booster().save_raw("json").decode("utf-8"), int(clf.n_jobs or 2))

    def __getstate__(self) -> dict:
        return {"raw": self.raw, "n_jobs": self.n_jobs, "_b": None}

    def predict_proba(self, X) -> np.ndarray:
        import xgboost as xgb
        if self._b is None:
            self._b = xgb.Booster({"nthread": self.n_jobs})
            self._b.load_model(bytearray(self.raw, "utf-8"))
        p = self._b.inplace_predict(X, validate_features=True)
        return np.column_stack([1.0 - p, p])
