"""Roman GBTDS için beklenen saflık: sınıf başına beklenen sayı x ölçülen aday oranı, belirsizlikleriyle.

    python -X utf8 -m benchmark.purity

Kaynaklar ve sınırlar: docs/arastirma/2026-12-25-saflik.md. Oranlar test4, test5 ve test6 ölçümleridir. Sabit yazılan oranların kendi
istatistik belirsizliği hesaba katılmaz; yalnız parlama oranları yıldız bazında yeniden örneklenmiştir (purity_flare_rates.npz).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

RATES = Path(__file__).parent / "microlens_results" / "purity_flare_rates.npz"
N = 200_000


def main() -> None:
    r, z = np.random.default_rng(1), np.load(RATES)
    log = lambda a, b: np.exp(r.uniform(np.log(a), np.log(b), N))  # noqa: E731
    beta = r.uniform(0.8, 1.2, N)
    detectable = 4e5 * (3 / (np.sqrt(80) / 1.13)) ** beta          # Howard 2026: tek noktada 3 sigma ile 400 bin
    flares = detectable * log(1, 2.5) * r.uniform(0.2, 1, N)       # soğuk parlama düzeltmesi x tek başına duranların payı
    mix, i, k = r.uniform(0, 0.05, N), r.integers(0, len(z["tess"]), N), r.integers(0, len(z["binml"]), N)
    bound, free = log(1000, 1500), log(250, 2836)
    single, binary, source = log(54000, 87700), log(1700, 9800), log(335, 3350)
    x = r.uniform(0, 1, N)
    between = lambda a, b: np.exp(np.log(a) * (1 - x) + np.log(b) * x)  # noqa: E731
    flare = lambda j: flares * ((1 - mix) * z["tess"][i, j] + mix * z["binml"][k, j])  # noqa: E731
    channels = {
        "Bağlı gezegen": (bound * 0.6556 + free * 0.0225,
                          {"tek mercek": single * between(0.0008, 0.0043), "çift yıldız": binary * 0.1016, "çift kaynak": source * 0.03, "parlama": flare(1)}),
        "Kısa sinyal": (bound * 0.1169 + free * 0.3344,
                        {"tek mercek": single * between(0.0008, 0.0057), "çift yıldız": binary * 0.0241, "çift kaynak": source * 0.0033, "parlama": flare(0)}),
        "Kısa sinyal, dchi2>=300 ve 6 nokta": (bound * 0.0964 + free * 0.3907,
                                 {"tek mercek": single * between(0.0008, 0.0057), "çift yıldız": binary * 0.0241, "çift kaynak": source * 0.0033, "parlama": flare(2)}),
    }
    q = lambda v: np.percentile(v, [5, 50, 95])  # noqa: E731
    for name, (true, false) in channels.items():
        s = sum(false.values())
        print(f"{name}: gerçek {q(true).round(0)}  sahte {q(s).round(0)}  saflık {q(true / (true + s)).round(2)}")
        for c, v in false.items():
            print(f"    {c}: {q(v).round(0)}")


if __name__ == "__main__":
    main()
