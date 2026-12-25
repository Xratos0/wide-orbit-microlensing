# Mercek modeli oturtma: kör test planı (test8)

Hiçbir test8 olayına mercek modeli oturtulmadan yazıldı. Araç: `astrai/wide/lensfit.py`; pilot: `2026-12-25-mercek-modeli-pilotu.md`.
Kural pilottaki gibidir: χ²/sd < 1,2 ve yıldız çözümü (q ≥ 0,03) gezegen çözümünden 9'dan fazla χ² daha iyiyse aday çift yıldız sayılır.

## Olaylar: 400 BAĞLI GEZEGEN ADAYI (`benchmark/microlens_targets_lens.csv`)
- 200 çift yıldız: BinML'den 165 (rastgele), ikinci simülatörden (`vet_sim.py`) 35 (hepsi).
- 200 RGES-PIT gezegeni: s ≥ 2,5'ten 100, s < 2,5'ten 100 (rastgele).

Pilotun 30 olayı dışarıdadır. Eğriler önceki testlerde (test4, test5, test6, BinML testi, ağır yoldaş eğitimi) triyaj için görülmüştü ama
mercek modeli bunlarda hiç çalıştırılmadı. Yani bu, yalnız mercek modelinin kör testidir; bütün zincirin değil.

## Ölçütler
1. Çift yıldızların ≥ 0,50'si yakalanır.
2. RGES-PIT gezegenlerinin en çok 0,05'i yanlışlıkla çift yıldız sayılır; %95 üst sınır en çok 0,10.
3. s ≥ 2,5 gezegenlerinde bu kayıp en çok 0,05.

Hata veren ya da 900 saniyeyi aşan olay kararsız sayılır (çift yıldız denmez) ve bildirilir. Üçü de geçerse araç zincire eklenir; biri
kalırsa eklenmez. Tek bakış; sonuç ne çıkarsa çıksın yazılır.

## Bilinen sınır
Simülatörler de VBMicrolensing ailesini kullanır; çift yıldız yakalama oranı bu yüzden iyimser olabilir.
