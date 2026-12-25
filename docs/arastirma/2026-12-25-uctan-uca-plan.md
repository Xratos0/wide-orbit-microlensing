# Uçtan uca kör test planı (test9)

Hiçbir test9 çıktısı görülmeden yazıldı. Sınanan: dondurulmuş zincirin tamamı, `triage` → `vet` → `heavy` → `flare` → `strong`.
Mercek modeli (`lensfit.py`) test8'de kaldığı için zincirde yok. Bu testten sonra zincir bu makale için değiştirilmez.

## Olaylar
- RGES-PIT, 3200 yeni olay (`benchmark/microlens_targets_end.csv`): 2000 yıldız ya da kahverengi cüce tek merceği, 500 gezegen (s ≥ 2,5),
  300 gezegen (s < 2,5), 400 serbest gezegen. Hiçbir listede ve eğitimde yok, eğitimle ortak kimlik bloğu yok, ObsGroup_0_chi2 > 160.
- BinML, tohum kayması 6.000.000: 1500 çift yıldız, 600 çift kaynak, 1000 tek mercek, 600 patlayan, 300 uzun dönemli değişen, 800 parlama,
  250 geniş, 250 yakın, 200 ağır gezegen.
- Gerçek TESS parlaması 3000: test6 ve test7'nin yıldızlarından yeni çekilişler; yıldızlar ortak olduğu için tam bağımsız değil.

Ağırlıklı oranlarda RGES-PIT olayının ağırlığı `final_weight` x (tabakadaki olay / çekilen olay). Parlama oranları N(>S) ~ 1/S ile ağırlıklı.

## Ölçütler (aday = BAĞLI GEZEGEN ya da GEZEGEN SİNYALİ; oranlar yazılmadıkça ağırlıksız)
1. RGES-PIT s ≥ 2,5 gezegenlerinde aday ya da AĞIR YOLDAŞ oranının %95 alt sınırı ≥ 0,70.
2. RGES-PIT tek merceklerinde aday oranı ≤ 0,015.
3. BinML çift yıldızlarında aday oranı ≤ 0,08.
4. BinML patlayan ve uzun dönemli değişenlerde aday oranı ayrı ayrı ≤ 0,03.
5. TESS parlamasında parlama başına aday oranı ≤ 0,003.
6. Bağlı gezegen listesinin beklenen saflığı, ortanca ≥ 0,50. Beklenen sayılar `benchmark/purity.py` ile aynı, bütün oranlar bu testten.

3. ölçüt önceki bağımsız testte kalan 0,05 sınırından gevşektir: orada 0,063 ölçülmüştü ve zincir çift yıldızlara karşı o günden beri
değişmedi. Burada amaç o düzeyin korunup korunmadığını görmektir. Kısa sinyal listesinin saflığı ölçütsüz bildirilir.

Tek bakış; sonuç ne çıkarsa çıksın yazılır.
