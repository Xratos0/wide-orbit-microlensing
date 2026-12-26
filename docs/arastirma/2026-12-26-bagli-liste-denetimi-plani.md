# Bağlı aday listesinin iki denetimi: kör test planı (test10)

Hiçbir test10 olayının eğrisi ya da çıktısı görülmeden yazıldı. Sınananlar, zincirin son basamağından sonra yalnız BAĞLI GEZEGEN ADAYI
listesine uygulanan iki denetim: `finite.py` (sonlu kaynaklı tek mercek) ve araması yenilenen `lensfit.py` (çift yıldız). Araçlar birbirinden
ayrı değerlendirilir; ölçütlerini geçen zincire girer, geçemeyen girmez.

## Olaylar
- BinML, tohum kayması 7.000.000: 2500 çift yıldız, 2000 tek mercek.
- RGES-PIT, 400 yeni gezegen (`benchmark/microlens_targets_bound.csv`): s ≥ 2,5'ten 240, s < 2,5'ten 160; hiçbir listede ve eğitimde yok,
  eğitimle ortak kimlik bloğu yok, ObsGroup_0_chi2 > 160.

Hepsi dondurulmuş zincirden geçer; ölçütler BAĞLI GEZEGEN ADAYI etiketini alanlar üzerindedir. "Görünür gezegen": gerçek parametrelerle
hesaplanan Δχ² > 160 (ışık eğrisinde izi olmayan gezegeni korumak bir başarı sayılmaz).

## Ölçütler
- `finite`: BinML tek merceklerinin ≥ 0,50'si elenir; görünür gezegenlerin en çok 0,02'si kaybedilir.
- `lensfit` (finite'tan geçenlerde): çift yıldızların ≥ 0,45'i elenir; görünür gezegenlerin en çok 0,08'i, s ≥ 2,5 olanların en çok 0,08'i
  kaybedilir. Karar kuralı test8'dekiyle aynıdır (χ²/sd < 1,2 ve Δχ² > 9); değişen yalnız aramadır.

`lensfit` sınırları test8'dekilerden (0,50 ve 0,05) gevşektir ve bu, geliştirme verisinde beklenen değerlere (yaklaşık 0,53 yakalama, 0,07 kayıp)
bakılarak seçildi. Gerekçe: test9'a göre listedeki sahte adayların çoğu çift yıldızdır; bu sınırlarda bile eleme listeye kazandırır.
Hata veren ya da 900 saniyeyi aşan aday listede kalır ve bildirilir. RGES-PIT tek mercekleri bu testte yok (test9'da 2000 olaydan 4'ü listeye girmişti).

Tek bakış; sonuç ne çıkarsa çıksın yazılır. Saflık tahmini test9'un öbür oranlarıyla birlikte ölçütsüz verilir.
