# Eleme basamağı (`astrai/wide/vet.py`)

## Neden
2018 dış testinde sistem çift yıldız merceklerinin %58'ine, patlayan yıldızların %22'sine aday dedi. Bu basamak, donmuş `triage`
modelinin adaylarından bu sahteleri ayıklar. Yeni aday üretmez, yalnız eler.

## Eğitim verisi (9732 olay, `benchmark/microlens_results/vet_train.parquet`)
- RGES-PIT: 1800 gezegen, 1800 tek mercek. v2, test3 ve test4 hedefleriyle ortak olay yok; test4 ile ortak 50'lik kimlik bloğu yok
  (v2 ile blok ortaklığı olabilir).
- Benzetim (`benchmark/vet_sim.py`, VBMicrolensing ile sonlu kaynak dahil): 1500 gezegen, 1700 çift yıldız, 700 çift kaynak, 500 tek
  mercek, 900 patlayan yıldız. Bütün sınıflar aynı kadans, parlaklık ve hata dağılımından gelir.
- RGES-PIT değişen yıldızları: 832 eğri (CV ve püskürme 483), gürültüsü yukarıdakiyle eşitlenmiş.
- Öznitelikler: hattın 22 özniteliği ve 18 görelî şekil ölçüsü (`shape.py`).
- Eşik: RGES-PIT gezegen adaylarının %95'i kalacak biçimde, çapraz doğrulama puanlarından.

## Kör test planı (test4 ve yeni benzetim; hiçbir çıktısı görülmeden yazıldı)
- **Veri:** `benchmark/microlens_targets_test4.csv` (1000 gezegen, 1000 tek mercek; sha256
  `d378733ae297725b14823d7b5124dddfd65985e6e773352516343703f39b258c`) ve eğitimde kullanılmamış tohumla (909) benzetim: 2000 çift yıldız,
  800 patlayan yıldız, 600 çift kaynak.
- **Ölçütler (iki basamak birlikte):**
  1. s ≥ 2,5 gezegenlerde son aday oranının %95 alt sınırı ≥ 0,78.
  2. Yıldız / kahverengi cüce merceklerde son aday oranının %95 üst sınırı ≤ 0,05.
  3. Benzetim çift yıldızlarında aday oranı eleme ile en az %60 azalır.
  4. Benzetim patlayan yıldızlarında son aday oranı ≤ 0,03.
- Tek bakış; sonuç ne çıkarsa çıksın yazılır.
- 3 ve 4 eğitimle aynı benzetimden gelir; bağımsız kanıt 2018 setidir, o da artık görülmüştür.
