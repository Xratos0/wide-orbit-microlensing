# Ağır yoldaş basamağı (`astrai/wide/heavy.py`) ve kör test planı

## Neden
Bağımsız testte ağır gezegenlerin (q > 10^-2,5 ≈ 0,003) çoğunun kaybolduğu görüldü. q = 0,03 sınırında gezegenle çift yıldız merceği
şekilce ayrılmaz; elemek yerine ayrı bir sınıfa alınırlar.

## Ne yapar
Donmuş `triage` ve `vet` değişmez, gezegen adayları aynen kalır. Kalan olaylardan yoldaş izi taşıyanlar **AĞIR YOLDAŞ ADAYI** olur.
Anlamı: "ikinci bir mercek cismi var, gezegen mi kahverengi cüce mi yıldız mı belli değil". Bu sınıfta çift yıldızlar bilerek vardır;
gezegen adayı sayılmaz ve gezegen başarımına eklenmez. Kütle oranı için ikili mercek fiti gerekir.

## Eğitim (`benchmark/microlens_results/heavy_train.parquet`)
- Pozitif: bütün gezegenler (hafifler dahil) ve sapması saptanabilir BinML çift yıldızları. Sapması saptanamayan BinML çift yıldızları ve
  sapma etiketi olmayan `vet_sim` çift yıldızları tabloya alınmadı.
- Negatif: tek mercek, serbest gezegen, patlayan yıldız, parlama, uzun dönemli değişen, RGES-PIT değişenleri, çift kaynak.
- Kaynaklar: elemenin eğitim tablosu, görülmüş bağımsız test seti, yeni BinML olayları (tohum kayması 1.000.000), 363 yeni RGES-PIT ağır
  gezegeni. Öznitelikler elemeninkiyle aynı 40 ölçü.
- Eşik: çapraz doğrulamada her sınıfa eklenen yanlış aday payı sınırın altında kalan en düşük değer (tek mercek, patlayan, uzun dönemli ve
  RGES-PIT değişeni %1; parlama %2; çift kaynak %3; serbest gezegen %5).

## Kör test planı (test5; hiçbir çıktısı görülmeden yazıldı)
- **RGES-PIT:** daha önce hiçbir listede olmayan 461 ağır gezegen ve 2 tek mercek (`benchmark/microlens_targets_heavy.csv`, side=test5,
  sha256 `3934330be7fd0733fbd1a6a245f2e635f8917263375e4a13f986bb773e2551e1`). 50'lik kimlik blokları eğitimdeki ağır gezegenlerden ayrık.
- **BinML:** tohum kayması 2.000.000; 1500 çift yıldız, 700 ağır gezegen (s 0,2–15, uzak geçiş ön elemesi yok), 700 tek mercek, 600
  patlayan, 400 parlama, 300 uzun dönemli değişen, 600 çift kaynak.
- "Yakalanan" = gezegen adayı ya da ağır yoldaş adayı. "Eklenen" = yalnız bu basamağın aday yaptığı.

Ölçütler:
1. RGES-PIT ağır gezegen, s ≥ 2,5: yakalanan oranın %95 alt sınırı ≥ 0,50 ve eklenen ≥ 0,10.
2. RGES-PIT ağır gezegen, hepsi: yakalanan ≥ 0,60.
3. BinML ağır gezegen: yakalanan ≥ 0,75.
4. BinML'de eklenen yanlış aday: tek mercek ≤ 0,01; patlayan ≤ 0,01; uzun dönemli ≤ 0,01; parlama ≤ 0,02.
5. BinML çift kaynak: eklenen ≤ 0,05.
6. Sapması saptanabilir BinML çift yıldızı: yakalanan ≥ 0,70.

Sınırlar: BinML sınıfları eğitimle aynı üreticiden, yeni tohumla gelir; bağımsız üretici değildir. RGES-PIT tek mercekleri için yeni veri
yok; ayrıca test4'ün 549 tek merceği ölçütsüz raporlanır (bu basamağın eğitiminde yoktur, önceki basamaklarda görülmüştür).
Tek bakış; sonuç ne çıkarsa çıksın yazılır.
