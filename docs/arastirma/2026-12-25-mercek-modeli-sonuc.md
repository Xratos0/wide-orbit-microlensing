# Mercek modeli oturtma: kör test sonucu (test8)

Tek bakış, 400 aday, hatalı olay yok, olay başına ortanca 38 sn. **Üç ölçütten ikisi kaldı; araç zincire eklenmedi.**
Plan: `2026-12-25-mercek-modeli-plani.md`; sayılar: `benchmark/microlens_results/test8_result.json`.

| Ölçüt | Sonuç | Durum |
|---|---|---|
| 1. Çift yıldızların ≥ 0,50'si yakalanır | 0,605 (121/200; %95: 0,53–0,67) | geçti |
| 2. Gezegen kaybı ≤ 0,05, üst sınır ≤ 0,10 | 0,175 (35/200; %95: 0,13–0,23) | kaldı |
| 3. s ≥ 2,5 gezegenlerinde kayıp ≤ 0,05 | 0,30 (30/100; %95: 0,21–0,40) | kaldı |

Tarama ağırlıklı gezegen kaybı 0,27. s < 2,5'te kayıp 0,05 (5/100). Pilotta 16 gezegende kayıp yoktu; pilotun gezegenleri BinML'dendi, buradakiler RGES-PIT'ten.

## Neden
Elenen 30 geniş yörünge gezegeninin çoğunda gerçek q 10⁻³'ün altında, ama q ≈ 0,1–1 olan bir çift yıldız modeli veriye iyi oturuyor. Ana neden, aramanın doğru gezegen çözümünü bulamaması:
- Çift kaynak neden olamaz: test8'deki gezegenlerin hiçbirinde kaynak çift yıldız değil (düzeltme: ilk sürümde bu, eksik değerler yanlış
  okunarak "elenenlerde daha yaygın değil" diye yazılmıştı).
- Paralaks açıklaması tutmadı: elenenlerde paralaks daha büyük değil (ortanca 0,048'e karşı 0,082).
- Gerçek parametrelerden başlatılan gezegen çözümü, yanlış elenen 35 gezegenin 24'ünde yıldız çözümünden 9'dan fazla χ² daha iyi: arama bu
  çözümü kaçırmış. 6'sında iki model 9 χ² içinde, yani ayırt edilemiyor; kural bunları da elemezdi. 5'inde gerçek parametrelerden başlamak da
  yetmedi (`pair_study/diag.py`). Daha önceki karşılaştırma geçersizdi: hesapta zaman kayması unutulmuştu.
- Bu, daha iyi bir aramanın kuralı kurtaracağını kanıtlamaz: aynı arama çift yıldızlara da gezegen çözümü bulabilir. Sınanmadı.

## Sonradan bakış (kör değil)
Eşik yükseltmek kurtarmıyor: gezegen kaybının 0,05'in altına indiği 200 χ² eşiğinde çift yıldızların yalnız 0,30'u yakalanıyor (geniş yörünge kaybı 0,04).

## Koşu notu
Aynı olayın χ² farkı çalıştırmalar arasında yuvarlama yüzünden oynayabiliyor (bir pilot olayında 180–451). Pilotun yeniden çalıştırılan 19 olayında karar değişmedi.
