# Ağır yoldaş basamağı: kör test sonucu

Plan: `2026-12-25-agir-yoldas-basamagi.md`. test5, 5263 olay, hatalı olay yok, tek bakış. **Altı ölçütün beşi geçti, 1. ölçüt kaldı.**

| Ölçüt | Sonuç | Sınır | |
|---|---|---|---|
| 1. RGES-PIT ağır, s ≥ 2,5: yakalanan alt sınırı / eklenen | 0,498 / 0,108 | ≥ 0,50 / ≥ 0,10 | **kaldı** |
| 2. RGES-PIT ağır, hepsi: yakalanan | 0,649 | ≥ 0,60 | geçti |
| 3. BinML ağır: yakalanan | 0,877 | ≥ 0,75 | geçti |
| 4. BinML eklenen yanlış: tek / patlayan / uzun dönemli / parlama | 0,003 / 0,007 / 0 / 0 | 0,01 / 0,01 / 0,01 / 0,02 | geçti |
| 5. BinML çift kaynak: eklenen | 0,027 | ≤ 0,05 | geçti |
| 6. BinML çift yıldız (sapması saptanabilir): yakalanan | 0,799 | ≥ 0,70 | geçti |

## RGES-PIT ağır gezegenler (q > 0,003; eğitimde ve önceki testlerde yok)

| Ayrım | Olay | Gezegen adayı | Ağır yoldaş ile | %95 aralık |
|---|---|---|---|---|
| s < 2,5 | 183 | 0,454 | 0,792 | 0,736–0,850 |
| s 2,5–5 | 90 | 0,333 | 0,578 | 0,483–0,671 |
| s ≥ 5 | 188 | 0,500 | 0,543 | 0,471–0,615 |
| s ≥ 2,5 toplam | 278 | 0,446 | 0,554 | 0,498–0,616 |

s ≥ 2,5 için olay ağırlıklı oran 0,366'dan 0,536'ya çıktı.

## s ≥ 5'te neden az kazandırıyor (sonuç görüldükten sonraki inceleme)
188 olayın 166'sında fit gezegenin kendi kısa tepesine oturuyor; yani ışık eğrisinde yıldızın olayı pek görünmüyor. Kaçırılan 86 olayda
gezegenin kendi olay süresi (√q · tE) ortancası 1,75 gün, yakalananlarda 0,65 gün. Bu kadar uzun sürünce sinyal, küçük kütleli bir yıldızın
sıradan kısa olayına benzer. Şekilde ayırt edecek bilgi az; ayırmak için yıldızın ışığı, astrometri veya sonraki yüksek çözünürlüklü görüntü
gerekir. Bu yüzden bu bölgede eşik gevşetmek ya da daha büyük model kurmak büyük olasılıkla yalnız yanlış alarmı artırır.

## Ek kontrol: test4 (ölçütsüz)
Bu olaylar bu basamağın eğitiminde yoktur, önceki basamaklarda görülmüştür. 549 tek mercekte eklenen yanlış aday 0.
s ≥ 2,5 gezegenlerde olay ağırlıklı yakalanan oran 0,753'ten 0,826'ya çıkar.

## Nasıl okunmalı
- AĞIR YOLDAŞ ADAYI gezegen adayı değildir. BinML'de sapması saptanabilir çift yıldızların 0,674'ü de bu sınıfa girer. İki sayı ayrı verilmeli:
  "gezegen adayı" ve "gezegen adayı ya da ağır yoldaş".
- Sınıfın içindeki gezegen payı, gökyüzündeki çift yıldız / gezegen oranına bağlıdır; burada ölçülmedi.
- BinML sayıları eğitimle aynı üreticiden, yeni tohumla gelir; bağımsız üretici sonucu değildir.
- Yıldız parlaması açığı sürüyor: 0,308'i önceki basamaklarda gezegen adayı kalıyor. Bu basamak onu değiştirmez.
