# Basit yöntemlerle ve BinML ile karşılaştırma: sonuç

Plan: `2026-12-26-karsilastirma-plani.md`. Sayılar: `benchmark/microlens_results/karsilastirma.json`. Olaylar test9'un 11.700 olayı.
"Sahte", Roman için beklenen sahte aday sayısının kaba nokta tahminidir. Yakalama yalnız görünür (Δχ² > 160) RGES-PIT gezegenleri içindir;
parantezler %95 aralığı.

| Yöntem | Sahte | s ≥ 2,5 (341) | s < 2,5 (183) |
|---|---|---|---|
| **Zincir (aday)** | 1464 | **0,75** (0,71–0,80) | **0,84** (0,78–0,89) |
| Zincir + AĞIR YOLDAŞ | 4812 | 0,78 (0,74–0,83) | 0,92 (0,88–0,96) |
| B1 yayın ölçütü | 47.566 | 0,80 | 0,96 |
| B2 eski ana hat | 13.854 | 0,89 (0,86–0,92) | 0,85 (0,79–0,90) |
| B3 basit kural, ayarlı | 1347 | 0,00 | 0,01 |
| B4 BinML, kendi eşiği | 4408 | 0,05 (0,03–0,07) | 0,33 (0,27–0,40) |
| B4 BinML, ayarlı | 1578 | 0,00 | 0,09 |
| B5 BinML + kısa olay, ayarlı | 1578 | 0,00 | 0,09 |

**Planın karar ölçütü harfi harfine sağlanmadı:** zincir geniş yörüngede ayarlanmış basit kuraldan 5 puandan çok daha iyi (0,75'e karşı 0,00), ama
sahte sayısı ondan "aynı ya da daha az" değil, 117 fazla (1464'e karşı 1347). Kural eğitim verisinde ayarlandığı için test9'da bütçenin
altında kaldı. Üstünlüğün dayanağı bu yüzden aşağıdaki eşit bütçeli karşılaştırmadır: ikisine de 1464 sahte izni verilince 0,75'e karşı 0,19.
Eski ana hat daha çok geniş gezegen buluyor (0,89), ama yaklaşık 9,5 kat sahteyle.

## Rakiplerin lehine bakış (sonradan, betimleyici)
- Eşikler test9'un kendisinde seçilse bile, 1464 sahte sınırında geniş yörüngede basit kural 0,19, BinML 0,00, BinML + kısa olay kuralı 0,19.
- Çift yıldız ve çift kaynaklar sahte sayılmasa (yalnız tek mercek ve parlama, zincirdeki 882 sınırıyla): BinML 0,04 geniş, 0,31 yakın; basit kural
  0,02 ve 0,12.

## Nasıl okunmalı
- BinML'in amacı farklı. "NonPSPL" sınıfı çift yıldızları da kapsar; kısa ve yalnız bir gezegen tepesi onun tanımıyla tek mercektir. Görünür
  geniş gezegenlerin 0,75'inde tek mercek oturması tE < 1 gün veriyor; BinML bunlara NonPSPL demiyor (ortanca olasılık 0,0007). Sonuç "BinML
  kötü" değil, "bu iş için yapılmamış" demektir.
- BinML yalnız F146 ile ve sezon başına çalıştırıldı; üç bantla daha iyi olabilir.
- Çalıştırma doğrulandı: 300 RGES-PIT olayında puanlarımız yazarın yayımladığı F146 puanlarıyla 0,95 korelasyonlu, eşik kararı 0,977 aynı.
- Zincirin test9 sonucu ve eski ana hattın (B2) test9 gezegenlerindeki etiketleri önceden biliniyordu; bu karşılaştırma zincir için yeni bir kör test değildir.
- Ayar verisinin hiçbirinde ardışık nokta sayısı yoktu; B3 ve B5'in ayarında yerine olaydaki nokta sayısı kullanıldı. Bu plandan bir sapmadır
  ve ayarlı B3 ile B5 satırlarını etkileyebilir. Üstteki "test9'da seçilen eşik" satırı
  bundan etkilenmez.
- Beklenen sahte sayısının kendisi çok belirsizdir; yöntemler aynı sayılarla ölçüldüğü için sıralama daha güvenilirdir.
