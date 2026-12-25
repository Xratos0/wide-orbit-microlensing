# Parlama basamağı: kör test sonucu

Plan: `2026-12-25-parlama-basamagi.md`. test6, 4600 olay, hatalı olay yok, tek bakış. **Beş ölçütün beşi de geçti.**

| Küme | Olay | Gezegen adayı: önce | Gezegen adayı: sonra | Adaylardan elenen pay | Sınır |
|---|---|---|---|---|---|
| BinML parlama | 1000 | 0,313 | **0,045** [0,033–0,059] | 0,856 [0,818–0,895] | ≥ 0,70 |
| Gerçek TESS parlaması | 2400 | 0,051 | **0,004** [0,001–0,008] | 0,919 [0,854–0,970] | ≥ 0,65 |
| RGES-PIT serbest gezegen | 400 | 0,593 | 0,590 | 0,004 (237 adayın 1'i) | ≤ 0,025 |
| RGES-PIT geniş gezegen, s ≥ 2,5 | 300 | 0,893 | 0,890 | 0,004 (268 adayın 1'i) | ≤ 0,02 |
| BinML gezegen, s < 5 | 500 | 0,510 | 0,508 | 0,004 (255 adayın 1'i) | ≤ 0,02 |

Bedel çok küçük: 760 gezegen adayının 3'ü elendi.

## Yan bulgu: gerçek şekille eğitmek gerekiyor
Geliştirmede yalnız BinML parlamalarıyla eğitilen model, gerçek TESS parlaması adaylarının (34 olay) yalnız 0,21'ini ayıkladı. Gerçek
parlamalar 12 dakikalık kadansta çoğu kez yalnız birkaç noktada parlaktır ve BinML'dekilerden dardır.

## Sınırlar
- TESS parlamalarının şekli gerçek; genlik ölçeği, gürültü ve takvim benzetimdir. Bu basamaktan önce
  aday olan 123 TESS parlaması 41 yıldızdan, sonra aday kalan 10'u 7 yıldızdan gelir.
- BinML parlamaları eğitimle aynı üreticiden, yeni tohumla gelir.
- Yarı yükseklikteki tam genişliği 4,8 saatten büyük 2 BinML parlaması (9,1 ve 12,1 saat) elenmedi; iki olay genelleme için azdır.
  Bu genişlik parlamanın toplam süresinden kısadır.
- Karar tek bir "parlama daha iyi uyuyor" kuralı değildir; 11 ölçüyü birlikte kullanan sınıflandırıcının puanıdır. Elenen 113 TESS
  parlamasının 36'sında simetrik şekil daha iyi uyuyordu; onlar genişlik, nokta sayısı gibi öbür ölçülerle ayıklandı.
- Gökyüzünde parlama sayısı serbest gezegen sayısından kat kat fazla olabilir; 0,004–0,045 oranı bile gerçek taramada çok sayıda sahte
  aday bırakabilir. Gerçek saflık ancak parlama sıklığıyla hesaplanır; burada yapılmadı.
- Renk bilgisi (F087/F213) kullanılmıyor.

## Bütün zincir
`python -X utf8 -m astrai.wide.flare --parquet DOSYA --event OLAY`: triage → eleme → ağır yoldaş → parlama. Son karar `aday` alanındadır.
