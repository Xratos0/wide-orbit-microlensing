# Eleme basamağı: kör test sonucu

Plan: `2026-12-25-eleme-basamagi.md`. Tek bakış, 5400 olay, bulutta koşuldu. **Dört ölçütün dördü de geçti.**

| Sınıf | Olay | Yalnız `triage` | Eleme sonrası |
|---|---|---|---|
| Gezegen, s ≥ 2,5 | 596 | 0,872 [0,844–0,898] | **0,844** [0,812–0,873] |
| Gezegen, s < 2,5 | 404 | 0,844 [0,807–0,879] | 0,772 [0,730–0,812] |
| Serbest gezegen | 451 | 0,608 [0,563–0,650] | 0,581 [0,537–0,623] |
| Yıldız / kahverengi cüce mercek | 549 | 0,016 [0,007–0,027] | 0,009 [0,002–0,018] |
| Çift yıldız (benzetim) | 2000 | 0,091 [0,079–0,103] | 0,022 [0,016–0,028] |
| Patlayan yıldız (benzetim) | 800 | 0,123 [0,101–0,146] | 0,004 [0,000–0,009] |
| Çift kaynak (benzetim) | 600 | 0,033 [0,020–0,048] | 0,013 [0,005–0,023] |

Çift yıldız adayları %76 azaldı (ölçüt: en az %60). s ≥ 2,5 için olay ağırlıklı oran 0,790'dan 0,753'e indi.

## 2018 yarışma seti (kör değil)
Set daha önce görülmüştü ve öznitelik grupları karşılaştırılırken de bu setin sonucuna bakıldı; bağımsız kanıt sayılmaz.

| Sınıf | Olay | Önce aday | Sonra aday |
|---|---|---|---|
| Bağlı gezegen | 43 | 39 | 35 |
| Serbest gezegen | 16 | 9 | 9 |
| Çift yıldız | 83 | 48 | 10 |
| Patlayan yıldız | 93 | 20 | 0 |
| Tek yıldız | 58 | 2 | 0 |

118 adayın 48'i gezegendi (%41); eleme sonrası 54 adayın 44'ü gezegen (%81). Bu oran setin karışımına bağlıdır, Roman için beklenen saflık değildir.

## Bedel
Eleme gerçek gezegen adaylarını da atıyor: 2,5 ≤ s < 5 için %4, s ≥ 5 için %3, s < 2,5 için %8,5.
Dar yörüngeli gezegen, çift yıldız merceğine şekilce daha çok benzer.

## Sınırlar
- Benzetim testi eğitimle aynı üreticiden gelir; farklı bir üreticide başarım düşebilir.
- Benzetimdeki çift yıldızların çoğu zayıf sapmalıdır (ilk aday oranı 0,091; 2018 setinde 0,578). Karşılaştırılacak sayı oranın kendisi
  değil, azalma payıdır (benzetim %76, 2018 %79).
- Gerçek Roman verisi henüz yoktur; bütün sayılar benzetilmiş eğrilerdendir.
- test4, `triage` eğitimiyle ortak olay içermez ama 50'lik kimlik blokları ortak olabilir.

## Kullanım
`python -X utf8 -m astrai.wide.vet --parquet DOSYA --event OLAY`: önce `triage`, sonra eleme. Son karar `aday`, ilk karar `ilk_basamak`.
Satırları yeniden üretmek için `benchmark/vet_rows.py`. Rastgele 60 olayda (20 RGES-PIT, 40 benzetim) testteki satırlarla
karşılaştırıldı: fitler, dayanıklı fit, ikinci olay araması, 22 temel öznitelik ve 18 şekil ölçüsü 60 olayın 60'ında aynı.

## Düzeltme
`shape.py` açıklaması ve plan belgesi 18 şekil ölçüsünün hepsine "görelî" diyor; bu tam doğru değil:
- `log_resid_days` ölçeklenmemiş süredir (gün). Aynı kalıntının fit süresine oranı ayrıca `log_resid_tE` alanındadır.
- `sec_log_dchi2` ve `sec_planet_vs_source` Δχ² değerleridir; parlaklığa ve nokta sayısına dolaylı olarak bağlıdır.

Hesap ve sonuçlar bundan etkilenmez, yalnız açıklama yanlıştır. İki dosya bilerek değiştirilmedi: `shape.py` özeti
`test4_freeze.json` içinde kayıtlıdır, plan da test öncesi hâliyle kalmalıdır.
