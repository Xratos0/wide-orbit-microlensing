# Bağımsız üretici testi: sonuç

Plan: `2026-12-25-bagimsiz-uretici-plani.md`. BinML üreticisi (commit 10b2446), 5350 olay, hatalı olay yok, modeller donmuş, tek bakış.
**Beş ölçütün üçü geçti, ikisi kaldı.**

| Ölçüt | Sonuç | Sınır | |
|---|---|---|---|
| 1. Çift yıldızda son aday oranı | 0,063 [0,051–0,075] | ≤ 0,05 | **kaldı** |
| 2. Çift yıldız adaylarında azalma | %71 | ≥ %60 | geçti |
| 3. Patlayan yıldızda son aday oranı | 0,013 [0,005–0,021] | ≤ 0,02 | geçti |
| 4. s 2,5–5 gezegende son aday oranı | 0,402 [0,360–0,444] | ≥ 0,74 | **kaldı** |
| 5. Tek mercekte son aday oranı | 0,009 [0,004–0,015] | ≤ 0,05 | geçti |

## Ölçütsüz sınıflar

| Sınıf | Olay | Yalnız `triage` | Eleme sonrası |
|---|---|---|---|
| Gezegen, s 5–15 | 250 | 0,724 | 0,580 [0,520–0,640] |
| Gezegen, s < 2,5 | 300 | 0,823 | 0,573 [0,520–0,633] |
| Çift yıldız, sapması saptanabilir | 414 | 0,539 | 0,140 [0,109–0,174] |
| Çift kaynak | 400 | 0,098 | 0,033 [0,018–0,050] |
| Yıldız parlaması | 300 | 0,610 | **0,293** [0,243–0,347] |
| Uzun dönemli değişen | 300 | 0,010 | 0,000 |

## Ölçüt 4 neden kaldı (sonuç görüldükten sonra yapılan inceleme)
Neden büyük ölçüde kütle oranı (q). s 2,5–5 gezegenlerde eleme sonrası aday oranı (parantezde olay sayısı):

| log10 q | BinML | RGES-PIT test4 |
|---|---|---|
| −6,5…−4 | 0,80 (15) | 0,87 (77) |
| −4…−3,5 | 0,81 (16) | 0,85 (53) |
| −3,5…−3 | 0,97 (39) | 0,81 (31) |
| −3…−2,5 | 0,69 (62) | 0,70 (10) |
| −2,5…−2 | 0,31 (127) | 0,31 (13) |
| −2…−1,5 | 0,23 (241) | 0,50 (2) |

- Hafif ve orta kütleli gezegenlerde (q < 0,001) iki üretici uyumlu; sistem dışarıda da çalışıyor.
- Ağır gezegenlerde (q > 0,003) başarım iki sette de düşük. test4'te s ≥ 2,5 olan 596 gezegenin yalnız 32'si bu aralıkta
  (15'i s 2,5–5, 17'si s ≥ 5) ve 11'i yakalandı (0,34); ağırlıksız genel sayıda bu yüzden görünmüyordu. Ama Roman ağırlıklarının
  %27'si bu 32 olayda. BinML s 2,5–5 olaylarının %74'ü bu aralıkta.
- BinML sonuçları test4'ün q dağılımıyla ağırlıklandırılınca oran 0,785. Bu sonradan yapılmış bir hesaptır, ölçütü geçirmez.
- Kayıp iki yerde: `triage` 500 olayın 154'ünü aday yapmıyor (87'si temel hattın ARTEFAKT ŞÜPHESİ statüsü), eleme 145'ini daha atıyor.
  Eleme q = 0,03 sınırının iki yanını şekilden ayırmaya zorlanıyor; bu sınırda fiziksel bir şekil farkı yok.

## Sonuç
- Kör testteki 0,844 ağırlıksız test oranıdır. Olaylar Roman beklentisine göre ağırlıklandırılınca oran 0,753'tür; Roman için söylenecek
  sayı budur. Ağır gezegenler dışarıda bırakılırsa ağırlıklı oran 0,901 (sonradan hesaplandı).
- Plan, 1. ölçüt kalırsa elemenin kendi benzetimimize aşırı uyduğu sonucuna varılmasını ve yeni model eklenmeden özniteliklerin yeniden
  tasarlanmasını söylüyor. Sınıf tanımını değiştirmek (ağır yoldaş sınıfı) planda yoktur; bu incelemeden çıkan ayrı bir öneridir.
- Yıldız parlamaları yeni bulunan bir açık: serbest gezegen sinyaline benziyorlar ve üçte birine yakını aday kalıyor.
- Bu set artık görülmüştür; bundan sonra yalnız geliştirme için kullanılabilir.

## Planda eksik kalan ayar
Geniş yörünge çekilişlerinde (s 2,5–5 ve 5–15) kaynağın gezegene 6√q + 3ρ'dan uzak geçtiği olaylar hesaplanmadan atlanır. Bu, BinML'de
olmayan bir seçimdir ve planın ayar listesinde yazmıyordu. Uzak geçişli ama saptanabilir gezegenler bu yüzden sette eksiktir; onlar için
başarım ölçülmedi. Plan dosyası dondurulduğu için değiştirilmedi.
