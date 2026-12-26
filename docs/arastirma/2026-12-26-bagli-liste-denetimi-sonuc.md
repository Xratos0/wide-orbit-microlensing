# Bağlı aday listesinin iki denetimi: kör test sonucu (test10)

Plan: `2026-12-26-bagli-liste-denetimi-plani.md`. 4900 yeni olay, 288 BAĞLI GEZEGEN ADAYI; hatalı satır ya da oturtma yok. Tek bakış.

| Araç | Ölçüt | Sınır | Sonuç (%95 aralık) | |
|---|---|---|---|---|
| `finite` | elenen BinML tek merceği | ≥ 0,50 | 13/17 = 0,76 (0,50–0,93) | geçti |
| `finite` | kaybedilen görünür gezegen | ≤ 0,02 | 1/127 = 0,008 (0,000–0,043) | geçti |
| `lensfit` | elenen çift yıldız | ≥ 0,45 | 70/117 = 0,60 (0,50–0,69) | geçti |
| `lensfit` | kaybedilen görünür gezegen | ≤ 0,08 | 7/126 = 0,056 (0,023–0,111) | geçti |
| `lensfit` | kaybedilen görünür gezegen, s ≥ 2,5 | ≤ 0,08 | 6/51 = 0,118 (0,044–0,239) | **kaldı** |

**Karar: `finite` zincire girer; `lensfit` eleyici olarak girmez.** Eski aramayla test8'de çift yıldızların 0,605'i yakalanıyor, gezegenlerin
0,175'i kaybediliyordu; oradaki örnek ve "gezegen" tanımı (görünürlük şartı yok) farklı olduğu için iki test birebir karşılaştırılamaz.
Bütün gezegenlerde test10 kaybı 9/148 = 0,061.

## Arama değişikliği
Tepelerin çevresinde ince kutu, "ana yıldız + yoldaş tepesi" biçiminde iki tepeli başlangıçlar, ince kutuda yeniden puanlama. test8 olaylarında
(geliştirme verisi): yanlış elenen 35 gezegenin 25'i kurtuldu; yakalanmış 50 çift yıldızın 41'i yine yakalandı; tutulan 40 gezegenin 1'i
kaybedildi; kaçmış çift yıldızlardan denenen 15'inin 1'i yakalandı (30 olay planlanmıştı, uzun sürdüğü için 15'te kesildi).

## Teste bakıldıktan sonra yapılan inceleme (kanıt değil, yön gösterir)
- Elenen 9 gezegenin 6'sında gerçek parametrelerden başlanınca gezegen çözümü yeterince iyi çıkıyor: arama hâlâ kaçırıyor. Ölçütü bozan altı
  geniş gezegenin 3'ü böyle.
- Karar eşiği 9 yerine 30 olsaydı geniş kayıp 0,078, çift yıldız yakalama 0,47 olurdu (yakalama burada 122 adayın tümü üzerinden). Bu eşik bu
  olaylara bakılarak bulundu; kullanılacaksa yeni bir testte sınanmalıdır.

## Beklenen saflık (ortanca, %90 aralık; bağlı aday listesi)
| Zincir | Gerçek | Sahte | Saflık |
|---|---|---|---|
| denetimsiz | 922 | 836 | 0,53 (0,38–0,70) |
| `finite` ile | 915 | 589 | 0,61 (0,44–0,75) |
| `finite` + `lensfit` | 866 | 306 | 0,74 (0,62–0,84) |

Çift yıldız ve BinML tek mercek oranları ile gezegen kaybı test10'dan; RGES-PIT gezegen, tek mercek ve serbest gezegen, ikinci kaynak eklenmiş
tek mercek ve parlama oranları önceki verilerden. Yalnız görünür gezegenler sayılır, eski çift kaynak kanalı yoktur. RGES-PIT tek merceklerine
ve ikinci kaynaklılara denetim uygulanmamış sayılır. Üçüncü satır, zincire girmeyen aracın ne kazandıracağını gösterir; ana sonuç ikinci satırdır.

## Sınırlar
- `finite` ölçütü 17 olaya dayanır; alt sınırı 0,50'ye değiyor. Kazancın RGES-PIT dünyasında geçerliliği gösterilmedi (geliştirmede 1/5).
- Çift yıldızlar tek üreticiden (BinML) ve model de aynı mercek hesabını kullanır: yakalama iyimser olabilir.
- Gerçek Roman verisi yoktur.
