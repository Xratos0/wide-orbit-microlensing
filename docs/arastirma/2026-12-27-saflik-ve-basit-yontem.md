# Sürüm 1.3'ün liste saflığı ve tek modelle kıyas

Kör testlerden sonra yapılmış, ölçütsüz bir incelemedir; ön kayıtlı değildir. Betikler: `benchmark/v13_study/{rate13,base13,leak13,fair13,fin13}.py`.
Bütün oranlar gerçek Roman gürültüsüyledir (wfi10-18). 1.3'ün oranları son basamağı `finite` dahildir; tek modele `finite` uygulanmadı. Tersi
yazılan yerler hariç.

## Sonuç
1. 1.3'ün bağlı gezegen listesinin beklenen saflığı 0,58'dir (%90 aralık 0,45 – 0,72). Yani listedeki 100 adaydan yaklaşık 58'i gezegen.
2. Büyük ölçüde aynı eğitim olaylarıyla eğitilen, simülatör dengesi sağlanmış **tek bir model zincirden daha iyi**: daha az yanlış adayla daha çok geniş gezegen.
   Zincirin çok basamaklı olması şu an gerekçelendirilemiyor.

## 1.3'ün yanlış aday oranı simülatöre bağlı
| Tek mercek | aday | BAĞLI |
|---|---|---|
| BinML, yeni (4000) | 0,006 | 0,006 |
| Resmî RGES-PIT (1987) | 0,024 (0,018 – 0,032) | 0,005 (0,002 – 0,009) |
| Resmî RGES-PIT, `final_weight` ile | 0,008 | 0,002 |

test12 ve test13'te yalnız BinML tek mercekleri vardı; oradaki 0,005 ve 0,0075 resmî simülatöre genellenemez. Resmî kümede `finite` öncesi aday olan 48 tek merceğin
ortanca süresi yaklaşık 0,9 gündür (bütün kümede yaklaşık 11 gün): kısa süreli tek mercek ile serbest gezegen aynı görünür.

## Tek model: ham hâli simülatörü tanıyordu
Aynı öznitelikler ve 34.746 satırla üç sınıflı tek bir XGBoost. Satırlar 1.3'ün gerçek gürültülü eğitim satırları ile eski ağır yoldaş tablosudur;
zincir ayrıca eski triage, vet ve parlama tablolarını da gördü, tek model görmedi. Yani eğitim kümeleri tam aynı değildir. İlk hâli test12'de eşit yanlış aday sayısında geniş gezegenin 0,784'ünü
yakaladı (zincir 0,538), ama resmî tek merceklerde yanlış aday oranı 0,065'ti (zincir 0,029; ilk 816 olay, `finite` öncesi). Eğitimde gezegenlerin çoğu resmî, sahtelerin
çoğu öbür simülatörlerdendir; model kısmen simülatörü öğrenmiştir. Çözüm: iki grupta (resmî RGES-PIT; öbür kaynakların hepsi birlikte) gezegen ve
sahte toplam ağırlığı eşitlendi. Öbür kaynaklar (BinML, benzetim, TESS, gerçek değişenler) kendi aralarında dengelenmedi. Eşik, resmî tek
merceklerin yarısında ve geliştirme sahtelerinde zincirden fazla yanlış vermeyecek biçimde seçildi (0,958).

| | n | 1.3 aday | dengeli tek model | fark (%95) |
|---|---|---|---|---|
| Resmî tek mercek, eşik seçiminde kullanılmayan yarı | 994 | 0,033 | 0,016 | −0,017 (−0,027 – −0,007) |
| BinML tek mercek | 4000 | 0,006 | 0,001 | −0,005 (−0,008 – −0,003) |
| Çift yıldız | 2500 | 0,024 | 0,008 | −0,016 (−0,022 – −0,010) |
| Çift kaynak | 1500 | 0,019 | 0,005 | −0,014 (−0,021 – −0,008) |
| BinML parlaması | 2000 | 0,004 | 0,005 | 0,001 (−0,003 – 0,005) |
| TESS parlaması | 1500 | 0,001 | 0,001 | 0,001 (0,000 – 0,002) |
| Geniş gezegen, test12 | 675 | 0,538 | 0,701 | 0,163 (0,127 – 0,197) |
| – Δχ² 160-500 | 228 | 0,290 | 0,614 | 0,325 (0,259 – 0,390) |
| Geniş gezegen, test13 | 566 | 0,532 | 0,714 | 0,182 (0,141 – 0,221) |
| Yakın gezegen, test12 | 199 | 0,814 | 0,729 | −0,085 (−0,136 – −0,035) |
| Serbest gezegen, test12 | 398 | 0,394 | 0,480 | 0,085 (0,040 – 0,133) |

Zincir için "ağır yoldaş" etiketi bu tabloda aday sayılmaz.

## Beklenen saflık (ortanca, %90 aralık; beklenen sayılar `benchmark/end_blind_test.py` ile aynı)
| Liste | Sistem | Gerçek | Sahte | Saflık |
|---|---|---|---|---|
| Bağlı gezegen | 1.3 | 746 | 538 | 0,58 (0,45 – 0,72) |
| Bağlı gezegen | 1.3, `finite` öncesi | 770 | 621 | 0,56 (0,42 – 0,70) |
| Bağlı gezegen | dengeli tek model | 763 | 303 | 0,72 (0,59 – 0,82) |
| Kısa sinyal | 1.3 | 454 | 371 | 0,57 (0,28 – 0,84) |
| Kısa sinyal | dengeli tek model | 231 | 239 | 0,51 (0,20 – 0,83) |

Tek modelde BAĞLI ayrımı, serbest gezegene BAĞLI deme oranı zincirinkiyle eşit olacak biçimde ayarlandı.

## Sınırlar
- Dengeli modelin eşiği ve BAĞLI ayrımı, saflıkta kullanılan olayların bir kısmıyla seçildi; test12 ve test13'ün gezegenleri zincir için görülmüştü. Bu
  sonuç yeni olaylarda ön kayıtlı bir testle doğrulanmalıdır.
- Tek model, ana yıldızı görünmeyen geniş gezegenlerde de "bağlı" puanı verebiliyor. Bunun bir kısmı süre gibi nüfus bilgisinden gelir ve simülatörün
  varsayımlarına bağlıdır; "ayırt ediyor" diye sunulmamalıdır.
- Beklenen sayılar (özellikle çift yıldız ve serbest gezegen) geniş belirsizdir. Patlayan değişenler, asteroit ve dedektör kusuru hesapta yoktur.
