# Sonlu kaynak denetimi (`astrai/wide/finite.py`): geliştirme

**Durum: geliştirildi, kör sınanmadı, zincire henüz eklenmedi.** Kural ve eşikler aşağıdaki, daha önce görülmüş olaylara bakılarak seçildi.

## Neden
test9'da BinML tek merceklerinden 12'si BAĞLI GEZEGEN ADAYI olmuştu; 11'inde kaynağın yarıçapı en az tepe uzaklığının 0,9 katı (rho / u0 ≥ 0,9).
Mercek kaynağın önünden geçince tepe yassılaşır; nokta kaynaklı oturma bunu sapma sanır.

## Ne yapar
Yalnız BAĞLI GEZEGEN ADAYI'na, yarıçapı serbest tek mercek oturtulur. Dört koşulun dördü sağlanırsa etiket SONLU KAYNAKLI TEK MERCEK olur:
tE ≥ 2 gün; kalan fazlalık 5σ altında; χ² kazancı > 200; kazanç PSPL fazlasının 0,8'inden çok. Kısa olaylar dışarıda, çünkü geniş yörüngeli
gezegenin kendi tepesinde de kaynak büyük görünür: süre koşulu olmasa geniş RGES-PIT gezegenlerinin 11/283'ü silinirdi.

## Geliştirme sonucu (önceki testlerin BAĞLI adayları)
| Tür | Elenen |
|---|---|
| BinML tek mercek | 18/23 |
| RGES-PIT tek mercek | 1/5 |
| RGES-PIT gezegen, s ≥ 2,5 | 0/283 |
| RGES-PIT gezegen, s < 2,5 | 1/317 |
| BinML gezegen | 3/480 |
| BinML çift yıldız | 2/120 |

Olay başına ortanca 2,3 sn. test9'a uygulanınca bağlı gezegen saflığı (yalnız görünür gezegenlerle, eski çift kaynak kanalı çıkarılmış) 0,49'dan
0,60'a (0,43–0,75) çıkıyor. Bu iyimser bir tahmindir: kural bu olaylar görülerek seçildi.

## Sınırlar
- Kazanç neredeyse tümüyle BinML tek merceklerinden geliyor; orada rho > u0 olayların payı 0,053, RGES-PIT'te 0,007. Roman'da kazanç bu iki
  dünyanın hangisinin gerçeğe yakın olduğuna bağlıdır. RGES-PIT'te yalnız 5 yanlış vardı, 1'i elendi.
- Paralaks ve değişken kenar kararması yok (kenar kararması 0 ya da 0,4). Oturma birkaç olayda yakınsamıyor.
- BAĞLI olmayan etiketlere, özellikle kısa sinyallere dokunmaz.

Kör test, mercek modelinin iyileştirilmiş aramasıyla birlikte yapılacak.
