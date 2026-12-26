# pyAethra ve sürüm 1.3 karşılaştırma sonucu (test13)

Plan: `2026-12-26-pyaethra-plani.md` (test çalıştırılmadan önce, commit 53976ff ile gönderildi). 3400 olay, 7116 eğri, 0 hata, ara bakış yok.
Puanlamadan sonra dondurulan dosyaların özeti yeniden hesaplandı, değişiklik yok.

**Beş bulgudan dördü doğrulandı, biri doğrulanmadı.**

| Beklenen bulgu | Sınır | Sonuç (%95 aralık) | |
|---|---|---|---|
| 1. Resmî eğride geniş gezegene "ffp" | alt sınır ≥ 0,70 | 618/758 = 0,815 (0,786 – 0,842) | doğrulandı |
| 2. Gerçek gürültüde (K) aynı pay | alt sınır ≥ 0,40 | 307/566 = 0,542 (0,500 – 0,584) | doğrulandı |
| 3. Temizlenmiş gerçek gürültüde düz yıldızda pyAethra olayı | alt sınır ≥ 0,05 | 25/500 = 0,050 (0,033 – 0,073) | **doğrulanmadı** |
| 4. "ffp" içinde BAĞLI payı, geniş − serbest (K) | fark ≥ 0,08, alt sınır > 0 | 48/307 − 11/223 = 0,107 (0,057 – 0,156) | doğrulandı |
| 5. Ana yıldızı görünen "ffp"lerde BAĞLI payı (K) | alt sınır ≥ 0,40 | 36/64 = 0,563 (0,433 – 0,686) | doğrulandı |

3 için: ham gerçek gürültüde pyAethra 500 düz yıldızın 78'inde (0,156; 0,125 – 0,191) olay buldu, 1.3 hiçbirinde aday vermedi. Ama aynı eğriler 1.3'ün
hazırlığından geçince pyAethra'nın oranı 0,050'ye iner. Yani yanlış alarmların çoğu hata ölçeğinden gelir; "pyAethra temiz veride de sık yanlış
alarm verir" bulgu olarak yazılamaz.

## İki yöntem yan yana (gerçek gürültü)
| | pyAethra "ffp", ham | pyAethra "ffp", temizlenmiş | pyAethra herhangi bir olay, ham | 1.3 aday | 1.3 aday ya da ağır yoldaş |
|---|---|---|---|---|---|
| Geniş gezegen (566) | 0,542 | 0,670 | 0,795 | 0,532 | 0,567 |
| – ana yıldız görünür (173) | 0,370 | 0,509 | 0,908 | 0,705 | 0,809 |
| – ana yıldız görünmez (393) | 0,618 | 0,740 | 0,746 | 0,455 | 0,461 |
| Yakın gezegen (132) | 0,008 | 0,015 | 0,955 | 0,795 | 0,856 |
| Serbest gezegen (399) | 0,559 | 0,724 | 0,845 | 0,414 | 0,416 |
| Parlama (200) | 0,125 | 0,155 | 0,335 | 0 | 0,005 |
| Düz yıldız (500) | 0,028 | 0,022 | 0,156 | 0 | 0 |
| Cüce nova (200) | 0,025 | 0,035 | 0,150 | 0 | 0 |
| Patlayan (200) | 0,015 | 0,025 | 0,430 | 0,005 | 0,010 |
| Tek mercek (400) | 0,018 | 0,025 | 0,965 | 0,008 | 0,018 |
| Çift yıldız (200) | 0,010 | 0,025 | 0,955 | 0,025 | 0,220 |

Yakın gezegen satırı puanlama betiğinin tablosunda unutulmuştu; aynı satırlardan ve aynı kurallarla puanlamadan sonra hesaplandı.
"Herhangi bir olay" = "ffp" ya da "microlensing". Tek mercek ve çift yıldızda "microlensing" doğru etikettir, hata değildir.

## Okuma
- **1.3 daha çok gezegen bulmuyor.** Ana yıldızı görünmeyen geniş gezegenlerde ve serbest gezegenlerde pyAethra daha çok yakalıyor.
- **1.3'ün eklediği şey ayrım.** Ana yıldızı görünen geniş gezegenlerde aday oranı 0,705, pyAethra'nın "ffp" oranı 0,370 (eşleştirilmiş fark 0,335;
  0,249 – 0,422). Öbürlerinin çoğuna pyAethra "microlensing" der (93/173), yani olayı görür ama gezegen işareti vermez. 1.3 bu 173'ün 94'üne (0,543)
  BAĞLI GEZEGEN der.
- pyAethra'nın "ffp" dediği ve ana yıldızı görünen gezegenlerin yarısından çoğunda 1.3 bağlı olduğunu söyler; serbest gezegende aynı pay 0,049.
- Ana yıldız görünmüyorsa 1.3 de ayıramaz: "ffp" içinde BAĞLI payı 12/243 = 0,049, serbest gezegendekiyle aynı.
- 1.3'ün listesi parlamada (0'a karşı 0,125), düz yıldızda ve cüce novada daha temizdir.
- 1.3'ün hazırlığı pyAethra'ya da yarar: düz yıldızda olay 0,156'dan 0,050'ye iner, geniş gezegende "ffp" 0,542'den 0,670'e çıkar.

## Sınırlar
pyAethra çok bantlı veri için yazılmıştır, burada tek bantla ve varsayılan ayarlarla çalıştı; bağlı gezegen aramak için yazılmamıştır. 1.3 aynı programın
gürültüsüyle (başka dedektörler) eğitildi. "ffp" etiketi ana yıldızı görünmeyen gezegende yanlış sayılmaz: görünür geniş gezegenlerin K'de 393/566'sı,
resmî eğride 504/758'i böyledir. Bu yüzden 0,815 tek başına "pyAethra yanlış etiketliyor" diye sunulmamalıdır; ana yıldızı görünenlerde oran resmî eğride
141/254 = 0,555'tir. K'de yalnız gerçek parametreleri veriye uyan gezegenler vardır. Gezegenler benzetimdir; oranlar bu gürültü ve bu karışım içindir.
