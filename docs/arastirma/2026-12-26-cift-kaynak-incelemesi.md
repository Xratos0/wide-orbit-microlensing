# Kaynağı çift yıldız olan olaylar: inceleme

Kör test değil; test9 sonrası çözümleme. Mevcut zincir değişmedi. Çalışma kaydı: `benchmark/pair_study/`.

## 1. test9'daki "çift kaynak açığı" büyük ölçüde etiketten geliyor
RGES-PIT'in `ObsGroup_0_chi2 > 160` ölçütü çift kaynaklı olaylarda ikinci kaynağın sapmasını da sayıyor olmalı: bu olayların çoğunda
gezegenin kendisi görünmüyor. Her olay için gezegenin bıraktığı Δχ² gerçek parametrelerle hesaplandı (VBMicrolensing; izlenen kaynak,
paralaks yok; "görünür" = Δχ² > 160).

- Görünür payı (test9): tek kaynakta 0,78, çift kaynakta 0,45.
- Görünür sinyali olmayan (Δχ² < 60) ve kaçan 120 çift kaynaklı olaya gezegensiz, iki kaynaklı tek mercek modeli oturtuldu: genişte 0,88'i,
  yakında 0,87'si ham veride en çok 300 fazla χ² ile açıklanıyor. Görünür sinyalli denetim olaylarında bu oran 0,52.

test9, yalnız görünür gezegenler (aday ya da AĞIR YOLDAŞ, zincirin sonu):

| Gezegen | Tek kaynak | Çift kaynak |
|---|---|---|
| s ≥ 2,5 | 0,788 (0,736–0,838), 255 olay | 0,767 (0,679–0,854), 86 olay |
| s < 2,5 | 0,919 (0,872–0,963), 136 olay | 0,915 (0,830–0,979), 47 olay |

Yani zincir çift kaynakta belirgin biçimde kötü değil. test9'un ön kayıtlı sonucu (3/6) değişmez.

Hesabın sınırı: tek kaynaklı geniş olayların 67/340'ında Δχ² < 60 çıkıyor, oysa zincir bunların 0,70'ini buluyor. Hesap bazı görünür
gezegenleri kaçırıyor. İkinci kaynağın gördüğü gezegenler de sayılmıyor.

## 2. Yeniden eğitim denemesi: benimsenmedi
Eğitime 837 görünür çift kaynaklı gezegen, ikinci kaynak eklenmiş 1446 gezegen ve 2563 gezegensiz ikiz eklendi. Eğitim blokları, 5 katlı grup
çapraz doğrulama, eleme sonrası aday oranı:

| Küme | Mevcut | Yeni |
|---|---|---|
| Gerçek çift kaynak, geniş, görünür (493) | 0,844 | 0,862 (p = 0,09) |
| Gerçek çift kaynak, yakın, görünür (344) | 0,802 | 0,858 (p < 0,001) |
| Gezegensiz ikiz (2563) | 0,022 | 0,025 |
| RGES-PIT tek mercek (916) | 0,011 | 0,019 |
| Benzetim çift yıldız (1700) | 0,021 | 0,035 |

Geniş yörüngede kazanç küçük ve anlamlı değil; tek mercek ve çift yıldız yanlışları artıyor. (Son iki satırda "mevcut", aynı tarifin aynı
katlarda yeniden eğitilmiş hâlidir.)

## 3. ZAYIF KISA SİNYAL ikinci aday listesi olmaz
Şart kalkınca görünür geniş gezegenlerde oran 0,783'ten 0,921'e çıkıyor. Ama düşen olaylardan yapılacak bir listede beklenen sayı yaklaşık 25
gezegene karşı 880 sahte: saflık 0,03 (0,01–0,08). Serbest gezegenler bu sayıya dahil değil. Şart yerinde kalır; liste yalnız arşivdir.

## 4. Tek mercek olaylarında çift kaynak
test9'un 2000 tek merceğine katalogdaki doğal dağılımla ikinci kaynak eklendi. Ağırlıklı BAĞLI oranı 0,0002'den 0,0042'ye (0,0008–0,0091; 9 olay),
AĞIR YOLDAŞ oranı 0'dan 0,015'e çıktı; kısa sinyal değişmedi. Tek merceklerin 0,35'inin çift kaynaklı olduğu varsayılınca (RGES-PIT gezegen
olaylarındaki pay) bağlı gezegen saflığı 0,38'den 0,39'a geçer, yani değişmez.

## 5. Saflık, görünür gezegenlerle
Beklenen 1000–1500 gezegen, gezegeni saptanan olayları sayar; bu yüzden oran da görünür gezegenlerden alınmalı (ağırlıklı BAĞLI 0,72; 0,64–0,79).
2–4. maddelerle birlikte: bağlı gezegen saflığı **0,49 (0,34–0,67)**, kısa sinyal 0,47 (0,24–0,72). Ön kayıtlı hesap 0,38'di; makalede ikisi birlikte verilmeli.
