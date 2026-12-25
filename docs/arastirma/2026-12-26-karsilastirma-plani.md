# Basit yöntemlerle ve BinML ile karşılaştırma planı (test9 olayları)

> **Düzeltme (sonradan eklendi):** Aşağıdaki ilk cümle eski ana hat (B2) için doğru değil. Onun test9 gezegenlerindeki etiketleri daha önceki bir
> çözümlemede görülmüştü. B2'nin ayarlanan bir eşiği yok. B3, B4 ve B5 için cümle geçerli.

Rakip yöntemlerin test9 çıktısı görülmeden yazıldı. Zincirin test9 sonucu biliniyor ve değişmez. Bu yüzden bu bir karşılaştırmadır,
zincir için yeni bir kör test değildir.

## Yöntemler
- **Zincir:** aday = BAĞLI GEZEGEN ya da GEZEGEN SİNYALİ. AĞIR YOLDAŞ ayrı satırda verilir.
- **B1, yayın ölçütü:** Δχ² ≥ 300 ve art arda 6 nokta 3σ (yalnız "olay var").
- **B2, eski ana hat:** ANOMALİ ADAYI ya da KISA OLAY ADAYI.
- **B3, basit kural:** tek mercek oturması kötü (fazla χ² ≥ R) ya da olay kısa (tE < τ ve yayın ölçütü sağlanıyor). R ve τ eğitim verisinde
  ayarlanır.
- **B4, BinML** (`binml-gapaware.pt`, commit 10b2446): gözlem duraklamaları için uyarlanmış ağırlık. Altı sezon ayrı ayrı verilir, en büyük P(NonPSPL)
  alınır; yalnız F146; taban, bütün eğrinin ortancası. İki eşik: kendi yayımladıkları (0,9563) ve bütçeye göre eğitim verisinde ayarlanmış olan.
- **B5, BinML + kısa olay kuralı:** B4 ya da (tE < τ ve yayın ölçütü). BinML kısa yalnız tepeleri hedeflemez; bu satır ona o yeteneği ekler.

BinML gezegeni çift yıldızdan ayırmak için yapılmadı ("NonPSPL" ikisini de kapsar) ve üç bantla daha iyi çalışır. Sonuç bu sınırlarla okunur.

## Ölçüm
- Yakalama: RGES-PIT gezegenleri, s ≥ 2,5 ve s < 2,5, ağırlıksız; hepsi ve yalnız görünür sinyalliler (Δχ² > 160) ayrı.
- Beklenen sahte sayısı: `benchmark/purity.py`'deki sayıların geometrik ortası ile bu testteki oranların çarpımı (tek mercek, çift yıldız, çift
  kaynak, parlama).
- Ayarlanan eşikler (B3, B4, B5): eğitim verisinde, beklenen sahte sayısı zincirin test9'daki sayısını aşmadan görünür gezegenlerin iki kümedeki
  ortalama yakalamasını en büyük yapan değer. test9'a bir kez uygulanır.
- Ayrıca betimleyici olarak: test9'da her yöntemin aynı sahte sayısındaki yakalaması.

Karar: zincir, ayarlanmış en iyi basit yöntemden (B2, B3) geniş yörüngede aynı ya da daha az sahteyle en az 5 puan iyi değilse, "basit yönteme
üstünlüğü gösterilemedi" yazılır.
