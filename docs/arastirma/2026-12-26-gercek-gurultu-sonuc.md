# Gerçek Roman gürültüsünde kör test sonucu (test11)

Plan: `2026-12-26-gercek-gurultu-plani.md` (test çalıştırılmadan önce, commit 1f3750d ile gönderildi). 22.000 satır, 0 hata. Puanlamadan sonra
dondurulan dosyaların özeti yeniden hesaplandı, değişiklik yok.

**Sonuç: beş ölçüt de geçti, sürüm 1.2 geçerli sürümdür. İkinci ölçüt tam sınırda geçti.**

| Ölçüt (Kp kipi) | Sınır | Sonuç | %95 aralık | |
|---|---|---|---|---|
| 1. Geniş gezegende düşüş (Kp − G) | ≥ −0,07 | −0,062 | −0,092 … −0,032 | geçti |
| 2. Tek mercekte aday | ≤ 0,02 | 0,0200 (30/1500) | 0,014 … 0,028 | geçti, tam sınırda |
| 3. Düz yıldızda aday | ≤ 0,002 | 0 (0/1500) | 0 … 0,0025 | geçti |
| 4. Çift yıldızda aday | ≤ 0,08 | 0,050 (25/500) | 0,033 … 0,073 | geçti |
| 5. Temiz veride zarar (Gp − G) | ≥ −0,02 | 0,000 | −0,005 … 0,005 | geçti |

Ölçütler nokta tahminine göre yazılmıştı. 1, 2 ve 3'te %95 aralık sınırın öbür yanına taşar: bir tek sahte aday daha olsaydı ölçüt 2 kalırdı.
"Gerçek oran sınırın altındadır" denemez.

## Kiplere göre
| | G | Gp | K (sürüm 1.1) | Kp (sürüm 1.2) | Rp |
|---|---|---|---|---|---|
| Geniş gezegen: aday ya da ağır yoldaş (600) | 0,822 | 0,822 | 0,673 | 0,760 | 0,662 |
| Geniş gezegen: yalnız aday | 0,413 | 0,418 | 0,323 | 0,370 | 0,308 |
| Yakın gezegen: aday ya da ağır yoldaş (300) | 0,920 | 0,913 | 0,793 | 0,853 | 0,770 |
| Tek mercek: aday (1500) | 0,008 | 0,007 | 0,058 | 0,020 | 0,021 |
| Çift yıldız: aday (500) | 0,048 | 0,050 | 0,084 | 0,050 | 0,042 |
| Düz yıldız: aday (1500) | 0 | 0 | 0 | 0 | 0 |

Sürüm 1.1 aynı ölçütlerle 1, 2 ve 4'te kalırdı. Yani `prepare` gerçek gürültüde gereklidir.

## Okuma
- `prepare` gerçek gürültünün geniş gezegende yol açtığı 0,148'lik kaybı 0,062'ye indirir; kaybın hepsini geri almaz.
- Gerçek gürültüde sahte tek mercek oranı `prepare` ile bile benzetimdekinin 2,5 katıdır (0,020'ye karşı 0,008).
- `finite` gerçek gürültüde zayıflar: bağlı görünen sahte tek mercekleri G'de 16'da 11, Kp'de 31'de 7 eler. Kp'de 5 geniş ve 4 yakın gezegeni de
  listeden çıkarır.
- Rp'de saçılma, kataloğun bildirdiği hatadan kutuya göre ortanca 1,1–4,6 kat büyüktür ve bu fazlalık veride bırakılır; yani veri gerçekten daha
  gürültülüdür. Hatayı ölçeklemek kaybolan bilgiyi geri getirmez: geniş gezegen 0,662'de kalır. Başarı, resmî fotometrinin kalitesine bağlıdır.

## Ara bakış
Bütün satırlar bittikten sonra, `finite` basamağından önceki oranlara 16:31'de bir kez bakıldı (tek mercek 37/1500 = 0,0247). Planda ara bakış
yoktu. Bakıştan sonra kod, eşik, olay ya da ölçüt değişmedi; puanlama o sırada zaten çalışıyordu.

## Veri
17 dedektör, 351.810 yıldız-blok, 8.317 değişen yıldız-blok atıldı, 3.166.290 dizi. Sınırlar planda yazılanlardır: uzun süreli özilinti, asteroit
ve komşu değişen yıldız sınanmadı; M13 şişkin bölge değildir; fotometri resmî GBTDS fotometrisi değildir. Gezegenler benzetimdir, yalnız gürültü
gerçektir.

## Sürüm durumu
Geçerli giriş `python -m astrai.wide.v1_2`. Dosyalar dondurulduğu için koddaki ve `models/wide_v1_2.json` içindeki "aday / bekliyor" yazısı
değiştirilmedi; geçerli durum bu nottadır.

## Ek: sonuç zayıf sinyallere genellenemez (testten sonra, 26 Aralık)
test11'in gezegenleri güçlü sinyallidir (geniş gezegende ortanca Δχ² yaklaşık 22.700). Resmî RGES-PIT benzetiminin görünür geniş gezegenlerinde
ortanca yaklaşık 2.280'dir (test9, 341 gezegen); test11'inki bunun yaklaşık 10 katıdır. pyAethra karşılaştırmasının hazırlığında eski test9
olaylarından 105 görünür geniş gezegen alındı; gerçek parametreleri veriye uyan (indirgenmiş χ² ≤ 1,05) 77'sinin gürültüsü aynı yöntemle
değiştirildi (geliştirme denemesidir, kör test değildir). Bu süzme güçlü sinyalleri eler: 77'nin ortancası 876, elenen 28'inki 17.500'dür. Yani
aşağıdaki oranlar zayıf sinyalli bir alt küme içindir, resmî benzetimin bütün gezegenleri için değildir:

| 77 gezegen, aday ya da ağır yoldaş | sayı | oran |
|---|---|---|
| Benzetimin kendi eğrisi | 53 | 0,69 |
| Gerçek parametreler + Gauss gürültüsü, `prepare` ile | 45 | 0,58 |
| Gerçek gürültü (Kp) | 19 | 0,25 |
| Gerçek gürültü, yıldızın kendi saçılmasına bölünmüş, `prepare` ile | 21 | 0,27 |

Aynı yöntemle eklenen Gauss gürültüsünde oran 0,58 kaldığı için düşüşün büyük bölümü gürültünün kendisinden gelir. Hatayı yıldıza göre tam
ölçeklemek düzeltmiyor; geriye kalan aday neden gerçek gürültünün kalın kuyruklarıdır (20. kadirde ortanca yıldızda noktaların %0,29'u 4σ'yı
aşar, Gauss'ta %0,006). Modeller bu tür gürültüyle eğitilmedi. test11'in kendisinde de en zayıf dilimde (Δχ² < 500, 51 olay) oran 0,67'den
0,45'e iner. Bu yüzden test11'deki 0,76, Roman'ın bulacağı gezegenlerin genel yakalama oranı olarak kullanılamaz.
