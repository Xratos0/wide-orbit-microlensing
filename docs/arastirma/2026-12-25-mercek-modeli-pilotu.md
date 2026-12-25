# Mercek modeli oturtma pilotu (`astrai/wide/lensfit.py`)

Soru: BAĞLI GEZEGEN ADAYI listesindeki en büyük yanlış kaynağı olan çift yıldızlar, eğriye ikili mercek modeli oturtularak ayrılabilir mi?
Bu bir geliştirme pilotudur, kör test değildir: 30 BinML olayı daha önce görülmüştü, araç ve eşik bu olaylara bakılarak ayarlandı.

## Yöntem
RTModel bir denemede olay başına 8–9 dakika sürdü (iki çekirdekte); yerine aynı büyütme koduyla (VBMicrolensing) kendi arayıcımız yazıldı.
Eğri kutulanır, (s, q, alfa) ızgarası ve sapma anlarından türetilen başlangıçlar taranır, en iyiler iyileştirilir, son χ² ham noktalarla hesaplanır.
Gezegen (q < 0,03) ve yıldız (q ≥ 0,03) tarafı ayrı ayrı oturtulur. Kural: model veriyi açıklıyorsa (χ²/sd < 1,2) ve yıldız çözümü
en az 9 χ² daha iyiyse aday çift yıldız sayılır. Kararsız adaya dokunulmaz.

## Sonuç
| Tür | Çift yıldız denen |
|---|---|
| Çift yıldız | 9/14 (%95: 0,35–0,87) |
| Gezegen (8 ağır, 8 hafif) | 0/16 (%95 üst sınır 0,21) |

Olay başına ortanca 47 sn, en çok 190 sn (tek süreç).

Kaçan 5 çift yıldız: birinin kütle oranı tam sınırda (0,030), biri 8 χ² ile eşiğin hemen altında, üçünde arama yanlış çözüme takıldı
(gerçek q 0,05, 0,06 ve 0,46). Dört olayda model veriye oturmadı (1 çift yıldız, 3 gezegen): arama hâlâ eksik.

## Sınırlar
- BinML eğrileri de VBMicrolensing ile üretilir. Aynı fizikle üretip aynı fizikle oturtmak iyimser sonuç verir; gerçek veride paralaks, yörünge hareketi ve bağlantılı gürültü de vardır.
- Eşik (9) pilotta seçildi. Kural yeni olaylarla kör sınanmadan zincire eklenmez.
- Karar yalnız kütle oranına dayanır; q ≈ 0,03 civarında gezegen/kahverengi cüce ayrımı zaten tanıma bağlıdır.
