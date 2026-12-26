# pyAethra ve sürüm 1.3 karşılaştırma planı (test13)

Hiçbir test13 olayında iki yöntem de çalıştırılmadan yazıldı ve çalıştırmadan önce GitHub'a gönderilir.

## Soru
RGES-PIT'in açık olay bulucusu pyAethra 0.3.0, geniş yörüngeli gezegenleri nasıl etiketliyor ve sürüm 1.3 onun üstüne ne ekliyor?

pyAethra'nın "ffp" etiketi "süresi 2 günden kısa mercek olayı, serbest gezegen adayı" demektir; bağlı gezegen aramak için yazılmamıştır. Ana yıldızın
izi veride yoksa "ffp" demek yanlış sayılmaz. Bu yüzden ana yıldızı görünen gezegenler ayrı ölçülür.

## Olaylar
- RGES-PIT, tek kaynaklı, önceki listelerde ve eğitimde olmayan: 1000 geniş (s ≥ 2,5), 200 yakın gezegen, 400 serbest gezegen
  (`benchmark/microlens_targets_aethra.csv`). Yalnız görünür gezegenler (Δχ² > 160). "Ana yıldız görünür": gezegenin etkisi 1σ'nın altında olan
  noktalarda, gerçek parametrelerle hesaplanan ana yıldız Δχ²'si > 160.
- Yeni tohumlar: 500 düz yıldız, 400 tek mercek, 200 çift yıldız, 100 çift kaynak, 200 patlayan, 200 parlama, 200 cüce nova.
- Gürültü: M13, wfi10-18 (test12 ile aynı havuz; eğitimde kullanılmadı).
- Kipler: O resmî eğri; K gerçek gürültü, ham; Kp aynı eğri 1.3'ün hazırlığından geçmiş (pyAethra'ya da temizlenmiş veriyle şans vermek için).

## Yöntemler
pyAethra 0.3.0, varsayılan ayarlar, yalnız F146. Sürüm 1.3 dondurulduğu gibi, `finite` dahil.

## Beklenen bulgular (her biri tek başına doğrulanır ya da doğrulanmaz)
1. Resmî eğride görünür geniş gezegenlerin "ffp" payının %95 alt sınırı ≥ 0,70.
2. Gerçek gürültüde (K) aynı payın alt sınırı ≥ 0,40.
3. Gerçek gürültülü düz yıldızda pyAethra'nın olay ("ffp" ya da "microlensing") payının alt sınırı, temizlenmiş veride bile (Kp), ≥ 0,05; 1.3'ün
   aday oranı (K) ≤ 0,002.
4. K kipinde "ffp" denenler içinde 1.3'ün BAĞLI GEZEGEN payı, geniş gezegende serbest gezegendekinden en az 0,08 yüksek ve farkın alt sınırı > 0.
5. K kipinde ana yıldızı görünen ve "ffp" denen geniş gezegenlerde 1.3'ün BAĞLI GEZEGEN payının alt sınırı ≥ 0,40.

Her küme için iki yöntemin oranları, pyAethra'nın daha iyi olduğu yerler dahil, tabloda verilir. Tek bakış, ara bakış yok. Doğrulanmayan bulgu makalede
bulgu olarak yazılmaz.

## Denemede görülen (test9'dan eski olaylar, wfi01-08 gürültüsü; ölçütler bilinerek seçildi)
Geniş gezegen (245): "ffp" O 0,82, K 0,53, Kp 0,59; olay (ffp + microlensing) K 0,76. 1.3 aday ya da ağır yoldaş K 0,51. Yani pyAethra "burada bir
olay var"ı daha çok yakalıyor. Düz yıldız (200): pyAethra olay K 0,26, Kp 0,18; 1.3 sıfır. "ffp" içinde BAĞLI (K): geniş 24/130, serbest 3/79, ana
yıldızı görünen 15/24.

## Sınırlar
pyAethra çok bantlı veri ve Roman'ın kendi fotometrisi için yazılmıştır; burada tek bantla çalışır ve renk denetimi devre dışıdır. M13 açıklık
fotometrisi resmî GBTDS fotometrisi değildir; yanlış alarm oranları bu gürültü içindir. Ayarları gerçek gürültüye göre değiştirilirse pyAethra daha
iyi olabilir; sürüm 1.3 ise bu tür gürültüyle eğitildi. Gezegenler benzetimdir.
