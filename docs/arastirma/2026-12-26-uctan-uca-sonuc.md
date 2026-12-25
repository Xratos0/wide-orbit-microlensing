# Uçtan uca kör test sonucu (test9)

Tek bakış, 11.700 yeni olay, hatalı olay yok. **Altı ölçütten üçü geçti, üçü kaldı.** Plan: `2026-12-25-uctan-uca-plan.md`; sayılar:
`benchmark/microlens_results/test9_result.json`. Aday = BAĞLI GEZEGEN ya da GEZEGEN SİNYALİ; parantezler %95 aralığı, saflıkta %5–95.

| Ölçüt | Sonuç | Durum |
|---|---|---|
| 1. RGES-PIT s ≥ 2,5: aday ya da AĞIR YOLDAŞ, alt sınır ≥ 0,70 | 0,676 (0,633–0,715) | kaldı |
| 2. RGES-PIT tek merceğinde aday ≤ 0,015 | 0,0155 (0,010–0,021); ağırlıklı 0,0037 | kaldı |
| 3. BinML çift yıldızında aday ≤ 0,08 | 0,048 (0,037–0,059) | geçti |
| 4. Patlayan ve uzun dönemli değişende aday ≤ 0,03 | 0,012 ve 0 | geçti |
| 5. TESS parlamasında parlama başına aday ≤ 0,003 | 0,0011 (0–0,0035) | geçti |
| 6. Bağlı gezegen listesinin saflığı ≥ 0,50 | 0,38 (0,25–0,57) | kaldı |

Kısa sinyal listesinin beklenen saflığı 0,45 (0,22–0,73).

## 1. ölçüt neden kaldı (test sonrası çözümleme)
İki kayıp üst üste biniyor ve daha büyüğü kısa sinyal şartı. s ≥ 2,5'te aday ya da AĞIR YOLDAŞ oranı (3 olayı etkileyen parlama basamağı hariç):

| s ≥ 2,5 gezegen | Şart yokken | Şart varken |
|---|---|---|
| Hepsi (500) | 0,814 (0,781–0,848) | 0,680 (0,638–0,719) |
| Tek kaynak (340) | 0,900 (0,867–0,932) | 0,744 (0,696–0,790) |
| Çift kaynak (160) | 0,631 (0,558–0,700) | 0,544 (0,469–0,618) |

Şart olmasaydı ölçüt, çift kaynaklı olaylara rağmen geçerdi. Şart varken yalnız tek kaynakta bile alt sınır 0,70'in hemen altında kalıyor.

## Kaynağı çift yıldız olan gezegen olayları

> **Düzeltme:** Bu bölümdeki düşük çift kaynak oranları zincirin zayıflığını göstermez. Bu olayların çoğunda görünür gezegen sinyali yok.
> Görünür olanlarda oran tek kaynağa yakın. Bkz. `2026-12-26-cift-kaynak-incelemesi.md`.

Projenin eski seçim kuralı (`EXCLUDE_BINARY_SOURCE`) bu olayları dışarıda bırakıyordu. Eğitimde de önceki RGES-PIT gezegen testlerinde de
hiç yoktular ve önceki raporlarda bu belirtilmemişti. test9'un listesi o kuralı kullanmadan seçildi, bu yüzden ilk kez göründüler.
RGES-PIT'te chi2 > 160 gezegen olaylarının ağırlıklı 0,36'sı böyle.

Eleme basamağından sonra aday oranı:

| Gezegen | test4, tek kaynak | test9, tek kaynak | test9, çift kaynak |
|---|---|---|---|
| s ≥ 2,5 | 0,844 (596) | 0,856 (340) | 0,575 (160) |
| s < 2,5 | 0,772 (404) | 0,780 (164) | 0,309 (136) |

Yani zincir tek kaynakta yeni olaylarda aynı sonucu verdi. Kaybın çoğu ilk basamakta: çift kaynaklı gezegenlerin 0,43'ü triyajda ADAY DEĞİL
oluyor (tek kaynakta 0,14).

**Not:** önceki belgelerdeki geniş yörünge oranı (0,84; ağırlıklı 0,75) yalnız tek kaynaklı olaylar için geçerlidir, Roman'ın tamamı için değil.

## Öbür notlar
- Kısa sinyal şartının düşürdükleri silinmez, ZAYIF KISA SİNYAL listesinde durur.
- Tek merceklerdeki 31 yanlışın 23'ü 13–80 Jüpiter kütleli kahverengi cüce (710 olayda), 8'i yıldız (1290 olayda). Kısa süreli kahverengi
  cüce olayı, eğri şekliyle serbest gezegenden ayrılmayabilir.
- Bağlı gezegen saflığı iki nedenle düştü: beklenen gerçek aday 828'den 628'e indi, beklenen sahte aday 627'den 1032'ye çıktı. Yalnız ilki
  değişseydi saflık yaklaşık 0,50, yalnız ikincisi değişseydi 0,45 olurdu. Sahte artışı en çok tek mercek kanalından; bu, BinML'deki 12/1000
  yanlışa dayanır, yani az sayılıdır. Çift kaynaklı gezegenler yalnız gerçek aday tarafını açıklar.
- q ≥ 0,003 gezegen yalnız 17 tane; o satır bir şey söylemez.
