# Bağımsız denetimin bulguları ve sürüm 1.1

Ayrı bir oturum projeyi okuyup sayıları yeniden hesapladı (26 Aralık 2026). Bulgular burada tek tek sınandı.

## 1. Sürüm 1 modelleri Windows'ta açılmıyordu: düzeltildi
Dört `wide_*.joblib` Linux'ta pickle ile kaydedilmişti; XGBoost'un bellek görüntüsü taşınabilir değil. `portable.py` aynı ağaçları XGBoost'un JSON
model biçiminde saklar. Eski ve yeni dosyalar test9 (11.700) ve test10 (4.900) olaylarının hepsinde bit bit aynı olasılığı, dolayısıyla aynı
etiketi verdi. `--check` artık modelleri gerçekten yükleyip `models/wide_golden.json`'daki 40 örnekte puanları da karşılaştırır. Yeni dondurma
kaydı `models/wide_v1_1.json`; `wide_v1.json` tarihsel kayıt olarak durur. Eski kör testlerin dondurma dosyaları eski model dosyalarının
özetlerini taşır; onları yeniden çalıştırmak için gereken 1.0 modelleri `benchmark/microlens_results/wide_v1_0_models.zip` içindedir (`models/`
`.gitignore`'da olduğu için modeller daha önce git'e girmemişti). 1.1 modelleri 26 Aralık 2026'da Windows'ta denendi: `--check` geçti.

## 2. "Eğitimle ortak kimlik bloğu yok" yanlıştı
test9 ve test10 planlarındaki ve `benchmark/end_fetch.py`'deki bu cümle yalnız sonraki basamakların eğitim listeleri için doğrudur. İlk basamağın
(triyaj) eğitimi dışarıda bırakılmamış: test9'da 768/3200, test10'da 186/400 olay triyaj eğitimiyle aynı 50'lik blokta. Ortak olay yok.

| test9 | ortak blok yok | ortak blok var |
|---|---|---|
| görünür gezegen, s ≥ 2,5: aday ya da ağır yoldaş | 0,743 (167) | 0,822 (174) |
| RGES-PIT tek mercek: aday | 0,0148 (1693) | 0,0195 (307) |

Görünür sinyalin gücüne göre dört eşit gruba bölününce fark sırasıyla +0,12; −0,01; +0,03; +0,07: küçük, yönü her grupta aynı değil. Sızıntı
gösterilmedi ama dışlanamaz da. Makalede ortak bloksuz sayı da verilecek.

## 3. "Bulundu" ile "bağlı gezegen olarak bulundu" ayrı
test9'da 341 görünür geniş gezegenin 119'u (0,35) bağlı aday, 138'i (0,40) gezegen sinyali (bağlı mı serbest mi belli değil), 10'u ağır yoldaş.
Beklenen 0,61 saflık yalnız bağlı liste içindir; 0,75 yakalama ile yan yana verilmez.

## 4. Daha adil bir kıyas (sonradan yapıldı)
Eski hattın kısa olay adaylarına yayın ölçütü (Δχ² ≥ 300, art arda 6 nokta) eklenince, test9'da:

| Yöntem | Görünür geniş | Görünür yakın | Beklenen sahte |
|---|---|---|---|
| Eski hat + yayın ölçütü | 0,777 (0,734–0,821) | 0,847 | 9796 |
| Yalnız triyaj + yayın ölçütü | 0,780 (0,737–0,823) | 0,902 | 8071 |
| Zincir (`strong`'a kadar) | 0,754 (0,706–0,799) | 0,842 | 1464 |

Zincirin asıl kazancı budur: benzer yakalamada 6,7 kat az sahte. Azalmanın çoğu parlama ve çift yıldızlardandır. Önceden planlanmadı.

## 5. Plandan sapmalar
- test9 planı zincirin bu makale için değişmeyeceğini söylüyordu; sonra `finite` eklendi ve test10'da sınandı. test10'da zincir yeni olaylarda
  baştan çalıştı, ama yalnız BinML çift yıldız ve tek merceklerinde ve RGES-PIT gezegenlerinde. Son hâlin tamamı tek bir kör testte sınanmadı.
- Saflığın 0,38'den 0,49'a çıkışı zincirden değil tanımdan gelir (yalnız görünür gezegenler, eski çift kaynak kanalı çıkarıldı).
- 24 Aralık dışındaki planlar sonuçlarla aynı commit'tedir; önce yazıldıkları git'ten kanıtlanamaz. Bundan sonra plan ve donmuş betikler
  test çalıştırılmadan önce ayrı commit edilecek.

## Açık kalanlar
- Aynı veriyle eğitilmiş tek sınıflandırıcı kıyası (beş basamak gerekli mi?).
- Gerçek Roman gürültüsü.
- arXiv:2612.39456 (parlamaların mikromercek sanılması) burada okunmadı; atıftan önce doğrulanmalı.
- Denetim, proje testlerinden birinin yeni hedef tablolarında `split` sütunu olmadığı için kaldığını bildirdi; hangi test olduğu burada bulunamadı.
