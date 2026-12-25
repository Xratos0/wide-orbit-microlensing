# Parlama basamağı (`astrai/wide/flare.py`, `flare_fit.py`) ve kör test planı

## Neden
BinML'deki yıldız parlamalarının yaklaşık %30'u gezegen adayı kalıyordu. RGES-PIT setindeki 200 TESS parlama yıldızının hiçbiri aday
olmuyor, çünkü tekrar tekrar parlıyorlar. Zor olan, altı sezonda yalnız bir-iki kez parlayan yıldızlar.

## Ne yapar
En belirgin tepeye ham kadansta üç biçim oturtulur: simetrik mercek benzeri tepe, parlama (hızlı yükseliş, yavaş sönüş) ve zamanda ters
çevrilmiş parlama. Uyum farkları ve genişlik gibi 11 ölçü küçük bir sınıflandırıcıya girer. Zincirin son halkasıdır; yalnız gezegen
adaylarını PARLAMA ŞÜPHESİ yapabilir. Donmuş `triage`, `vet` ve `heavy` değişmez.

## Eğitim (`benchmark/microlens_results/flare_train.parquet`, yalnız önceki basamakların gezegen adayı yaptığı olaylar)
- Parlama: 235 BinML, 189 gerçek TESS (97 yıldızlık eğitim tarafından tek tek kesilmiş 3000 parlamanın aday kalanları).
- Karşı sınıf: RGES-PIT gezegen, serbest gezegen; BinML gezegen, çift yıldız, çift kaynak, patlayan, tek mercek adayları.
- Eşik: çapraz doğrulamada RGES-PIT gezegen ve serbest gezegen adaylarının %1'i kaybedilecek biçimde.

## Kör test planı (test6; hiçbir çıktısı görülmeden yazıldı)
- BinML, tohum kayması 3.000.000: 1000 parlama, 250 gezegen s 2,5–5, 250 gezegen s < 2,5.
- Gerçek TESS: eğitimde kullanılmayan 103 yıldızdan kesilen 2400 parlama; BinML gürültüsü ve takvimiyle.
- RGES-PIT: hiçbir listede olmayan 400 serbest gezegen ve 300 geniş yörüngeli gezegen (`benchmark/microlens_targets_flare.csv`, sha256
  `95dedb20a38c9b456164f245acba95a726daa9518156301a865ba993b1697576`).

Ölçütler ("azalma" ve "kayıp", bu basamaktan önce gezegen adayı olanların payıdır):
1. BinML parlamalarında azalma ≥ 0,70 ve son aday oranı ≤ 0,08.
2. Gerçek TESS parlamalarında azalma ≥ 0,65.
3. RGES-PIT serbest gezegen adaylarında kayıp ≤ 0,025.
4. RGES-PIT geniş yörüngeli gezegen adaylarında kayıp ≤ 0,02.
5. BinML gezegen adaylarında (iki sınıf birlikte) kayıp ≤ 0,02.

## Sınırlar
- TESS parlamalarının şekli gerçektir ama 12 dakikalık kadansa indirilmiştir; genlikleri rastgele ölçeklenmiş, gürültü ve takvim
  benzetimdir. TESS bandı F146'dan mavidir; kırmızı ötede parlamalar daha sönük olur.
- `vet` eğitiminde bu 200 yıldızın bütün eğrileri negatif örnek olarak vardı; bu basamak için test yıldızları yenidir.
- Tek bakış; sonuç ne çıkarsa çıksın yazılır.
