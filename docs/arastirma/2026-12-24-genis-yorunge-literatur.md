# Geniş yörüngeli gezegenlerin mikromercek ön elemesinde kaçması: literatür taraması

Tarih: 2026-12-24. Kapsam: web araması, arXiv metinleri ve Roman belgeleri. ADS atıf taraması yapılmadı; "bulunmadı"
ifadesi "yoktur" demek değildir.

**Soru.** Ön eleme, geniş yörüngeli gezegenleri kaçırıyor: tek mercek fiti ana yıldızın zirvesine değil, gezegenin kendi
kısa zirvesine oturuyor. Bu biliniyor mu, ölçülmüş mü, çözülmüş mü?

## Sonuç

| Parça | Durum | Kaynak |
|---|---|---|
| Olgunun kendisi (yalıtılmış ve yinelenen gezegen olayları) | 1998'den beri biliniyor | Di Stefano & Scalzo I, II |
| Ana yıldızın izinin görülme olasılığı, ayrıklığa göre | Analitik olarak hesaplanmış (120 gözlem/gün, %1 hata; sezon boşluğu ve popülasyon yok): s ≲ 6,5'te neredeyse her zaman, s ≈ 9,2'de %50 (metnin otomatik özetinden) | Han vd. 2005, astro-ph/0409589 |
| Geniş gezegen ile çift kaynağın karışması | Roman kadansında çoğu durumda ayrılıyor; büyük kaynaklarda (ρ = 0,01) q ≲ 1e-4 için sorun sürüyor | Sangtarash & Yee 2025, arXiv:2503.11768 |
| Serbest gezen gezegen sayımına bağlı gezegenlerin karışması | Roman için son kütle fonksiyonu çalışmasında ele alınmıyor (metnin okunan kısmında) | DeRocco vd., arXiv:2505.00092 |
| İki ayrı tümseği otomatik arama | OGLE-IV'te yıldız çiftleri için yapılmış; verim ölçülmemiş | Oliveira vd. 2025, arXiv:2504.21085 |
| Roman'da geniş yörüngeli gezegenlerin ne kadarının yalnız gezegen sinyaliyle bulunacağı | 2023'te yanıtlanması gereken soru olarak yazılmış; yanıtlayan bir çalışma bulunmadı | Yee & Gould, arXiv:2306.15037, son bölüm |
| Roman benzeri veride otomatik sınıflandırıcının bu gruptaki başarısı | Ölçen bir çalışma bulunmadı | aşağıya bakın |

Olgu yeni değil. Boş görünen yer: kaybın Roman benzeri veride ayrıklığa göre **ölçülmesi** ve bunu azaltan, verimi
simülasyonla ölçülmüş bir otomatik adım.

## En yakın çalışmalar

- **Yee & Gould 2023** (metin okundu). Serbest gezen gezegen adaylarının çoğunu geniş yörüngeli gezegenlerin uç hâli sayar;
  ana yıldız olayının gözlem penceresi dışında aranmasını önerir ve yukarıdaki oranı açık soru olarak listeler.
- **Bennett 2026, Sagan yaz okulu sunumu** (metin okundu). RTModel'in, sinyali geniş ayrık gezegen kostiği baskın olaylarda
  zorlandığını, bunların yaygın olmadığını söyler. Güçlü gezegen ve zayıf yıldız sinyalinde ilk tek mercek fitinin
  bozulduğunu, çıkarılacak bölgenin elle seçildiğini, otomatik seçim üzerinde çalışıldığını belirtir. Oran vermez.
- **BinML 2026, arXiv:2612.04300** (metin okundu). Çok geniş çiftlerde başarı düşer (s = 5-12'de 0,328; çoğu yıldız çifti).
  RMDC26 denemesinde ana yıldız genliği en az 0,1 kadir olan olaylar seçilmiştir; yazar bu kesmenin rezonant ve merkezî
  kostik geometrilerini kayırdığını yazar. Yani bizim zorlandığımız grubun önemli bölümü o ölçüme girmez.
- **Roman MSOS belgeleri (IPAC, 2026-10-15)** (metin okundu). Yazılım geliştirme aşamasında. İkinci bir ayrı zirve ya da
  başka sezonda ana yıldız arayan bir adım anlatılmıyor.
- **Oliveira vd. 2025** (metin okundu). Ana tümsek çıkarılıp ikinci tümsek aynı bulucuyla aranır; 107 çift olay. Gezegen
  kütle oranları hedeflenmez, algılama verimi sonraki makalelere bırakılmıştır. Yöntem olarak başlangıç noktamız budur.
- **Khakpash vd. 2021, RTModel (Bozza 2024)** (metin okundu). İkincisi tek mercek fitlerinde yalnız en yüksek zirveyi
  kullanır. İkisi de ayrıklığa göre başarı oranı vermez.

## Bizim verimizde ölçülen (yalnız geliştirme kümesi)

RGES-PIT simülasyonu, 976 gezegensel olay (`ObsGroup_0_chi2` > 160). "Uzak": fit zirvesi gerçek ana mercek zirvesinden
1 tE'den uzak. Ağırlık: simülasyonun `final_weight` sütunu. Aralıklar %95 bootstrap. Test kümesine bakılmadı.

| s | olay | uzak | uzak, ağırlıklı | ANOMALİ ADAYI | KISA OLAY ADAYI |
|---|---|---|---|---|---|
| s < 0,7 | 42 | 0,024 | 0,002 | 0,690 | 0,024 |
| 0,7-1,4 | 238 | 0,000 | 0,000 | 0,903 | 0,004 |
| 1,4-2,5 | 116 | 0,026 | 0,092 | 0,655 | 0,043 |
| 2,5-5 | 198 | 0,449 [0,384-0,515] | 0,582 [0,421-0,715] | 0,348 | 0,359 |
| s ≥ 5 | 382 | 0,775 [0,733-0,817] | 0,788 [0,704-0,865] | 0,160 | 0,715 |
| **s ≥ 2,5** | 580 | **0,664 [0,626-0,700]** | **0,674 [0,587-0,754]** | 0,224 | 0,593 |
| hepsi | 976 | 0,399 [0,368-0,429] | 0,154 [0,114-0,205] | 0,461 | 0,360 |

- Sorun s ≥ 2,5'te toplanıyor. s = 0,7-1,4'te ön eleme olayların %90,3'ünü yakalıyor.
- Ağırlıksız %39,9, popülasyon ağırlığıyla %15,4'e iner. Bennett'ın "yaygın değil" ifadesiyle çelişmez.
- "Uzak" ölçütü zirvenin gezegene ait olduğunu tek tek kanıtlamaz; geometri denetlenen 47 uzak olayın 47'sinde uyumludur.

Komut: `python -X utf8 -m benchmark.microlens_wide_orbit`

## Çözülebilir kısım ne kadar

Denetlenen 45 uzak olayın 16'sında (%36) ana yıldızın sinyali ölçülebilir düzeydedir (Δχ² ≥ 50). Kalanında ışık eğrisi tek
başına gezegenin bağlı mı serbest mi olduğunu söyleyemez. İkinci olay araması bu yüzden kaybın tamamını değil, yaklaşık
üçte birini hedefleyebilir; bu oran 45 olaydan gelir ve belirsizdir.

## Ek: 2026-12-24, kullanıcının ikinci taramasından sonra

Han vd. 2005 en yakın öncüldür: olasılık boşluksuz gözlem için verilmişti. Bizim geliştirme olaylarımızda (gezegen sinyali
χ² > 160, Roman benzeri sezonlar) ana yıldızın izi (Δχ² ≥ 50) s = 2,5-4'te %88, s = 4-6,5'te %58, s = 6,5-10'da %31
olayda ölçülebilir. Ölçütler aynı olmadığından fark doğrudan karşılaştırma değildir.
Yeni yakalanan olaylarda iki zirve arası medyan 38 gündür; %70'inde iki zirve 72 günden yakındır. Kazancın çoğu başka
sezondan değil aynı sezondan gelir (nokta karşılaştırması olmayan ilk kuralda ölçüldü).

## Önerilen çalışma

1. Bütün sezonlarda, ana zirve çıkarıldıktan sonra ikinci tek mercek olayı araması (Oliveira vd. yaklaşımı, gezegen
   kütle oranlarına uyarlanmış). Yanlış alarm için tek mercek, değişen yıldız ve çift kaynaklı olaylar.
2. Verimin s, q ve ana yıldızın Δχ²'sine göre haritası; popülasyon ağırlıklı ve ağırlıksız.
3. Hiç bakılmamış yeni bir RGES-PIT test örneklemi (önceden yazılmış kural, tek bakış) ve 2018 veri yarışması seti.
4. Yazmadan önce ADS atıf taraması ve RGES-PIT ekibine sormak: benzer iş sürüyor olabilir (Bennett, otomatik bölge seçimi
   üzerinde çalışan birinden söz ediyor).

## Kaynaklar

- Di Stefano & Scalzo 1998: https://arxiv.org/abs/astro-ph/9808075 ve https://arxiv.org/abs/astro-ph/9810147
- Skowron vd. 2009 (yalnız özet): https://arxiv.org/abs/0811.2687
- Geniş ayrık gezegenin bağlılığı (Han vd. 2005'i aktarır): https://arxiv.org/abs/1306.1005
- Khakpash vd. 2021: https://arxiv.org/abs/2101.04019
- Yee & Gould 2023: https://arxiv.org/abs/2306.15037
- Bozza 2024, RTModel: https://arxiv.org/abs/2405.04092
- Oliveira vd. 2025: https://arxiv.org/abs/2504.21085
- BinML 2026: https://arxiv.org/abs/2612.04300
- Bennett 2026: https://nexsci.caltech.edu/workshop/2026/talks/20260721/Invited_talk_slides_DavidBennett_122.pdf
- MSOS olay hattı: https://roman-docs.ipac.caltech.edu/data-handbook/roman-wfi-data-pipelines/galactic-bulge-survey-pipelines/msos-event-pipelines
