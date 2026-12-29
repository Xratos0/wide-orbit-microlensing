# Lisans ve atıf kontrolü (28 Aralık 2026)

Sonuç: kullanılan hiçbir kaynakta bilimsel yayını engelleyen bir şart bulunmadı. Bir veri setinin lisansı yazılı değil (FalsePositives).

| Kaynak | Lisans | Ne yapmalı | Dayanak |
|---|---|---|---|
| RGES-PIT/MachineLearning | CC0 1.0 | Zorunlu atıf yok; veri seti, gulls ve SynthPop'a atıf verildi | veri setinin README dosyası |
| RGES-PIT/FalsePositives | **yazmıyor** | Atıf ve teşekkür verildi; ham eğriler depoda paylaşılmamalı, istenirse yazarlara sorulmalı | veri setinin README dosyası |
| Roman M13 (MAST, program 1055) | CC0 (MAST'ın genel kuralı) | Roman teşekkür metni ve MAST DOI'si | roman-docs.stsci.edu/acknowledgements, archive.stsci.edu/publishing |
| BinML | MIT | Makalesine atıf (arXiv:2612.04300; SSRN doi:10.2139/ssrn.7295158) | GitHub |
| pyAethra 0.3.0 | MIT | Depoya atıf | GitHub |
| VBMicrolensing | LGPL-3.0 | Bozza 2010, 2018, 2025 | GitHub |
| SynthPop (veriyi üretenlerin aracı) | GPL-3.0 | Klüter ve ark. 2025 | GitHub |
| gulls (veriyi üretenlerin aracı) | sayfasında yazmıyor | Penny ve ark. 2013, 2019 | gulls-microlensing.github.io |

## Notlar
- FalsePositives eğrileri ham gözlem değildir: OGLE ve UKIRT eğrileri Gauss süreciyle yeniden örneklenmiş, Roman filtrelerine çevrilmiş,
  parlaklıkları kaydırılmıştır; parlamalar TESS'tendir. Makalede "gerçek yıldız eğrisi" derken bu belirtilmelidir (taslağa eklendi).
- MachineLearning kartı, setin "test ve geliştirme amaçlı" olduğunu ve benzetim örneklemesinin yanlılıklarına dikkat edilmesini söyler.
- arXiv:2612.39456 (Celiński ve Poleski, 23 Aralık 2026): parlamaların kısa mikromercek olayı sanılması. Yöntemimizle çakışmıyor, parlama testimizi
  destekliyor. Yalnız özet ve arama sonucundaki parçalar okundu; taslakta bir cümleyle atıf verildi.
- arXiv:2612.27726 açılamadı. Taslakta kullanılmıyor.

- 29 Aralık: `demo/microlens.json` içindeki tek FalsePositives eğrisi (`ev-a0b1d9659f8c9b5e`) çıkarıldı; demoda 7 olay kaldı. Eğri eski
  commit'lerde (5aa8fd0 ve sonrası) durur, geçmiş yeniden yazılmadı. Depodaki öbür FalsePositives kayıtları eğri değil, eğrilerden hesaplanan özniteliklerdir.

## Elle yapılacak
- M13 verisi için DOI: 24.956 gözlem MAST'ın yaklaşık 10.000 gözlemlik sınırını aşıyor, siteden üretilemez. archive@stsci.edu adresine toplu DOI
  isteği gönderilecek (metin: `docs/makale/mast_doi_istegi.txt`); gelen DOI taslaktaki yere yazılacak.
- Penny ve ark. 2013 dışındaki yeni kaynakların ayrıntıları bu kontrolde görüldü; Penny 2013'ün yazar sırası ayrıca doğrulanmalı.
