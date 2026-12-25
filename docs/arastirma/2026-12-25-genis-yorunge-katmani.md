# Geniş yörüngeli gezegen katmanı (`astrai/wide`), sürüm 2

Tarih: 2026-12-25. Mevcut mikromercek hattını değiştirmez, çıktısının üstünde çalışır.

## Neden
Geliştirme tablosunda s ≥ 2,5 olan 492 gezegenin 329'u, ikinci olay kuralından sonra bile ANOMALİ ADAYI olmuyor.
Bunların yaklaşık 297'sinde fit gezegenin kendi kısa tepesindedir: sinyal bulunuyor, ama sistem onu gezegen adayı diye
adlandırmıyor. Simülasyonda KISA OLAY ADAYI alan tek merceklerin %92'si de 13 Jüpiter kütlesinin altındadır.

## Ne yapar
- BAĞLI GEZEGEN ADAYI: mevcut hat ANOMALİ ADAYI der ve ya puan ikinci kapıyı geçer ya da ikinci olay aramasındaki model
  karşılaştırması gezegeni çift kaynağa Δχ² ≥ 10 ile yeğler.
- GEZEGEN SİNYALİ ADAYI: 22 öznitelikli model "eğride gezegen sinyali var" der. Bağlı mı serbest mi belirsiz. Pozitif sınıf, ana
  merceği yıldız olan gezegenli olayları ve 13 Jüpiter'den hafif tek mercekleri birlikte içerir; puan mercek kütlesini ölçmez.
- ÇİFT KAYNAK ŞÜPHESİ: ANOMALİ ADAYI ama iki koşul da sağlanmıyor. Aday sayılmaz, ayrı listelenir.

Sürüm 2'de 801 simüle çift kaynak eğitime negatif olarak eklendi (ağırlık 3). Eşikler train bölümü ve bu
çift kaynaklarla seçilir (çift kaynakların zemini train ve dev eğrilerindendir; test3 ile ortak olay yoktur): aday oranı
yıldız merceklerde ≤ %2, değişen yıldızda ≤ %0,5, çift kaynakta ≤ %5; ikinci kapı train gezegenlerinin %2'sini şüpheliye düşürür.

## Geliştirme ölçümü (dev, %95 grup bootstrap)
| küme | olay | ANOMALİ + KISA OLAY | sürüm 1 | sürüm 2 |
|---|---|---|---|---|
| gezegen, s ≥ 2,5 | 580 | 0,817 | 0,890 | 0,862 [0,834; 0,889] |
| gezegen, 2,5 ≤ s < 5 | 198 | 0,707 | 0,894 | 0,818 [0,763; 0,867] |
| gezegen, s ≥ 5 | 382 | 0,874 | 0,887 | 0,885 [0,851; 0,915] |
| yıldız / kahverengi cüce mercek | 546 | 0,040 | 0,026 | 0,027 [0,015; 0,042] |

Bu satırlar ikinci olay aramasından öncedir; sürüm 2'nin fiziksel koşulu burada çalışmaz, yani tablo onu eksik gösterir.
Sayılar Linux'ta xgboost 3.4.1 ile alındı; Windows'ta aynı sürümle küçük farklar görüldü.

## Çift kaynak
| benzetim | sürüm 1 aday | sürüm 2 aday |
|---|---|---|
| proje benzetimi (801; sürüm 2 her olayda eğitime girmediği modelle) | 0,342 | 0,089 |
| bağımsız benzetim, 500 yeni olay (`benchmark/wide_independent_sim.py --start 5000`) | ölçülmedi* | 0,070 [0,048; 0,094] |

\* Aynı benzetimin parametreleri biraz farklı bir önceki denemesinde (500 olay) sürüm 1 0,384, sürüm 2 0,038 verdi.

Sürüm 2'deki 0,089'un 0,075'i eski hattın ANOMALİ ADAYI kararından, 0,014'ü yeni modelden gelir. Aynı bağımsız benzetimde
geniş gezegenlerin aday oranı 0,892 [0,862; 0,920]. Orada gezegen iki ayrı merceğin toplamıdır (kostik ve sonlu kaynak yok), bu
yüzden sayı gerçekten kolay bir durumu gösterir.

## Kör test (test3) ölçütleri, eğriler indirilmeden yazıldı
- İkinci olay kuralı: 2026-12-24 planındaki ölçütler değişmeden.
- Katman: s ≥ 2,5'te aday oranının %95 alt sınırı ≥ 0,80 ve yıldız / kahverengi cüce merceklerde üst sınır ≤ 0,06.
- Tek bakış. Sonuç ne çıkarsa çıksın yazılır, eşik değiştirilmez.

## Kör test sonucu (test3, tek bakış, 2026-12-25)
3000 yeni olay, hatalı satır 0. Koşu bulut ortamında (Linux) yapıldı; kod, model ve satır özetleri
`benchmark/microlens_results/test3_freeze.json` ve `benchmark/microlens_dev_log.md` içindedir.

| ölçüt | sonuç | sınır | |
|---|---|---|---|
| kural: s ≥ 2,5'te ANOMALİ ADAYI artışı | +0,131 [0,110; 0,154] | alt sınır ≥ 0,05 | geçti |
| kural: tek mercekte eklenen yanlış | 0/1500 | ≤ 0,005 | geçti |
| katman: s ≥ 2,5'te aday oranı (884 gezegen) | 0,891 [0,869; 0,912] | alt sınır ≥ 0,80 | geçti |
| katman: yıldız merceğinde aday oranı (781) | 0,023 [0,013; 0,035] | üst sınır ≤ 0,06 | geçti |

Ek döküm (ölçüt değildir, bakıştan sonra alındı): ANOMALİ ADAYI ya da KISA OLAY ADAYI oranı 0,834; katmanın ona göre eşli kazancı
+0,058 [0,040; 0,077]. Adaylık 0,891'in 0,362'si BAĞLI GEZEGEN ADAYI, 0,529'u GEZEGEN SİNYALİ ADAYI. Popülasyon ağırlığıyla
aday oranı 0,802 [0,736; 0,863]. Test çift kaynak içermez. Bu olaylar artık görülmüştür; yeni bir sürüm için yeni liste gerekir.

## Sınırlar
- Bağlı/serbest ayrımı bu özniteliklerle zayıftır (AUC 0,71; sürüm 1'de ölçüldü), bu yüzden etiket verilmez.
- Popülasyon ağırlığıyla sürüm 1 adaylarının yaklaşık %27'si yıldız merceğiydi; sürüm 2 için yinelenmedi. Çift kaynağın
  gerçek sıklığı bilinmiyor.
- Paydada yalnız `ObsGroup_0_chi2 > 160` gezegenler vardır; bu bir tespit verimi değildir.
- `--train` satır dosyasındaki test satırlarını da okur ve hemen atar; eğitime, eşiğe ve ölçüme girmezler.
- Gerçek Roman verisi, yıldız lekesi, püskürme ve aletsel bozulma ölçülmedi.

## Komutlar
    python -X utf8 -m astrai.wide.triage --train
    python -X utf8 -m astrai.wide.triage --parquet DOSYA.parquet --event OLAY
    python -m pytest tests/wide -q
    python -X utf8 -m benchmark.wide_blind_test --freeze | --run --workers 4 | --final
