# İkinci olay kuralı: yöntem, geliştirme ölçümü ve önceden yazılmış test planı

Tarih: 2026-12-24. Bu belge test eğrileri indirilmeden önce yazıldı; aynı gün, yine test verisi görülmeden, çift kaynak
koşulu eklendi (sürüm 2, commit 3c59c91) ve çift kaynak modelinin araması düzeltildi (sürüm 3, geçerli olan; ilk sürüm: a95ffb1). Literatür: `2026-12-24-genis-yorunge-literatur.md`.

## Yöntem (donduruldu)

1. İlk PSPL fitinin modeli eğriden çıkarılır, zirvesinin çevresi maskelenir (tE kısa ise 5 tE, uzunsa 1 tE).
2. Kalan bütün sezonlarda, sezon boşlukları dahil, 0,1-100 günlük şablonlarla ikinci bir PSPL aranır; en iyi 4 aday tam fit edilir.
3. Dört koşul birlikte sağlanırsa statü ANOMALİ ADAYI olur: iki olayın da Δχ² ≥ 50; (tE_kısa / tE_uzun)² < 0,03; kısa olayda
   en az 5 nokta; geniş gezegen modeli çift kaynak modelinden Δχ² ≥ 10 daha iyi. Değişen yıldız ve olay yok kuralları önce gelir.
4. Karşılaştırılan iki model de 8 parametrelidir. Gezegen: kaynak akısı ortak, süreler ayrı. Çift kaynak: süre ortak, akılar ayrı.
   Çift kaynak modeli, iki tümseğin de ilk olayın içinde olduğu başlangıçlardan da aranır; gezegen modeli yalnız en iyi başlangıçtan.

Eşikler bu kural için ayarlanmadı: 50 ve 5 projenin eski sınırları, 0,03 RTModel'in gezegen tanımıdır (Bozza 2024). Nokta
koşulu, geliştirme sonuçları görüldükten sonra, gerçek verideki tek noktalık bozulmalara karşı eklendi; yakalamayı düşürür.
Çift kaynak sınırı (10), aynı simülasyonun önceki bir sürümü görüldükten sonra seçildi: aşağıdaki çift kaynak sonucu bağımsız
ölçüm değil, geliştirme sayısıdır. Sürüm 3'te sınır değişmedi.
Kod: `astrai/microlens/second.py`, `vetting._second_check`. Yaklaşım Skowron vd. 2009 ve Oliveira vd. 2025'e dayanır.

## Geliştirme ölçümü

Komut: `python -X utf8 -m benchmark.microlens_second_dev`

| küme | olay | önce | sonra | fark [%95, eşli] |
|---|---|---|---|---|
| gezegensel, hepsi | 842 | 0,444 | 0,518 | +0,074 [+0,057; +0,091] |
| s ≥ 2,5 | 492 | 0,215 | 0,331 | +0,116 [+0,087; +0,144] |
| s < 2,5 | 350 | 0,766 | 0,780 | +0,014 [+0,003; +0,029] |

- Kural 1150 tek mercekte ve 807 değişen yıldızda hiç işaret vermedi. Tek mercekte sıfırın %95 üst sınırı yaklaşık %0,26'dır.
- **Fiziksel sınır.** Fitin ana yıldızdan uzağa oturduğu 447 olayın yalnız 98'inde (%21,9) ana yıldızın izi, gerçek
  parametrelerle bile Δχ² ≥ 50'dir. Arama bu 98 olayın hepsinde ikinci bir olay buldu, kural 74'ünü işaretledi. Kalan %78'de
  eğri tek başına bağlı ve serbest gezegeni ayırmaz.
- **Çift kaynak** (`python -X utf8 -m benchmark.microlens_binary_source --summary benchmark/microlens_results/binary_source_dev.jsonl`):
  iki tümseği de ölçülebilir 801 simüle tek mercek + çift kaynak olayında kuralın eklediği yanlış aday 1 (%0,12); çift kaynak
  koşulu olmasaydı 31 (%3,9). Sürüm 2'de 7 olayda gezegen modeli haksız yere öndeydi: ilk fit iki tümseği birden örtüyordu,
  çift kaynak araması doğru çözüme ulaşmıyordu. Sürüm 3'te böyle 1 olay kaldı. Aynı olayların %18,0'ini eski sınıflandırıcı zaten ANOMALİ ADAYI yapıyor: bu, kuraldan önceki
  sistemin bilinmeyen bir zayıflığıydı ve düzeltilmedi.
- `final_weight` ile ağırlıklı yakalama 0,749'dan 0,770'e çıkar: popülasyonda geniş yörüngeli olayların payı küçüktür.
- Olayların 739'u v2 tablosunda yoktu; bazıları modelin eğitim olaylarıyla aynı 50'lik grubu paylaşıyor olabilir. Bu "önce"
  sütununu etkileyebilir, modelden bağımsız olan ikinci olay aramasını etkilemez.

## Test planı

- **Hedefler:** `benchmark/microlens_targets_test3.csv`, 1500 gezegensel ve 1500 tek mercek. Önceki tablolarla ortak olay ve
  ortak 50'lik grup yok. Seçim yalnız meta tablosuyla yapıldı (`benchmark/microlens_test3_select.py`, tohum 20261224).
  sha256: `5efd22d8374527ac4d8007ffd69b2c00cfb599bb1cf611ccffaf8c807f629f81`
- **Model:** yayımlanan model (`models/microlens_xgb.joblib`, öznitelik sürümü 2). Yeniden eğitim yok.
- **Karşılaştırma:** aynı olaylarda kural olmadan ve kuralla statü (eşli).
- **Birincil ölçüt:** s ≥ 2,5 gezegensel olaylarda ANOMALİ ADAYI oranındaki fark. Başarı: %95 aralığın alt sınırı ≥ 0,05.
- **Güvenlik ölçütü:** kuralın tek merceklerde eklediği yanlış ANOMALİ ADAYI oranı ≤ 0,005.
- **İkincil:** bütün gezegensel olaylar, s < 2,5, ağırlıklı oranlar, ana yıldız izinin ölçülebilir olduğu pay.
- **Kural:** tek bakış. Sonuç ne çıkarsa çıksın yazılır; eşik değiştirilmez. Hatalı satır yalnız aynı kodla yeniden denenir.

## Ölçülmeyenler

- **Çift kaynağın gerçek sıklığı.** Yanlış alarm oranı seçilmiş dağılımlarla simüle edildi; Roman'da kaç çift kaynak olayı
  olacağını ve kaynakların yörünge hareketini içermez. Sonlu kaynak etkisi de modele girmez.
- Yıldız lekesi, püskürme ve aletsel bozulma simülasyonda yok. İlgisiz iki olayın üst üste gelmesi de ayrıca ölçülmedi.
- Bütün veri tek simülatörden (RGES-PIT). Başka simülatör ve gerçek Roman verisi ölçülmedi.
