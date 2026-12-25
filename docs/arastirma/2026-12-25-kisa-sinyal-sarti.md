# Kısa sinyal şartı (`astrai/wide/strong.py`) ve kör test planı

## Ne yapar
GEZEGEN SİNYALİ ADAYI etiketi ancak Δχ² ≥ 300 **ve** art arda en az 6 nokta 3σ üstündeyse kalır; yoksa ZAYIF KISA SİNYAL olur. Eşikler
yayımlanmış serbest gezegen tespit ölçütüdür (Johnson vd. 2020, arXiv:2006.10760); burada ayarlanmadı. Şart test6 olayları görüldükten
sonra denendi, bu yüzden yeni olaylarla sınanıyor. Bağlı gezegen listesine dokunmaz.

## Kör test planı (test7; hiçbir çıktısı görülmeden yazıldı)
- Gerçek TESS parlaması 5000: test6'nın yıldızlarından yeni çekilişler. Yıldızlar ve bazı parlama şekilleri test6 ile ortaktır; gürültü,
  zaman, genlik ve parlaklık yenidir. Tam bağımsız değildir.
- BinML, tohum kayması 4.000.000: 1500 parlama, 1000 tek mercek.
- RGES-PIT: hiçbir listede olmayan 500 serbest gezegen (`benchmark/microlens_targets_strong.csv`).

Parlama oranları, parlaklık dağılımı N(>S) ~ 1/S varsayımıyla ağırlıklıdır (saflık hesabındaki gibi). Ölçütler:
1. Gerçek TESS: şart, parlama başına kısa sinyal oranını ≥ %60 azaltır.
2. BinML parlaması: aynı azalma ≥ %60.
3. Yayın ölçütünü geçen RGES-PIT serbest gezegenlerinin ≥ 0,60'ı aday kalır (sinyal ya da bağlı).
4. BinML tek merceklerinde şart sonrası kısa sinyal oranı ≤ 0,01.

Tek bakış; sonuç ne çıkarsa çıksın yazılır.
