# Sürüm 2.0'ın eğitimi yeniden üretildi (28 Aralık 2026)

`benchmark/train_v20.py` tek tablodan (`benchmark/microlens_results/v20_train.parquet`, 34.746 satır) bulucuyu, yıldız ayrımını ve iki eşiği baştan
üretir. Dondurulmuş dosyalara dokunmaz; çıktısı `benchmark/results/v20_retrain/` klasörüne gider (git dışında).

    python -X utf8 -m benchmark.train_v20

Bulutta (Linux, 2 çekirdek, 310 sn) sonuç dondurulmuş modelle birebir aynıdır: 34.746 satırda en büyük puan farkı 0, farklı etiket 0, eşikler
0,92853 ve 0,06396. Windows'ta 29 Aralık'ta denendi: 34.746 satırda 120 farklı etiket (%0,35), eşikler 0,92958 ve 0,06816. XGBoost'un rastgele örneklemesi işletim sistemine göre değişebileceği için orada küçük bir fark
çıkabilir; betik farkı yazar.

**Sınır:** tekrar üretim öznitelik tablosundan başlar. Gerçek gürültülü 17.711 satırı ve ana yıldız Δχ²'lerini üreten
adımlar (`benchmark/v13_study/gen13.py`, `benchmark/v20_study/host20.py`) hâlâ buluttaki geçici klasörlere bağlıdır. Benzetim gürültülü 17.035
satır önceki sürümlerin `heavy_train.parquet` tablosundan alındı. Ham veriler depoda değildir.

Bu bir başarı ölçümü değildir. 2.0'ın durumu değişmedi: test14'te 11/12, geçerli sürüm 1.3.
