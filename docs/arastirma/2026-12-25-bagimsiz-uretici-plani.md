# Bağımsız üretici testi: plan (hiçbir model çıktısı görülmeden yazıldı)

## Neden
Eleme basamağının çift yıldız, patlayan yıldız ve çift kaynak sonuçları, eğitimi de üreten kendi benzetimimizden geliyor.
Burada aynı donmuş modeller, başka birinin yazdığı üreticiyle sınanacak: BinML (Bhatia, arXiv:2612.04300, MIT, commit 10b2446).
Mercek parametreleri, eğri şekilleri, karışma, gürültü ve gözlem duraklamaları onun değiştirilmemiş işlevlerinden gelir.
Mercek hesabı kitaplığı bizimkiyle akrabadır; bağımsızlık bu noktada kısmidir.

### BinML'e eklediklerimiz
- Tek sezon yerine altı Roman sezonu; tekrarlayan patlamalar ilk sezondan başlar.
- s 5–15 gezegen bölgesi (BinML s ≤ 5) ve çift kaynak sınıfı (BinML'de yok).

### BinML'den ayrıldığımız ayarlar
- Taban kadiri 17,5–24,5 (BinML: 17,5–26,5). En sönük kaynaklar sınanmaz.
- BinML'in S/N ≥ 3 nokta kesimi kapalı; yalnız ölçülen akısı pozitif olmayan ve doygun noktalar atılır. Kesim, sönük kaynakta
  yalnız yukarı saçılan noktaları bırakır ve tabanı kaydırır.
- Yalnız F146 bandı kullanılır; karışan ışığın renk farkı sıfırdır.
- Çift yıldız ve gezegen, q ve s aralıkları ayrı ayrı çekilir; aralık içinde dağılım BinML'inki gibi log-düzgündür.
- Parlamalarda saptanabilirlik toplam sinyale bakar (BinML yalnız parlama kısmına bakar).
- Sapma ölçümü, sinyal görülen bütün sezonlarda birlikte yapılır (BinML tek sezonda yapar).

Bu yüzden sonuçlar BinML'in yayımlanmış sayılarıyla doğrudan karşılaştırılamaz.

## Veri (`benchmark/vet_binml_rows.py`, tohum 4242)
Çift yıldız (q ≥ 0,03) 1500; gezegen (q < 0,03, sapması saptanabilir) s 2,5–5: 500, s 5–15: 250, s < 2,5: 300; tek mercek 1000;
patlayan yıldız 800; yıldız parlaması 300; uzun dönemli değişen 300; çift kaynak 400.
Olayın saptanabilirliği BinML kuralıyla: Δχ² ≥ 250 (kısa olaylarda 80) ve genlik ≥ 0,015 kadir.

## Ölçütler (triage + eleme, modeller ve eşikler değişmeden)
1. Çift yıldızlarda son aday oranı ≤ 0,05.
2. Çift yıldız adayları eleme ile en az %60 azalır.
3. Patlayan yıldızlarda son aday oranı ≤ 0,02.
4. s 2,5–5 gezegenlerde son aday oranı ≥ 0,74 (kör testteki 0,84'ten en çok 10 puan düşük).
5. Tek merceklerde son aday oranı ≤ 0,05.

Parlama, uzun dönemli değişen, çift kaynak, s < 2,5 ve s 5–15 sonuçları ölçütsüz raporlanır.

## Karar
- 1, 2 veya 3 kalırsa eleme kendi benzetimimize aşırı uymuş demektir: öznitelikler yeniden tasarlanır, yeni model eklenmez.
- 4 veya 5 kalırsa sorun triage'ın gözlem aralarına ya da gürültüye duyarlılığıdır; önce o incelenir.
- Hepsi geçerse kısa makale (RNAAS) taslağına ve RGES-PIT ile iletişime geçilir.

Tek bakış; sonuç ne çıkarsa çıksın yazılır.
