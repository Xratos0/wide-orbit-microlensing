# Gerçek Roman gürültüsünde kör test planı (test11)

Teste girecek 17 dedektörün hiçbir kataloğu indirilmeden ve hiçbir test11 olayı üretilmeden yazıldı. Bu dosya, betik ve sürüm 1.2 adayı test
çalıştırılmadan önce ayrı bir commit olarak GitHub'a gönderilir.

## Soru
Şimdiye kadarki testlerin gürültüsü benzetimdi. Aynı olaylar gerçek Roman ölçüm gürültüsüyle gözlenirse sistem ne kaybeder?

## Gerçek gürültü
MAST program 1055 (M13 kümesi, devreye alma): F146, 66 saniyelik pozlar, 1,37 dakikada bir, yaklaşık 17,5 saatlik iki blok. Dedektör başına 1468
poz kataloğu. Yıldız başına z = (akı − ortanca) / bildirilen hata; 9'da 1 seyreltilince GBTDS aralığına (12,3 dakika) gelir. `wfi09` geliştirmede
kullanıldı ve test dışıdır. Yarım kadirlik kutuda rastgele tek bir gerçek yıldız seçilir; olayın bütün gürültüsü o yıldızın dizilerinden, rastgele
sıra ve kaydırmayla gelir. Kataloğun işaretlediği noktalar da tutulur (sistem işaretleri görmez). 12 dakikada özilintisi 0,3'ü aşan yıldız gerçek
değişen sayılıp atılır; sayısı bildirilir.

## Olaylar ve kipler
BinML, tohum kayması 8.000.000: 1500 düz yıldız, 1500 tek mercek, 500 çift yıldız, 600 geniş (s 2,5–5) ve 300 yakın gezegen. Her olay beş kipte:
G (benzetim gürültüsü), K (gerçek gürültü, hatalar o parlaklıkta ortanca saçılmaya ölçekli) ve R (gerçek gürültü, hatalar kataloğun bildirdiği gibi);
p eki `prepare` uygulanmış demektir: G, Gp, K, Kp, Rp.

## Sınananlar
- **Sürüm 1.2 adayı** = `prepare` (yıldıza göre hata ölçekleme, komşusundan destek görmeyen 5σ'lık tek noktaların atılması) + sürüm 1.1. Modeller aynı.
- Sürüm 1.1 (K kipi) aynı ölçütlerle bildirilir; kararı etkilemez.

## Ölçütler (Kp kipi; aday = BAĞLI GEZEGEN ya da GEZEGEN SİNYALİ, `finite` dahil)
1. Geniş gezegenlerde aday ya da ağır yoldaş oranı G'ye göre en çok 0,07 düşer (eşleştirilmiş fark).
2. Tek mercekte aday oranı ≤ 0,02.
3. Düz yıldızda aday oranı ≤ 0,002.
4. Çift yıldızda aday oranı ≤ 0,08.
5. `prepare` temiz veride zarar vermez: geniş gezegenlerde Gp − G ≥ −0,02.

Beşi de geçerse 1.2 geçerli sürüm olur. Biri kalırsa 1.1 kalır ve sonuç yine yazılır. Tek bakış.

## Geliştirmede görülen (wfi09, sınıf başına 120 olay; `finite` öncesi)
Geniş gezegen G 0,858, K 0,683, Kp 0,833, Gp 0,875; tek mercek K 0,025, Kp 0,008; düz yıldız hepsinde 0. Ölçütler bu değerler bilinerek seçildi.
İlk kurguda bir eğriye yüzlerce yıldızın gürültüsü karışıyordu ve tek mercekte sahte oranı 0,40 çıkıyordu; gerçek bir eğri tek yıldıza ait olduğu
için bu düzeltildi.

## Bilinen sınırlar
Günler ve sezonlar arası özilintili hatalar 17 saatlik bloklarda ölçülemez. Ölçümler L2 kataloglarının açıklık fotometrisidir; resmî GBTDS fotometrisi
farklı olacaktır. M13 şişkin bölge değildir. Aynı yıldızın gürültüsü bir olay içinde yinelenir. Gürültü taban kadirine göre seçilir, olay parlarken
değişmez. Asteroit geçişi ve komşu değişen yıldız yoktur.
