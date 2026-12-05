# C deneyi · FLAME burun silüeti ve yerel geometri

C, yerel CPU’da çalışır. A, burun odaklı ek aşamadan önceki `3ce04ee` sürümü. B, mevcut burun ağırlıklı FLAME fitting. C, normalde B’den başlayan bağımsız deney. Uygulamanın backend’i veya frontend’i bu dizine bağımlı değil.

## Kamera ve metadata

Altı orijinal JPEG’in EXIF ana ve Exif IFD alanları ayrı ayrı okundu. Cihaz/lens modeli, odak uzaklığı, 35 mm eşdeğeri, dijital zoom, çekim mesafesi veya yön bilgisi bulunamadı. Kareler 1145 veya 1200 piksel genişliğinde ve 1600 piksel yüksekliğinde. Yükleme akışındaki aynı boyutlarda değerlendirme yapıldı. Ölçüm aralığı 1002–1050 × 1400 piksel.

B’nin perspektifi, sabit merkezli pinhole kamera, her kare için ayrı normalize odak, kamera uzaklığı, rotasyon ve görüntü düzlemi ötelemesi kullanır. C poz dönüşümünü B’nin vertex projeksiyonu ve pozitif derinliklerinden geri kazanır. Önce 3B kamera koordinatları yeniden kurulur, ardından FLAME ifade bazı ile dönüşüm ayrılır. B’nin tuttuğu özgün kamera uzayı vertex’leri C’nin başlangıç durumu olarak aynen kullanılır. C kamera, poz ve ifadeyi dondurur; böylece ek silüet kaybı bu parametreleri değiştirerek düşemez. Kamera modeli yine tahminidir.

| Set | Piksel cinsinden uydurulan odak, ön / sağ / sol | Uzaklık, model birimi |
| --- | --- | --- |
| 20.40.00 | 1341 / 1271 / 1387 | 0,460 / 0,316 / 0,333 |
| 20.40.05 | 1336 / 1390 / 1398 | 0,349 / 0,258 / 0,280 |

Odak ve uzaklığı birlikte ±%10 değiştirerek aynı genel büyütmeyi yaklaşık koruyan bir duyarlılık testi yaptım. Altı karede en çok yer değiştiren vertex yaklaşık 7–23 px oynadı. Bu test bir hata aralığı veya fiziksel mesafe ölçümü vermez. Güvenilir intrinsics veya bir ölçek referansı olmadan model birimleri milimetre olarak yorumlanamaz.

## Silüet ve yerel refinement

1. Yerel Pillow ve SciPy, RGB’yi ve EXIF’i okur, görüntüyü hafifçe filtreler ve MediaPipe çevresinde dış kenar arar. İçe doğru yerel cilt örnekleri, dışa doğru renk geçişi ve birden fazla tarama satırında süreklilik gerekir. Ön karede iç kanat ve burun deliği gölgeleri dış kontur olarak kullanılmaz. Çapraz karede FLAME’in dış sınırı ile burun bölgesi izdüşümü karşılaştırılır. Yanağa veya saça ait olabilecek dış kenarlar bu ikinci kontrolde elenir. Kernel ve renk eşikleri cihaz ve aydınlatma çeşitliliği üzerinde doğrulanmış değil.
2. Burun kökü, sırt/kemer, uç ve kanada komşu alt sınır y aralıklarına ayrılır. Kanadın iç kıvrımı ve burun deliği içi için gözlem çıkarılmaz. İki gerçek sette güvenilir dış silüet yalnız sol çapraz karede bulundu. Ön ve sağ çapraz kareler her iki sette de landmark kaybına katılmaya devam etti. İlk sette sol çaprazda dört dış bölge kapsandı. İkinci sette köprü bölgesi elendi ve sırt, uç ve alt sınır kaldı.
3. Ağırlığı artırmak yerine mevcut landmark terimine çift yönlü kontur mesafesi eklendi. Dünya uzayındaki üçgen kenarları perspektifte tarama satırlarıyla kesiştirilir. Her satırda burun tarafındaki en dış kesişim seçilir. Hedef ve mesh noktaları iki yönde en yakın mesafeyle kıyaslanır. Çekimler içinde göz mesafesine göre normalizasyon uygulanır. Fitting her kabul edilen görünümün kaybına eşit görünüm ağırlığı verir.
4. İlk aday mevcut 100 kimlik bileşeni içinde aranır. Burun dışı RMS sınırını ve gerekli silüet kazancını birlikte sağlayan baz adımı bulunamayınca yerel aşamaya geçilir. Yerel aşama, yüzey normali boyunca sınırlı yer değiştirir. En büyük adım 0,010 FLAME model birimidir. Burun maskesi sınırında kübik geçiş ile sıfıra iner. Yer değişiminin büyüklüğü ve bir halka komşularla Laplasyen farkı cezalandırılır. Burun dışı landmark RMS artışı her görünümde 0,3 yüzde puanla sınırlanır.
5. Her kabul adayı nötr mesh’te üçgen normali yönü ve alanı, ayrıca etkilenmiş yüzlerle çakışan komşu olmayan üçgenlerin proper kesişimleri açısından kontrol edilir. A/B’de varsa başlangıçtaki kesişimler yeni kesişim olarak sayılmaz. Kontrol koplanar çakışmaları, tüm eklem/ifade konfigürasyonlarını veya cerrahi geçerliliği garanti etmez. Vertex sayısı, sıra ve üçgen dizisi sabittir.

## Değerlendirme protokolü

- Gerçek setlerde 14 ve 17 manuel dış kontur noktası **fitting tamamlandıktan sonra** okunur ve iki yönde en yakın mesafe hesaplanır. Noktalar A/B karşılaştırmasında da kullanılmıştı. Aynı fotoğraf üzerindeki bağımsız anotasyon, yeni kişinin veya farklı ışığın doğrulamasının yerini tutmaz. Önceki rapordaki yatay tarama RMS’i de ham JSON’da yer alır.
- Üç yöntemin landmark RMS’i aynı MediaPipe gözlemleri, eşleme ve ağırlıklarla hesaplanır. Bu veriler fitting’de de kullanıldığı için bağımsız başarı ölçütü sayılmaz.
- Mevcut sentetik setin üç girdisi ve bilinen nötr FLAME kafası korunmuştur. Görüntü kenarı kabul edilmezse C aynı B mesh’i döndürür ve bunu sonuçta açıkça kaydeder. Ek stres testi aynı 3B kafa, ifade, kamera uzaklığı ve odaklarla +55° / −60° render üretir. Gerçek geometri ve ±75° ortografik profiller her iki sentetik testte yalnız değerlendirmede kullanılır. C, orijinal sentetik sahnenin gerçek kamera parametrelerini fitting’e girdi almaz.
- Zamanlar Mac Apple Silicon CPU’da iki Torch thread ile ölçüldü. A/B hazır MediaPipe verisinden backend fit süresi, C B fitting’i, üç görüntünün yerel açılması, otomatik silüet ve mesh güvenlik kontrolleri dahil. Tepe RSS tüm Python sürecini kapsar. Tarayıcı render süresi hariçtir.

## Tekrar üretme

Deney, mevcut CPU Torch, NumPy ve SciPy ortamını okur. Pillow yalnız ayrı deney ortamında gerekir. Bu komutlar için gereken landmark JSON’ları ve fotoğraflar yereldir. `--reference`, A/B mesh JSON’larının olduğu klasör. `--manual` isteğe bağlı değerlendirme dosyasıdır.

```sh
python -B -m unittest experiments.nose_silhouette.test_refine backend.test_flame -v
python -B experiments/nose_silhouette/evaluate.py \
  --reference /path/to/ab --input /path/to/observations.json \
  --photos /path/front.jpg /path/right.jpg /path/left.jpg \
  --manual /path/to/held-out-outline.json --manual-side 1 \
  --output /path/to/results
```

Sentetik girdi için `--input` verilmez. Bilinen sentetik kimliğin daha geniş açılı test verisi `stress_fixture.py` ile üretilebilir. Yerel sonuç paketi dört açılı gri mesh, burun yakın planı, gerçek çekim kontur panoları, metrikler ve C mesh JSON dosyalarını içerir.

## Karar

C araştırma yöntemi olarak kalmalı. Gerçek görüntülerde manuel 2B dış kontur uyumu iki sette de iyileşti. Mevcut sentetik testte yeterli burun dış kenarı bulunmadığı için 3B burun iyileşmesi yok. Ek geniş açılı sentetik test de bağımsız 3B iyileşmeyi doğrulamadı. Özellikle yalnız tek çapraz görüntüden uyum sağlayan vertex hareketi, görünmeyen tarafta ölçülmüş geometri olarak yorumlanamaz. Burun deliği iç yüzeyi ve ince asimetri bu verilerle doğrulanmadı.
