# Adaptive Nose Refinement

Bu deney, 3Stack’in MediaPipe + FLAME Open üretim çıktısı B üzerinde çalışır. E0’ın dış kontur ve sabit kamera yaklaşımı, bölgesel ve geri çevrilebilir adaylara ayrıldı. A, B, C, D, E0 ve Pixel3DMM deneyleri korunur. Bu klasördeki kod CPU üzerinde çalışır ve yeni bir model gerektirmez.

## Bölgesel kabul

- Köprü, sırt ve kemer için B geometrisi üzerinde yumuşak, sonlu destekli derinlik tabanları oluşturulur. X ve Y bileşenleri sabit kalır. Hareket alanı kemer tipi sınıflandırması, simetri hedefi veya estetik şablon kullanmaz.
- Uç, kanatlar ve taban ayrı değerlendirilir. Dış kontur bu bölgelerin ayrı yüzeylerini güvenilir biçimde ayıramadığından bu sürümde koruyucu maskeyle sabitlenir. Üç bölgenin landmark üçgenleri ve uç/kanat yüzey vertex’leri maskenin dışında tutulur. Dorsal maskelerin sınırları bu vertex’lerden uzaklığa bağlı olarak yumuşatılır.
- İki çapraz görünümde de güvenilir, burnun dış sınırına ait bir kontur gerekir. Tek görünümde destek veya yalnızca landmark varsa sonuç B’nin kendisidir. Burun dışındaki landmark’lardan kamera tahmin edilir. Ön ve çapraz açılar, işaret ve açı büyüklüğü bakımından kontrol edilir. Burun optimizasyonu sırasında kameralar sabit tutulur.
- Her bölge için küçük derinlik değişimlerinin görünür konturu ne kadar oynattığı ölçülür. Kamera ölçeği veya konumundan gelebilecek yaklaşık doğrusal fark, kontur dizisinden çıkarılır. İki çapraz görünümün aynı işaretli değişimi önerip önermediği, kaç satırın bölgeye duyarlı olduğu ve iki alternatif, burun dışı kamera çözümünde önerinin ne kadar değiştiği kaydedilir. Güven skoru bu gözlemlerden hesaplanan deneysel bir derecelendirmedir.
- Adayın iki çapraz konturda eğrilik hatasını azaltması gerekir. Ham kontur hatası ve ön dahil üç görünümün landmark uyumu da kontrol edilir. Korumalı landmark projeksiyonları aynı kalır. Deformasyon en fazla 0,0075 FLAME model birimidir. Yeni kesişme, ters veya dejenere üçgen saptanan aday elenir. Bu denetimler 3B şeklin doğruluğunu tek başına kanıtlamaz.

## Veri ayrımı ve ölçüm

Geliştirmede önceki E0 raporundaki 12 sentetik örnek tekrar kullanıldı. İlk ayarda iki kemerli örnek ve bir düz örnek hareket etti. Bölgesel minimum adım 0,00125’ten 0,0018 model birimine çıkarıldı ve alt burun maskesi sıkılaştırıldı. Geliştirme setinde iki kemerli örnek hareket etti. Ardından `policy.json` sabitlendi. Bağımsız sonuçlara bakılarak eşik değiştirilmedi.

Bağımsız sette altı tipin her biri iki yeni FLAME kimliği üzerinde üretildi. Kemer, yamukluk, tek taraflı kanat, genişlik, düzlük ve kalkıklık için yeni profil fonksiyonları ve kimlik, kamera ve ifade değerleri kullanıldı. Bilinen 3B referanslardan üretilen 0° ve ±45° RGB görüntüleri ve 0,38 px gözlem gürültülü landmark projeksiyonları fitting girdisiydi. ±25° ve ±65° yalnızca değerlendirmede kullanıldı. Sentetik şekiller tek ve bilinen bir 3B yüzeyden çizildi. Bu protokol gerçek fotoğrafta MediaPipe algılama hatalarının dağılımını kapsamaz.

Entegrasyon değerlendirmesi, iki yeni kemerli örnekte de iyileşme ve toplam E0 sırt kazanımının en az yarısını korumayı gerektirir. Düz/yamuk referanslarda sırt ve kemer hatasına 0,2 × 10⁻³ model birimi tolerans tanınır. Toplam burun yüzeyinde gerileme, tip veya taban kaybı ve topoloji ihlali kontrol edilir. Gerçek fotoğrafta en az bir güvenilir ve uygulanabilir vaka aranır. Gerçek setlerin manuel konturları aday kabulüne verilmez. İki gerçek sette B ve adaylar ortak sabit perspektif ile değerlendirilir. Ölçülen sol çapraz kontur uyumu, gerçek 3B tarama yerine geçmez.

## Yeniden üretim

Mevcut Python ortamındaki PyTorch, NumPy, SciPy ve Pillow yeterlidir. Önceki E0 tatbikatının yerel vaka klasörleri ve mevcut iki fotoğraf seti kullanılır. Sonuç klasöründe her vaka için `result.json`, bütün bağımsız ölçümler için `validation.json` bulunur.

```sh
out=/private/tmp/3stack-adaptive-nose
python -m experiments.adaptive_nose.replay --model backend/models/flame-2023-open.npz \
  --cases /private/tmp/3stack-e0-validation/cases --policy experiments/adaptive_nose/policy.json \
  --output "$out/dev-frozen"
python -m experiments.adaptive_nose.validate --model backend/models/flame-2023-open.npz \
  --policy experiments/adaptive_nose/policy.json --real /private/tmp/3stack-e0-validation/cases \
  --manual /private/tmp/3stack-pixel3dmm/results --output "$out/holdout"
node experiments/adaptive_nose/render.cjs "$out/holdout" /private/tmp/3stack-uv-comparison \
  http://127.0.0.1:5183 /path/to/node_modules/playwright
```

Avatar deneyi mevcut FLAME geometri ve doku kodunu çalıştırır. Gerçek çekimlerin kamera matrisi, kare boyutu ve kırpması kaynak, gri mesh ve dokulu avatar panelinde aynı tutulur. Kamera gerçek görüntüden tahmin edildiği için mutlak optik kalibrasyon varsayılmaz. Tarayıcı testinde ağ localhost ile sınırlıdır.

## Bağımsız sonuç

**Üretim B korunuyor.** Adaptif yöntem ilk yeni kemerli örnekte kıvrımı E0’dan daha yakın biçimde geri getirdi. İkinci kemerli örnekte konturun bir tarafı yalnızca iki destek satırı sağladı ve B korundu. Düz 2 ve Asimetrik 2 örneklerinde iki görünüm aynı yönde değişim önerdiği halde sırt geometrisi kötüleşti. Bu durumda üretim özelliği veya kullanıcı seçimi eklemek için yeterli kanıt oluşmadı.

Dondurulan politika SHA-256 değeri `f35cb0caf0e30af15f967ce273e820e4c6bc7b6f94b54ef43fd80ad2b77cd4c6`. Geliştirme örneklerinde iki kemerli vaka hareket etti. Bağımsız sette 12 sentetik vakanın üçünde yalnızca kemer bölgesi hareket etti. Gerçek iki sette geometrik çıktı başlangıç B ile birebir kaldı.

### Sentetik 3B ve bağımsız açı ölçümleri

3B değerler 10⁻³ FLAME model birimidir. Tabloda hata düşük olduğunda sonuç daha iyidir.

| Medyan ölçüm | B | E0 | Adaptif |
| --- | ---: | ---: | ---: |
| Burun yüzeyi RMS | 1,441 | 1,390 | 1,324 |
| Burun sırtı şekli RMS | 0,485 | 0,529 | 0,711 |
| Kemer yüksekliği mutlak hatası | 0,413 | 0,523 | 0,845 |
| Köprü yüzeyi RMS | 1,170 | 1,129 | 1,170 |
| Sırt yüzeyi RMS | 1,267 | 1,302 | 1,333 |
| Uç yüzeyi RMS | 0,992 | 1,097 | 0,992 |
| Taban yüzeyi RMS | 1,023 | 0,994 | 1,023 |
| Kanat yüzeyi RMS | 1,257 | 1,208 | 1,257 |
| ±25° ve ±65° dış profil RMS | 0,772 | 0,879 | 0,695 |
| ±25° ve ±65° burun izdüşümü RMS, px | 1,957 | 1,668 | 1,710 |

Uç, taban ve kanat yüzeyi RMS’leri adaptif yöntemde her örnekte B ile aynı kaldı. İki kemerli testte E0’ın sağladığı toplam sırt RMS kazanımının %75,3’ü korundu. Bu kazanım tek örnekte toplandı ve iki örnekte de iyileşme koşulu sağlanmadı. Ortalama veya medyan yüzey hatasının azalması, düz ve asimetrik vakalardaki bozulmaları kapatmıyor.

| Bağımsız örnek | Hareket | Sırt şekli RMS B / E0 / adaptif | Kemer yüksekliği hatası B / E0 / adaptif |
| --- | --- | --- | --- |
| Kemerli 1 | Kemer | 3,933 / 1,602 / 0,433 | 6,535 / 3,051 / 0,386 |
| Kemerli 2 | B korundu | 5,568 / 3,249 / 5,568 | 9,756 / 6,101 / 9,756 |
| Yamuk 1 | B korundu | 0,593 / 0,457 / 0,593 | 1,380 / 1,090 / 1,380 |
| Yamuk 2 | B korundu | 0,906 / 1,513 / 0,906 | 1,313 / 1,551 / 1,313 |
| Asimetrik 1 | B korundu | 0,281 / 0,561 / 0,281 | 0,209 / 0,074 / 0,209 |
| Asimetrik 2 | Kemer | 0,301 / 0,497 / 1,469 | 0,385 / 0,461 / 1,971 |
| Geniş 1 | B korundu | 0,038 / 0,467 / 0,038 | 0,017 / 0,399 / 0,017 |
| Geniş 2 | B korundu | 0,028 / 0,297 / 0,028 | 0,057 / 0,013 / 0,057 |
| Düz 1 | B korundu | 0,376 / 0,196 / 0,376 | 0,418 / 0,032 / 0,418 |
| Düz 2 | Kemer | 0,321 / 0,397 / 0,828 | 0,177 / 0,966 / 1,272 |
| Kalkık 1 | B korundu | 1,311 / 0,925 / 1,311 | 0,408 / 0,212 / 0,408 |
| Kalkık 2 | B korundu | 1,218 / 1,023 / 1,218 | 1,281 / 0,586 / 1,281 |

Düz 2’de referans yüksekliği 0,074, B 0,251 ve adaptif 1,347 oldu. Asimetrik 2’de referansın işaretli sırt sapması −0,574 iken adaptif sonuç +1,398 oldu. İki adayın bulgusal güven skorları sırasıyla 0,845 ve 0,803 idi. Bu örneklerde iki görünümün tutarlılığı ve kamera perturbasyonuna karşı kararlılık, öz örtülme ve farklı kenar vertekslerinin konturu belirlemesi nedeniyle yanlış kabulü elemedi. Bu skor bir olasılık veya klinik güvence değildir.

### Gerçek fotoğraf setleri

| Set | Kontur kararı | Ortak kamerada B | Ortak kamerada E0 | Ortak kamerada adaptif |
| --- | --- | ---: | ---: | ---: |
| 1 | İki otomatik konturdan biri buruna ait dış sınır denetimini geçemedi. | 22,16 | 12,56 | 22,16 |
| 2 | İkinci çapraz kontur bağlı kenar kanıtı eşiğinin altında kaldı. | 22,98 | 10,14 | 22,98 |

Tablodaki manuel sol kontur RMS’i kaynak fotoğraf pikseli cinsindendir. Gerçek fotoğraflarda kamera ve perspektif tahminidir. Görüntüler, aynı tahmin edilen kamera ile sabit ışıkta yeniden çizildi. Üretim doku koduyla hazırlanan avatarlar gerçek 3B anatomi doğrulaması sağlamaz.

### Doğrulama ve süre

- Tüm vakalarda konturlar kaldırılarak kontrol tekrarlandı. Adaptif dönüş B nesnesini ve geometrisini aynen korudu.
- Kabul edilen bütün adaylar 5.023 vertex, 9.976 üçgen, aynı üçgen sıralaması, aynı X/Y konumu ve burun dışı koordinatları korudu. Ters veya dejenere üçgen ve yeni kesişme sayısı sıfır.
- İki gerçek sette B, E0 ve adaptif avatarlar GLB olarak yazıldı ve tekrar açıldı. UV dizileri eşleşti. Her modelde altı göreli kontrol geometriyi değiştirdi ve sıfırlama ilk konumu birebir geri getirdi.
- M5 CPU’da adaptif aşamanın 12 sentetik vaka medyanı 79,8 ms. Süreye B fitting, dış kontur çıkarımı, dosya yazma ve tarayıcı dokulama dahil değildir.
- 24 Python testi geçti. Çalışma ağacındaki üretim backend ve frontend dosyaları bu görevde değiştirilmedi. Fotoğraflar yerelde kaldı.
