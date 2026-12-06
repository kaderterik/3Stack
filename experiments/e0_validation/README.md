# E0 bağımsız burun geometrisi doğrulaması

Bu deney, önceki Pixel3DMM analizindeki E0 ayarlarını korur. Üretim B, her fotoğrafın perspektifini ve ortak FLAME Open kimliğini hesaplar. E0 aynı B kafasını alır, burun dışındaki noktalardan kameraları tahmin eder ve sabitler. Burun landmark’ları ile güvenilir dış konturları kullanarak yalnızca kompakt burun alanındaki vertex’leri hareket ettirir. Yer değiştirme alanına Laplasyen cezası uygulanır. Hedef şekle, simetriye veya estetik burun oranlarına yönelten bir terim bulunmaz. Pixel3DMM çıkarımı bu doğrulamada kullanılmaz.

## Veri ve ölçüm

- Altı şeklin her biri iki yeni sentetik kimlikte oluşturulur. Örnekler kemerli, yamuk, tek tarafı asimetrik, geniş, düzleştirilmiş ve kalkık burun geometri değişiklikleridir. Yeni kimlik katsayıları, kompakt analitik burun profilleri, bakış parametreleri ve hafif ifade farkları kullanılır. Bir geniş referansın başlangıç deformasyonu ters üçgen oluşturduğu için, B ve E0 fitting çalıştırılmadan önce değişiklik genliği %75’e indirildi.
- Her sentetik testin fitting girdisi 0°, +45°, −45° olmak üzere üç RGB render ve bu karelerde bilinen kameradan türetilen, 0,30 px standart sapmalı gözlem gürültüsü eklenmiş yüz landmark’larıdır. Böylece bu deney geometrik fitting’i izole eder. Gerçek fotoğraf kalitesinde MediaPipe başarımı hakkında tek başına sonuç vermez.
- Sentetik 3B referans, vertex ve landmark ölçümleri için doğrudan karşılaştırılır. ±25° ve ±65° yalnızca değerlendirmede çizilir. Bu açılarda dış profil RMS’i burun sırtı yüksekliği bandından, reprojection RMS’i burun landmark’larından hesaplanır. E0 fitting, bu açıları veya referans vertex’lerini görmez. Kemer yüksekliği referansın en büyük işaretli sırt sapması noktasından, sırt şekli hatası uçlar arasındaki kiriş çıkarıldıktan sonra ölçülür.
- Uç hacmi için kenarı 0,012 FLAME model birimi olan sabit burun ucu karesinde, şablon taban derinliğine göre yüzey kabartısı integre edilir. Bu değer model birimi küpü cinsinden geometrik bir vekil ölçüdür. Taban ve kanat RMS’i, üst sırt eğriliği, uca göre tabanın dikey konumu, kanatlar arası genişlik, derinlik asimetrisi ve yanal sırt sapması ayrı değerlendirilir.
- İki gerçek sette önceki manuel sol çapraz kontur işaretlemeleri fitting dışında tutulur. B, E0 ile aynı kameralara yeniden projekte edilmiş B ve E0 ayrı ölçülür. Manuel kontur ile benzerlik, gerçek kişinin 3B burun geometrisinin doğrulaması olarak yorumlanamaz.
- Üretim kararı, 3B burun yüzeyi ve kullanılmayan açı kontur hatasında en az %5 medyan iyileşme ile bölge ve şekil koruma kontrollerine bağlıdır. Bölge ve biçim ölçümleri için %5 veya 0,2 × 10⁻³ model biriminden büyük olan sapma payı kullanılır. Bu, geliştirme kararına yönelik bir toleranstır ve klinik eşik değildir. Gerçek setlerde aynı kamera altında iki yönlü kontur hatasının en fazla %5 değişmesi beklenir. Mesh’in vertex sıralaması, üçgenleri ve burun dışı yüzeyleri korunmalıdır.
- Gerçek avatarlar mevcut MediaPipe ve `bakeFlameTexture` üzerinden yerel olarak üretilir. Sentetik avatarlar aynı görsel karşılaştırma malzemesini ve B’den kopyalanan aynı prosedürel UV’yi kullanır. Bu sentetik dokular fiziksel ölçüme katkı sağlamaz. Her model aynı kamera/ışık altında ön ve ±45° gri, dokulu, tam kafa ve yakın plan olarak çizilir.

## Tekrar üretim

CPU’da çalışan mevcut PyTorch, NumPy, SciPy, Pillow ve OpenCV ortamı yeterli. Render testi, çalışır durumdaki yerel Vite ve Playwright kurulumuyla yürütülür.

```sh
results=/private/tmp/3stack-e0-validation
python -m experiments.e0_validation.validate --model backend/models/flame-2023-open.npz \
  --output "$results/cases" \
  --real /path/set1/observations.json /path/set1 /path/set1/outline-points.json 1 \
  --real /path/set2/observations.json /path/set2 /path/set2/outline-points.json -1
python -m experiments.e0_validation.review --model backend/models/flame-2023-open.npz \
  --cases "$results/cases"
node experiments/e0_validation/render.cjs "$results/cases" http://127.0.0.1:5183 \
  /path/to/node_modules/playwright /path/to/photos
```

Render betiği gerçek fotoğraf kökünde `set-1` ve `set-2` klasörlerini, her birinde `front-original.jpeg`, `rightOblique-original.jpeg` ve `leftOblique-original.jpeg` dosyalarını arar. Ağ erişimi yalnızca verilen yerel Vite adresiyle sınırlıdır. Fitting JSON’ları, kaynak fotoğraflar ve avatarlar çalışma ağacının dışında kalır.

## Sonuç

**Üretim B korunuyor.** E0, kemerli örnekleri ve görsel konturu iyileştirdi. Kemer dışında düz ve yamuk şekillerde sırtı, kalkık örneklerde uç–taban yüksekliğini ve tüm sette tip çevresi 3B yüzeyini yeterince koruyamadı. Deney bağımsız kaldı. Üretim feature flag’i ve kullanıcıya model seçimi eklenmedi.

Sentetik 3B sütunları **10⁻³ FLAME model birimi** ile verilmiştir. Fiziksel milimetre kalibrasyonu yoktur.

| Bölge veya metrik | B | E0 | Değişim |
| --- | ---: | ---: | ---: |
| Tüm burun, vertex RMS | 2,152 | 2,110 | %-2,0 |
| Sırt şekli RMS | 0,636 | 0,605 | %-4,9 |
| Kemer yüksekliği mutlak hatası | 1,097 | 0,557 | %-49,2 |
| Uç çıkıntısı mutlak hatası | 1,459 | 1,351 | %-7,4 |
| Uç noktası 3B RMS | 2,194 | 2,480 | %13,0 |
| Uç çevresi 3B yüzey RMS | 1,882 | 2,064 | %9,7 |
| Taban noktası 3B RMS | 1,615 | 1,498 | %-7,3 |
| Taban çevresi 3B yüzey RMS | 1,778 | 1,695 | %-4,7 |
| Kanat çevresi 3B yüzey RMS | 2,020 | 1,969 | %-2,5 |
| Köprü noktası 3B RMS | 1,136 | 1,202 | %5,8 |
| ±25° ve ±65° dış profil RMS | 1,449 | 1,255 | %-13,3 |

Fitting dışında kalan dört açıda burun landmark RMS’i 2,96 → 2,52 px. Uç kabartısı hacim vekilinin medyan mutlak hatası 1.966e-07 → 1.440e-07 model birimi³. Hacim vekili iyileşirken uç yüzeyinin 3B RMS’i arttı.

### Burun tipine göre

| Tip | Korunan özellik | Özellik hatası B → E0 | Sırt şekli RMS B → E0 |
| --- | --- | ---: | ---: |
| Kemerli | Kemer yüksekliği mutlak hatası | 6,237 → 2,475 | 3,993 → 1,465 |
| Yamuk | Yanal sırt sapması | 2,582 → 2,606 | 0,304 → 0,820 |
| Asimetrik | Kanat derinliği farkı | 4,318 → 2,779 | 0,993 → 0,365 |
| Geniş | Kanat genişliği | 10,121 → 8,455 | 0,179 → 0,197 |
| Düzleştirilmiş | Kemer yüksekliği mutlak hatası | 0,265 → 0,337 | 0,189 → 0,378 |
| Kalkık | Uç–taban yükseklik farkı | 2,779 → 3,644 | 2,273 → 1,683 |

| Örnek | Referans kemer | B kemer | E0 kemer | Uç çıkıntısı hatası B → E0 |
| --- | ---: | ---: | ---: | ---: |
| Kemerli 1 | 6,361 | 0,758 | 4,077 | 0,160 → 1,103 |
| Kemerli 2 | 7,681 | 0,811 | 5,014 | 2,066 → 2,867 |
| Düzleştirilmiş 1 | 0,021 | 0,296 | 0,898 | 0,581 → 0,650 |
| Düzleştirilmiş 2 | 0,070 | 0,505 | 0,688 | 2,337 → 2,355 |

Yamuk iki referansta da yanal sapma yönü öğrenilecek sabit bir hedef olarak verilmedi. Sırtın yanal sapma hatası azalmadı ve iki yamuk örneğin sırt derinliği eğrisi kötüleşti. Tek taraflı kanat derinliği hatası ise azaldı. Bu iki sonuç, simetri cezasının bulunmamasının bireysel şekli korumaya yetmediğini gösteriyor.

### Gerçek fotoğraf setleri

Bağımsız manuel sol çapraz kontur için iki yönlü RMS, kaynak fotoğraf pikseli.

| Set | B | Aynı kamerada B | E0 | E0 kamera tahmini |
| --- | ---: | ---: | ---: | --- |
| 1 | 20,31 | 22,16 | 12,56 | -6.8° / -36.2° / +50.6° |
| 2 | 23,00 | 22,98 | 10,14 | -4.6° / +21.3° / -39.6° |

Her iki gerçek sette yalnızca sol çapraz kontur E0’ın otomatik kabul denetimini geçti. Çapraz çekim etiketleri nominaldir ve tahmin edilen kamera açıları tabloda gösterilir. Dış konturları kaldırdığımız kemerli negatif kontrolde dondurulmuş E0, landmark verisinden 1,132 × 10⁻³ model birimine dek yer değiştirme üretti. Otomatik üretim aşaması için destek yetersizliğinde durma kuralı gerekir.

### Mesh, GLB ve süre

- 12 yeni sentetik referansın kabul edilen sürümleri yerel kesişme ve ters/dejenere üçgen denetiminden geçti. 14 B–E0 çifti vertex sıralamasını, üçgen dizisini ve burun dışı koordinatlarını korudu.
- 28 avatar, GLB olarak yazıldı ve Three.js ile yeniden açıldı. Karşılaştırılan GLB’lerde UV dizileri ve indeksler eşleşti. İki gerçek sette her iki yöntem için mevcut altı kontrol geometriyi değiştirdi ve sıfırlama başlangıç mesh’ini aynen getirdi.
- Apple M5 üzerinde B medyanı 101,79 ms, kontur çıkarımı ve sabit kameralar dahil E0 ek aşaması 342,48 ms. İlk model yükleme ve tarayıcıda doku üretimi süreye dahil değildir.
- 18 mevcut Python testi ve frontend üretim derlemesi geçti. Üretim backend, frontend, saç, cilt materyalleri ve slider kodunda değişiklik yapılmadı.
