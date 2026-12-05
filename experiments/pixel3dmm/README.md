# Pixel3DMM bağımsız deney raporu

**Karar.** C yönteminin avantajı bu ortamda ölçülemedi. Resmî çıkarım ve fitting CUDA gerektiriyor. Apple M5 Metal aygıtı çalışıyor, CUDA aygıtı bulunmuyor. Her iki model ağırlığının tam indirme isteği de kota sayfasıyla sonuçlandı. Bu nedenle C için UV/normal haritası, ortak 3B sonuç, RMS, süre, VRAM veya render üretilmedi. A ve B aynı üç gözlemle yeniden ölçüldü. Deney kodu `experiments/pixel3dmm` altında, özel girdiler ve sonuçlar çalışma ağacının dışında.

## Kurulum ve uyumluluk

| Bileşen | Ölçüm veya doğrulama |
| --- | --- |
| Yerel donanım | MacBook Pro, Apple M5, 10 çekirdek CPU, 10 çekirdek GPU, 32 GB birleşik bellek, macOS 26.6.2 arm64. |
| Mevcut backend | Python 3.14.7 ve PyTorch 2.15.0 macOS. CUDA derlemesi yok. Metal/MPS, sandbox dışı donanım kontrolünde kullanılabilir. A ve B’nin kullandığı aygıt CPU. |
| İzole ortam | `/private/tmp/3stack-pixel3dmm/venv39` içinde Python 3.9.6, NumPy 1.23.5 ve PyTorch 2.7.0 macOS kuruldu. CUDA tensör tahsisi `Torch not compiled with CUDA enabled` hatası verdi. CUDA wheel testi `No matching distribution found` ile sonlandı. |
| Resmî ortam | Sabitlenen kaynak `fcd1fa973c7715b02a8948dfc679dff53cf85924`. Upstream YAML, Python 3.9, PyTorch 2.7+cu118, torchvision 0.22+cu118, CUDA 11.8 NVCC ve başlıkları, PyTorch3D ve kaynak koddan nvdiffrast bekliyor. PyTorch3D’nin macOS/CPU bileşenleri, Pixel3DMM betiğindeki doğrudan CUDA çağrılarını karşılamıyor. Yerel Docker Linux arm64 ile runc sunuyor ve NVIDIA çalışma zamanı bulunmuyor. |
| Checkpoint’ler | Upstream’deki UV ve normal Drive kimliklerinin ilk 2.048 baytı ZIP imzası döndürdü. Tam indirme istekleri HTTP 200 içinde `Google Drive - Quota exceeded` HTML belgesi verdi. Checkpoint’ler yüklenemedi. |
| Eski FLAME paketi | `FLAME2023_no_jaw` resmi indirme sayfası FLAME hesabı gerektiriyor. Yerelde mevcut dosya `flame2023_Open.pkl`. Resmî no-jaw pickle ile sayısal karşılaştırma, dosya sağlandığında `preflight.py --no-jaw` ile çalıştırılabilir. |

Kaynaklar. [Sabitlenen Pixel3DMM kodu](https://github.com/SimonGiebenhain/pixel3dmm/tree/fcd1fa973c7715b02a8948dfc679dff53cf85924) · [Resmî ortam](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/environment.yml) · [PyTorch3D kurulum şartları](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md) · [nvdiffrast donanım ve kurulum](https://nvlabs.github.io/nvdiffrast/) · [FLAME indirme](https://flame.is.tue.mpg.de/download.php)

### Topoloji, sıralama, UV ve baz

- Upstream `head_template.obj` ile yerel Open paketi **5.023 vertex ve 9.976 üçgen** içeriyor. Üçgen dizileri her satır ve her köşe indeksi için aynı. Bu, upstream OBJ’nin vertex ID’leri, üçgen sırası ve sarımı için doğrudan kanıt. Bu karşılaştırma no-jaw pickle’a uygulanamadı. OBJ ile Open nötr vertex koordinatları bir benzerlik dönüşümü sonrasında bile 0,003727 model birimi RMS farkı gösteriyor.
- Pixel3DMM’in kanonik vertex UV dizisi `5023 × 2`. OBJ atlasında UV dikişleriyle birlikte 5.118 UV girişi var. Köşe UV’lerinin %99,05’i vertex tablosuyla 10⁻⁵ toleransta uyuşuyor. Sadece vertex başına UV ile köşeye özgü dikiş UV’leri aynı veri yapısını ifade etmiyor. 3Stack’in üretim atlası üçgen başına dolgu ve UV üretiyor. Dense correspondence için upstream kanonik UV kullanılmalı.
- Upstream tracker 300 kimlik ve 100 ifade bileşeni seçiyor. 3Stack paketi ilk 100 kimlik ile 40 Open ifade bileşenini kullanıyor. Katsayıların doğrudan uyumluluğu henüz kanıtlanmadı. Max Planck, standart FLAME 2023 ile Open ifade parametreleri arasında dönüşüm yayımlıyor. Bu dönüşümün no-jaw sürümü için eşdeğerliği ayrıca sınanmalı. Upstream ayrıca no-jaw seçiliyken çene rotasyonunu kapatıyor ve FLAME 2020 embedding/mask verilerini kullanıyor.
- Canonical export için doğrulama, orijinal vertex sırası, üçgen dizisi, eksen/yön işaretleri, ölçek, burun landmark embedding’i ve simülasyondaki vertex bağlantıları üzerinden yapılmalı. Üretimde kullanılan nihai GLB’nin kapama üçgenleri ve UV vertex çoğaltımı korunmalı. Kanonik mesh değiş tokuşu, üretim dokulu GLB’nin yerine doğrudan konmamalı.

[Upstream FLAME yükleyicisi](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/src/pixel3dmm/tracking/flame/FLAME.py#L67) · [Max Planck sürüm ve dönüşüm notları](https://flame.is.tue.mpg.de/)

### Lisanslar

| Bileşen | Durum |
| --- | --- |
| Pixel3DMM ve yayımlanan checkpoint’ler | Upstream çalışma ve paket metadatası CC BY-NC 4.0. İndirilen ağırlıklar için ayrı, daha geniş bir tahsis bulunamadı. Tam dosyalar alınamadığından paket içi lisans/doğrulama kontrolü açık. |
| FLAME | Yerel FLAME 2023 Open CC BY 4.0 ve model sayfasındaki özel koşullara tabi. Resmî upstream no-jaw ve FLAME 2020 varlıkları Max Planck akademik lisansına tabi. |
| PyTorch / PyTorch3D | BSD tarzı / BSD-3-Clause. CUDA toolkit için NVIDIA’nın ayrı şartları geçerli. |
| nvdiffrast | NVIDIA Source Code License (1-Way Commercial), üçüncü taraf kullanımını araştırma veya değerlendirme ile sınırlıyor. |
| Ön işleme ve backbone | FACER/FaRL ve PIPNet kaynak kodu MIT. DINO kaynağı Apache 2.0. İlgili hazır checkpoint ve eğitim verisi şartları ayrıca doğrulanmalı. Upstream’in ArcFace/InsightFace modelleri, InsightFace’in yayımladığı koşullarda ticari olmayan araştırma ile sınırlı. MICA ağırlığı kurulmadı. |

[Pixel3DMM lisansı](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/LICENSE) · [FLAME lisansları](https://flame.is.tue.mpg.de/modellicense.html) · [PyTorch lisansı](https://github.com/pytorch/pytorch/blob/main/LICENSE) · [PyTorch3D lisansı](https://github.com/facebookresearch/pytorch3d/blob/main/LICENSE) · [CUDA lisansı](https://docs.nvidia.com/cuda/eula/) · [nvdiffrast lisansı](https://github.com/NVlabs/nvdiffrast/blob/main/LICENSE.txt) · [FACER](https://github.com/FacePerceiver/facer) · [FaRL](https://github.com/FacePerceiver/FaRL) · [PIPNet](https://github.com/jhb86253817/PIPNet) · [DINO](https://github.com/facebookresearch/dino) · [InsightFace](https://github.com/deepinsight/insightface/tree/master/python-package)

## Resmî çoklu fotoğraf yolu

1. Görüntü dizinindeki üç kare ayrı kırpılır ve maskelenir. Upstream ön işleme PIPNet/WFLW ve FACER/FaRL çalıştırır. Üst seviye ön işleme betiği ayrıca koşulsuz MICA çağırır. Tracker’ın `read_data()` işlevi `ignore_mica=True` durumunda bile `identity.npy` okur. Deney başlatıcısı, yerelde hazırlanmış PIPNet ve maske dosyalarını alıp bundan bağımsız olarak 300 elemanlı sıfır prior’ı açıkça üretir. `create_parameters()` zaten bu prior’ı sıfırlar.
2. `network_inference.py`, her kareyi 512 × 512 işleyip UV ve normal checkpoint’lerini iki ayrı çağrıda kullanır. Orijinal ve aynalı tahminlerin ortalaması alınır. Normaller FLAME koordinatlarındadır. PNG çıktısı nedeniyle kodek/kanal sırası ve nicemleme dönüşümü takip kaybında korunmalı. Başlatıcı her iki kanalda üçer çıktı arar ve eksik dosyada fitting’e geçmez.
3. `use_flame2023=True` no-jaw modelini etkinleştirir. `ignore_mica=True` sıfır kimlik prior’ını seçer. `is_discontinuous=True` çekimler arasında zamansal yumuşatmayı kapatır ve ara poz/ifade başlangıçlarını sıfırlar. `num_views=1` bu düzende her karenin tek kamera kaydı oluşunu ifade eder. Üç ayrı fotoğraf üç zaman kaydı olarak yüklenir. `batch_size=3` bunların hepsini ortak aşamanın her adımına verir. `global_camera=False` her kare için ayrı odak ve principal point parametresi tutar.
4. Ortak aşamada `self.shape` üç kareye tekrar yayınlanır. Çekim parametreleri için SparseAdam, ortak kimlik için ayrı Adam çalışır. Modelin kimliği bütün çekimlerden gelecek şekilde kaynak kodda doğrulandı. Çalışırken kontrol etmek için üç son checkpoint’teki shape vektörleri karşılaştırılmalı ve her bir çekim çıkarılarak tekrar fitting yapılmalı.
5. Upstream README örneğinde `iters` iki kez yazılıyor. Deney başlangıcı bunun yorumunu açıkça sabitliyor. Tek kare başına `iters=100`, ortak aşamada `global_iters=1500`. Belgelenen diğer ayarlar korunuyor. Bu ayarlar CUDA’da henüz uçtan uca doğrulanmadı.

[Resmî multi-image akışı](https://github.com/SimonGiebenhain/pixel3dmm#242-multi-image-inference) · [Ön işleme](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/scripts/run_preprocessing.py#L7) · [Yoğun çıkarım](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/scripts/network_inference.py#L107) · [Ortak batch](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/src/pixel3dmm/tracking/tracker.py#L719) · [Ortak şekil optimizer’ı](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/src/pixel3dmm/tracking/tracker.py#L1029)

### Burun için kayıplar

| Kayıp | Upstream davranışı ve burun için çıkarım |
| --- | --- |
| Yoğun UV | Piksel UV’leri rasterize UV’lerle karşılaştırılır. Kanonik UV’den en yakın piksel bulunarak ikinci bir vertex reprojection kaybı uygulanır. UV mesafesi, ekran uzayı aykırı değerleri ve kendi kendine örtülme filtreleri var. Statik geçerli tabloda 2.473 vertex var. 3Stack Open şablonundaki burun çevresi kutusunun 421 vertex’inden 325’i bu tabloda, köprü/sırt/uç/kanat anchor üçgenlerindeki 37 benzersiz vertex’in tamamı içeride. Bunlar ölçülen tahminler veya görünür piksel sayısı anlamına gelmez. |
| Normaller | Render normalleri FLAME eksenine çevrilip tahminle karşılaştırılır. Maske, göz bölgesi ve aykırı normal hatası filtreleri var. Yön bilgisi sırt eğimini ve kanat yüzeyini kısıtlayabilir. Burun deliği iç yüzeyi, görünen yüzey miktarı ve eğitim dağılımıyla sınırlı. |
| Silüet | Maskeli fark ölçülüyor. Koddaki `valid_bg = seg <= 1`, ağırlığı geçerli arka plan/boyuna veriyor. Bu terim ağırlıklı olarak dışa taşan render’ı cezalandırır. İçeri kaçan burun konturunu iki yönlü olarak ölçen bağımsız bir burun silüeti testi gerekir. |
| Landmark | C’nin resmî yolu PIPNet/WFLW’den 68 nokta eşlemesiyle kamera başlatıyor. Ana fitting’de göz/kapanma/iris ve isteğe bağlı ağız terimleri var. A/B’nin 13 burun landmark’ı için kullandığı ağırlıklı MediaPipe kaybı bu yolda bire bir karşılık bulmuyor. İleride kontrollü bir C deneyi, A/B kameraları ve MediaPipe kaybına UV/normal girdisini ekleyerek yoğun ipuçlarının etkisini ayrı ölçmeli. |

[Makale ve yöntem görselleri](https://simongiebenhain.github.io/pixel3dmm/) · [Upstream UV eşleşmesi](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/src/pixel3dmm/tracking/losses.py#L79) · [Upstream kayıplar](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/src/pixel3dmm/tracking/tracker.py#L938)

## Aynı girdilerle ölçüm

A, `3ce04ee` sürümündeki landmark fitting. B, mevcut burun ağırlıklı, görünürlük maskeli fitting. C, resmî yoğun çıkarım ve ortak FLAME fitting. A/B’nin fotoğrafları önceki iki setten aynı kareler ve aynı 468 landmark gözlemleri. Tablo sırası ön, sağ çapraz, sol çapraz. RMS, her çekimde dış göz köşeleri mesafesine bölünür.

| Set | Yöntem | Genel RMS | Burun RMS, 13 nokta | Görünümler, genel | Görünümler, burun, ortak maske |
| --- | --- | ---: | ---: | --- | --- |
| 20.40.00 | A | %2,98 | %3,02 | %2,23 / %2,57 / %3,89 | %1,36 / %1,68 / %5,09 |
| 20.40.00 | B | %2,87 | %2,45 | %2,27 / %2,59 / %3,59 | %1,11 / %1,42 / %3,38 |
| 20.40.05 | A | %2,53 | %2,57 | %2,22 / %2,08 / %3,16 | %1,55 / %2,45 / %3,34 |
| 20.40.05 | B | %2,43 | %2,17 | %2,23 / %1,95 / %2,99 | %1,51 / %2,03 / %2,67 |
| Sentetik | A | %0,588 | %0,469 | %0,717 / %0,600 / %0,406 | %0,450 / %0,506 / %0,416 |
| Sentetik | B | %0,565 | %0,404 | %0,679 / %0,589 / %0,387 | %0,393 / %0,387 / %0,368 |
| Üç set | C | Ölçülmedi | Ölçülmedi | Ölçülmedi | Ölçülmedi |

| Set | A → B, köprü | Sırt | Uç ve taban | Kanatlar |
| --- | ---: | ---: | ---: | ---: |
| 20.40.00 | %4,23 → %2,90 | %4,21 → %2,61 | %1,25 → %1,29 | %2,00 → %1,81 |
| 20.40.05 | %3,00 → %2,53 | %3,07 → %2,40 | %1,69 → %1,48 | %2,29 → %1,98 |
| Sentetik | %0,288 → %0,230 | %0,324 → %0,251 | %0,523 → %0,444 | %0,534 → %0,453 |

### Gerçek silüet ve sentetik 3B referans

Her gerçek setin en çapraz karesinde görünür dış burun sırtı ve uç kenarı, 1400 px uzun kenara indirgenmiş görüntü uzayında elle işaretlendi. A/B’nin fit edilmiş kamera ve ifadelerinden gelen ağ sınırı, işaretlerin yatay tarama satırlarında karşılaştırıldı. 14 ve 17 örnekle sınırlı bu ölçüm, çekime özel projeksiyon ile manuel dış konturun uyumunu gösterir.

| Ölçüm | A | B | C |
| --- | ---: | ---: | --- |
| 20.40.00 dış silüet RMS | 21,00 px | 26,14 px | Ölçülmedi |
| 20.40.05 dış silüet RMS | 22,04 px | 23,91 px | Ölçülmedi |
| Sentetik, tüm nötr mesh 3B RMS | 0,003380 | 0,003359 | Ölçülmedi |
| Sentetik, 13 burun anchor 3B RMS | 0,002675 | 0,002757 | Ölçülmedi |
| Sentetik, −75° ortografik profil RMS | 0,002998 | 0,003080 | Ölçülmedi |
| Sentetik, +75° ortografik profil RMS | 0,003058 | 0,003180 | Ölçülmedi |

Sentetik 3B değerler ortak FLAME koordinatlarında model birimiyle hesaplandı. İki gerçek çekimde 3B tarama bulunmuyor. Sentetikte gerçek burun bölgelerinin 3B RMS’i A → B olarak köprü 0,001867 → 0,002000, sırt 0,002782 → 0,002907, uç/taban 0,003158 → 0,003265 ve kanatlar 0,002673 → 0,002712. Daha düşük landmark reprojection hatasına rağmen B’nin burun silüeti ve sentetik 3B burun hatası arttı. Bu, burun odağının klinik geometriyi zaten iyileştirdiği iddiasını desteklemiyor.

### Süre, RAM, GPU

Her set ve yöntem ayrı bir Python sürecinde, beş ardışık fit ile ölçüldü. Süre, hazır landmark’tan backend sonucu üretimine kadar geçen medyandır. İlk çağrı örneği dahil. Tepe RSS, model yükleme ve Torch başlatma dahil süreç belleği. Ölçüm tarayıcı/MediaPipe ve görselleştirmeyi içermez.

| Girdi | A süre / RSS | B süre / RSS | GPU | C |
| --- | --- | --- | --- | --- |
| 20.40.00 | 89 ms / 324 MiB | 103 ms / 327 MiB | A/B CPU, 2 Torch thread | Ölçülmedi |
| 20.40.05 | 86 ms / 324 MiB | 97 ms / 327 MiB | A/B CPU, 2 Torch thread | Ölçülmedi |
| Sentetik | 90 ms / 324 MiB | 98 ms / 327 MiB | A/B CPU, 2 Torch thread | Ölçülmedi |

## Tekrar üretim

`preflight.py` ile donanımı, resmî OBJ’yi ve normalleştirilmiş Open paketini inceleyin. Resmî no-jaw dosyası varsa `--no-jaw` ile verilebilir. Yalnızca güvendiğiniz resmî FLAME pickle’ını kullanın. CUDA için checkpoint’lerin tam dosya olduğundan ve model dosyalarının kendi lisanslarına uygun alındığından emin olun.

```sh
git show 3ce04ee:backend/flame.py > /tmp/3stack-flame-A.py
python -B experiments/pixel3dmm/preflight.py --upstream /private/tmp/3stack-pixel3dmm/upstream
python -B experiments/pixel3dmm/benchmark.py --method A --baseline /tmp/3stack-flame-A.py --output /tmp/3stack-eval/synthetic
python -B experiments/pixel3dmm/benchmark.py --method B --output /tmp/3stack-eval/synthetic
```

Gerçek set için `--input` yerel MediaPipe API JSON dosyasını alır. Sentetik benchmark, bilinen kamera ve ifadelerle üç RGB gri referans render’ı ve nötr 3B geometri oluşturmak için yeterli sayısal bilgiyi de çıkarır. RGB render’larında saç veya doku yok. Bu veri sentetik birim/regresyon testidir ve DINO’nun gerçek fotoğraf dağılımına performans kanıtı sağlamaz.

`run_official.py --print-plan`, kurulumdan önce tüm komutları gösterir. CUDA’da kullanmak için ayrı checkout, upstream bağımlılıkları, cache’e önceden alınmış DINO ağırlığı, tam UV/normals checkpoint’leri ve FLAME dosyaları gerekir. Her dizi, ön/sağ/sol sırasıyla `cropped/00000..00002`, `seg_og` ve `PIPnet_landmarks` içermeli. Upstream kırpma ve FACER betikleri ayrı ayrı çalıştırılabilir. Lokal girişleri bağlamadan önce crop dönüşüm matrisini saklayın. Kaynak fotoğrafa ortak RMS için C’nin 512 × 512 projeksiyonu ters crop ile geri taşınmalı. C’de aynı 118 landmark, burun profili ve sentetik topoloji kıyaslaması yapılmalı. Şekil, landmark ve kamera ara verilerinin toplam CPU RSS ve CUDA tepe belleği aşama başına kaydedilmeli. CPU/GPU süreleri ayrı raporlanmalı.

### Entegrasyon kararı

Pixel3DMM’i bağımsız araştırma hattında tutun. Önce uygun lisanslı, yerel bir NVIDIA/Linux makinesinde üç dosyadan UV/normal tahminini ve ortak shape güncellemesini doğrulamak gerekiyor. En yararlı takip testi B’ye aynı topoloji, aynı dış göz normalizasyonu ve sabit MediaPipe kontrolleri altında yalnızca yoğun UV/normal katkısı eklemek. C ancak B’ye göre sentetik 3B burunu ve bağımsız burun silüetini iyileştiriyor, yüzün geri kalanını ve simülasyon vertex uyumluluğunu koruyorsa entegrasyon adayı olur. Kötü maskeli veya düşük güvenli tahminlerin gözlem ağırlığı düşürülmeli.

Önceki baz deneyinde 100 kimlik katsayısı, geniş lokal kabartmada %28,2 ve dar kabartmada %86,3 göreli kalıntı bıraktı. Yoğun hedefler ölçümü artırır. FLAME alt uzayının ifade edemediği asimetrik ince detay için ayrı bir sonraki deney, yalnız burun maskesinde küçük vertex yer değiştirmeleri, sabit sınır vertex’leri, Laplasyen/ARAP ve maksimum deformasyon sınırı kullanabilir. Mevcut deneyde bu yöntem uygulanmadı.

## Dosyalar ve doğrulama durumu

- `preflight.py` — CUDA tahsisi, topoloji, vertex sırası ve UV uyumluluğu. İzole Python 3.9 ortamında çalıştı.
- `benchmark.py` — A/B ortak ölçümleri ve bilinen 3B sentetik kıyas. Üç veri setinde çalıştı.
- `run_official.py` — üç çekimli CUDA deneyinin bağımsız başlatıcısı. Komut planı, eksik görünüm denetimi, nötr prior ve Apple Silicon hata yolu doğrulandı. CUDA başarı yolu henüz test edilmedi.
- Yerel sonuç klasörü — iki gerçek set için dört açılı gri panolar, burun yakın planları ve görünür kontur karşılaştırmaları. Sentetik set için gri A/B/referans panoları, üç giriş açısı ve sayısal sonuçlar. Fotoğraflar yerelde kullanıldı.
- Sekiz mevcut backend testi geçti. Üretim koduna, frontend tasarımına, dokulama hattına ve simülasyon fonksiyonlarına bu deneyde değişiklik yapılmadı.
