# Üç görünümde Pixel3DMM burun geometrisi deneyi

Bu klasör bağımsız bir deneydir. Mevcut FLAME Open fitting, UV atlası, frontend, saç ve burun düzenleme akışı üretimde kullanılmaya devam eder. Deney üç yerel kare ile çalışır. Sentetik test kamerası 0°, +45° ve −45° kullanır. Gerçek setlerin açıları mevcut fotoğraf etiketleri ve burun dışından hesaplanan kamera ölçümleriyle raporlanır.

## Ağırlıklar ve çıkarım

Ağırlıklar geliştiricinin Hugging Face deposundan indirildi. İki dosyanın SHA-256 değeri yayınlanan LFS kimliğiyle karşılaştırıldı. Yükleme CPU’da `weights_only=True` ve `mmap=True` ile yapıldı. Ağın konfigürasyonu her checkpoint’ten alındı. Normal checkpoint’inde RGB ileri geçişinde kullanılmayan iki UV modülü bulunmuyor. Bu iki modül çıkarıldıktan sonra çalışan ağın diğer tüm parametreleri `strict=True` ile yüklendi. DINO backbone ağırlıkları da checkpoint’ten gelir. Çıkarımda CPU operatör geri dönüşü kapatıldı. [Resmî ağırlık ve lisans deposu](https://huggingface.co/SimonGiebenhain/Pixel3dmm) · [Resmî ağ ve çıkarım kodu](https://github.com/SimonGiebenhain/pixel3dmm/tree/fcd1fa973c7715b02a8948dfc679dff53cf85924)

Üç RGB kare ayrı ayrı 512 × 512’ye kırpılır. Kırpma başlangıcı ve ölçeği kaynak piksele dönüşüm için saklanır. Sentetik karelerde görünür kafa sınırı, gerçek karelerde MediaPipe yüz ovali kullanıldı. Resmî betikteki yatay aynalama ve geri dönüştürüp ortalama alma işlemi UV ve normaller için uygulanır. Kanonik vertex UV tablosunun V ekseni tracker kuralına göre çevrilir. Normal dosyaları kaynak modelin `[x,-z,-y]` düzeninden FLAME bileşen sırasına taşınır. Her iki başlık için girdinin aynalanmasıyla gözlenen fark ayrı bir tutarlılık ölçüsüdür. [Resmî tahmin kodu](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/scripts/network_inference.py#L140) · [Kanonik UV eşlemesi](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/src/pixel3dmm/tracking/losses.py#L46)

## Karşılaştırma düzeni

- **A** ilk seyrek landmark fitting. **B** üretim FLAME fitting. **C** bağımsız kontur deneyi. **D** sabit kamera, kontur ve yerel patch correspondence deneyi. Bunlar değiştirilmeden aynı girdilerle yeniden çalışır.
- **E0** landmark ile güvenilir dış konturu kullanan lokal kontrol. **E-UV** kanonik UV ile elde edilen piksel karşılıklarını, **E-N** FLAME uzayındaki yüzey normallerini, **E-UV+N** her iki sinyali ekler.
- **E-sırt** iki görünümün aynı kanonik burun sırtı kenarında desteklediği işaretli normal değişimini de kullanır. Karşılıklı UV kısıtı, görünürlük, kaynak projeksiyona yakınlık ve görünümler arası uyuşma gerekir. Yüzey eğriliği sinyali köprü ile sırt çevresinde uygulanır. Bu varyant ilk ablation görüldükten sonra geliştirildi. Aynı beş sentetik şekil üzerindeki sonucu keşifsel kabul edilir.
- E ailesi aynı B kafasından başlar. Her fotoğrafın kamerası burun dışındaki yüz noktalarıyla hesaplanıp sabitlenir. Üç görünüm aynı burun mesh’ine katkı verir. Yüzün dışında yer değiştirme sıfırdır. Burun içinde deformasyon yönü mevcut yüzey normaline bağlı ve en çok 0,009 FLAME model birimidir. Laplasyen yalnızca yer değiştirme alanına uygulanır. Simetriye yönelten bir terim kullanılmaz.
- Model gözlemleri yüz maskesi, raster görünürlük, görüş açısı ve makul eşleşme mesafesiyle elenir. UV gözlemleri kanonik UV yakınlık ve karşılıklı 3B indeks kontrolünden geçer. Görünüm ve bölge toplam ağırlıkları dengelenir. Geometri adayı yeni üçgen kesişimi, ters üçgen veya aşırı landmark bozulması varsa elenir. Mevcut vertex dizisi, üçgen indeksleri ve var olan üretim UV’leri korunur.
- Beş sentetik şekil tek kimlikte ölçülebilir lokal FLAME yer değiştirmeleriyle üretilir. Kemerli, asimetrik, düzleştirilmiş, geniş ve kalkık örneklerin her biri aynı üç kalibre kameradan fiziksel olarak render edilir. Fotoğraf benzeri yapay portreler gerçek 3B referans yerine kullanılmadı. Sentetik görseller gerçek cildin ayrıntısını, saç ve pozlama dağılımını temsil etmez. İki gerçek tripletin 3B taraması yoktur.
- Sentetik referans mesafe, eğrilik, uç derinliği, kanat asimetrisi ve bağımsız ±45° konturu için kullanılır. Bilinen kameralar yalnızca referansın üretilmesinde ve geometrik değerlendirmede kullanılır. Fitting bu kameraları veya referans vertex’lerini görmez. Burun önden genellikle dış kontur oluşturmadığından ön görünümde landmark ve 3B metrikler raporlanır.

## Yeniden üretim

İzole Apple MPS ortamında PyTorch, torchvision, timm, OmegaConf, NumPy, SciPy, Pillow, einops ve OpenCV gerekir. Yalnızca resmî ağırlıklar indirilir. Aşağıdaki klasör Git çalışma ağacının dışındadır. Mevcut iki gerçek triplet için hazırlayıcıya isteğe bağlı olarak `--real MEDIAPIPE_JSON FOTO_DIZINI` parametresi iki kez verilebilir. Dosyalar ön, sağ çapraz ve sol çapraz sırada hazırlanır. [Ağırlık deposu](https://huggingface.co/SimonGiebenhain/Pixel3dmm/tree/main)

```sh
results=/private/tmp/3stack-pixel3dmm-hump
upstream=/private/tmp/3stack-pixel3dmm/upstream
mkdir -p "$results/weights"
for file in uv normals; do
  curl -fL "https://huggingface.co/SimonGiebenhain/Pixel3dmm/resolve/main/$file.ckpt" \
    -o "$results/weights/$file.ckpt"
done
git show 3ce04ee:backend/flame.py > "$results/flame-A.py"
python -m experiments.pixel3dmm_nose.fixtures --model backend/models/flame-2023-open.npz \
  --cases "$results/cases"
export PYTORCH_ENABLE_MPS_FALLBACK=0
export HF_HUB_OFFLINE=1
for head in uv_map normals; do
  python -m experiments.pixel3dmm_nose.predict --upstream "$upstream" \
    --weights "$results/weights" --cases "$results/cases" --head "$head"
done
python -m experiments.pixel3dmm_nose.evaluate --model backend/models/flame-2023-open.npz \
  --baseline "$results/flame-A.py" --upstream "$upstream" --cases "$results/cases"
```

Her vaka için `comparison.json`, dokusuz tam kafa ve yakın plan panoları, ham float32 NPZ haritaları ve görsel UV/normal panosu elde edilir. Checkpoint’ler, kaynak fotoğraflar ve kişi bazlı ham çıktılar yerel tutulur.

## Ölçülen sonuçlar

Araştırma kararı **Pixel3DMM’i üretime eklemek için yeterli kanıt yok.** Kemerli örnekte UV ve normal kullanan yöntem mevcut B’ye göre sırtı daha iyi yakaladı. Aynı lokal kontrol E0, bu haritalar olmadan biraz daha düşük sırt ve çift çapraz kontur hatası verdi. Burun çıkıntısı yeni yöntemlerde de eksik kaldı.

Aşağıda 3B ölçümler **10⁻³ FLAME model birimi** cinsindendir. Fiziksel kalibrasyon kullanılmadı. Sırt şekli RMS’i, sabit örnekleme hattında kiriş çıkarıldıktan sonra hesaplandı. Kemer yüksekliği, referansın en büyük sapma noktası için işaretli değerdir. Görsel kapsam maskesi, gerçek veride klinik referans oluşturmaz.

### Kemerli örnek

Bilinen 3B referansın kemer yüksekliği **5,226**. Kamera tahmini +0.1°, +47.3°, -45.2°. Sentetik referans kamerası 0°, +45°, −45°.

| Yöntem | Kemer yüksekliği | Sırt derinliği RMS | Sırt şekli RMS | Uç derinliği farkı | +45° / −45° dış kontur RMS, px |
| --- | ---: | ---: | ---: | ---: | --- |
| A | 1,218 | 6,443 | 2,583 | -4,301 | 6,31 / 5,98 |
| B | 1,294 | 6,139 | 2,520 | -3,751 | 5,71 / 5,44 |
| C | 3,898 | 4,449 | 0,695 | -4,908 | 5,03 / 4,39 |
| D | 3,630 | 4,545 | 0,823 | -4,365 | 4,32 / 4,05 |
| E0 | 4,091 | 4,385 | 0,538 | -4,054 | 4,33 / 4,03 |
| E-UV | 4,028 | 4,435 | 0,573 | -4,075 | 4,33 / 4,04 |
| E-N | 3,341 | 4,806 | 1,024 | -4,003 | 4,58 / 4,38 |
| E-UV+N | 4,018 | 4,430 | 0,573 | -4,104 | 4,35 / 4,07 |
| E-sırt | 3,558 | 4,443 | 0,850 | -3,993 | 4,32 / 4,15 |

Kemerli referansta önden gözlenen landmark RMS genel kontur başarısını göstermedi. Üretim B burnu önden 0,54 px RMS ile eşlerken aynı mesh’in çapraz dış kontur hataları tabloda görülüyor. Açı hatasının etkisini azaltmak için kontur değerlendirmesinde bütün ağlar bilinen aynı kameradan yeniden çizildi.

### Beş sentetik örnek

Burun yüzeyi vertex RMS karşılaştırması. Düşük değer daha az 3B geometri hatası gösterir.

| Şekil | A | B | C | D | E0 | E-UV | E-N | E-UV+N | E-sırt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kemerli | 2,855 | 2,739 | 2,835 | 2,744 | 2,773 | 2,768 | 2,773 | 2,796 | 2,786 |
| Asimetrik | 3,102 | 2,794 | 2,838 | 2,795 | 2,786 | 2,786 | 2,809 | 2,808 | 2,799 |
| Düzleştirilmiş | 2,629 | 2,750 | 2,680 | 2,701 | 2,683 | 2,686 | 2,678 | 2,679 | 2,675 |
| Kalkık | 3,756 | 3,715 | 3,654 | 3,624 | 3,624 | 3,616 | 3,577 | 3,577 | 3,562 |
| Geniş | 2,939 | 2,805 | 2,752 | 2,778 | 2,731 | 2,738 | 2,737 | 2,743 | 2,737 |
| Ortalama | 3,056 | 2,960 | 2,952 | 2,928 | 2,919 | 2,919 | 2,915 | 2,921 | 2,912 |

Kiriş çıkarılmış burun sırtı şekli RMS karşılaştırması.

| Şekil | A | B | C | D | E0 | E-UV | E-N | E-UV+N | E-sırt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kemerli | 2,583 | 2,520 | 0,695 | 0,823 | 0,538 | 0,573 | 1,024 | 0,573 | 0,850 |
| Asimetrik | 1,292 | 1,267 | 0,451 | 0,553 | 0,401 | 0,397 | 0,395 | 0,386 | 0,736 |
| Düzleştirilmiş | 0,687 | 0,684 | 0,343 | 0,562 | 0,449 | 0,467 | 0,326 | 0,344 | 0,225 |
| Kalkık | 1,431 | 1,003 | 0,428 | 0,456 | 0,513 | 0,516 | 0,544 | 0,556 | 0,771 |
| Geniş | 0,019 | 0,038 | 0,238 | 0,286 | 0,243 | 0,274 | 0,107 | 0,104 | 0,218 |
| Ortalama | 1,203 | 1,102 | 0,431 | 0,536 | 0,429 | 0,445 | 0,479 | 0,393 | 0,560 |

Burun kanatlarında asimetri karşılaştırması, asimetrik örnekte iki kanadın göreli derinliği üzerinden yapıldı. B’nin işaretli hatası -2,633, E0’ın -0,765, E-UV+N’nin -0,899. Bu deneyde simetri cezası uygulanmadı. Kişiye özgü asimetriyi eksiksiz geri kazanma kanıtı elde edilmedi. Uç ve taban dahil altı bölgenin ölçümleri vaka JSON’larında yer alır.

### Yoğun haritalar ve normal eğimi

| Kemerli örnek | UV eşleşmesi | Normal örneği | Sırt sagittal açı RMS | Ardışık normal açısı değişimi RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ön | 310 | 315 | 15,32° | 3,00° |
| +45° | 182 | 186 | 13,29° | 5,49° |
| −45° | 186 | 188 | 10,76° | 3,28° |

Yüzey normali, FLAME koordinatındaki yerel yönü tahmin eder. Burun çıkıntısı için tek başına mutlak derinlik vermez. Kemerli örnekte E-sırt 66 kenarda iki görünüm desteği buldu. Bu sinyal sırt eğimi RMS’ini veya kemer yüksekliğini E0’a göre iyileştirmedi. Sentetik görüntü alanı ve dar burun tabanı örneklemesi genelleme sınırlarıdır. Görünmeyen delik içi yüzeyler doğrulanmadı.

### Gerçek tripletler

Önceden elle işaretlenmiş sol çapraz dış kontur noktaları değerlendirmede kullanıldı. Bu noktalar fitting hedefi olmadı. Değerler iki yönlü RMS ve kaynak fotoğraf pikseli cinsindendir. İki setin de 3B referansı bulunmuyor.

| Set | Tahmini açılar | A | B | C | D | E0 | E-UV | E-N | E-UV+N | E-sırt |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gerçek set 1 | -6.8° / -36.2° / +50.6° | 15,66 | 20,31 | 7,85 | 13,07 | 12,56 | 12,71 | 13,74 | 13,75 | 13,75 |
| Gerçek set 2 | -4.6° / +21.3° / -39.6° | 21,09 | 23,00 | 7,87 | 11,22 | 10,14 | 9,52 | 16,56 | 16,44 | 16,45 |

### M5 ölçümleri

| Başlık | Ağırlık boyutu | Parametre | İlk kare | Isınmış medyan | Tepe süreç RSS | Çağrı sonu MPS sürücü |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UV | 2,25 GB | 179,7 milyon | 761 ms | 616 ms | 1736 MiB | 1783 MiB |
| Normal | 1,47 GB | 178,6 milyon | 759 ms | 615 ms | 1730 MiB | 1807 MiB |

Her başlık 21 karede çalıştı. Süre bir kare için orijinal ve aynalanmış iki tahmini içerir. Süreye indirme, dosya hazırlığı ve CPU fitting dahil değildir. Bellek sütunları birleşik bellekte birbirine eklenmemelidir.

| Kemerli örnek fitting aşaması | Süre, s |
| --- | ---: |
| A | 0,425 |
| B | 0,102 |
| C_after_B | 1,838 |
| camera_after_B | 0,019 |
| D_matches | 0,357 |
| D_after_matches | 0,368 |
| E_observations | 0,697 |
| E0 | 0,349 |
| E-UV | 0,368 |
| E-N | 0,450 |
| E-UV+N | 0,411 |
| E-sırt | 0,425 |

18 Python testi geçti. Beş referans mesh’in lokal değişikliklerinde yeni kesişme ve ters/dejenere üçgen sayısı sıfır. E deneylerinde kabul edilen değişiklikler burun dışına taşmadı. Gerçek fotoğraflar ve checkpoint’ler yerelde işlendi.
