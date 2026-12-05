# D · Sabit kamera ve lokal burun geometrisi

Bu deney yalnız mevcut üç görünümle çalışır. A, `3ce04ee` sürümündeki fitting, B mevcut FLAME fitting ve C mevcut lokal silüet deneyidir. D, backend veya frontend giriş noktalarına bağlı değildir.

1. **Kamera.** B’nin nötr şekli ve ifade telafisi sabit bir başlangıç olarak tutulur. Göz köşeleri, kaşlar, göz kapakları, ağız köşeleri ve çene merkezi üzerinden perspektif rotasyon, öteleme, uzaklık ve odak robust en küçük karelerle tekrar hesaplanır. Burun landmark’ları bu aşamaya girmez. Geri kazanılan ifade ve kamera prior’ları hâlâ B’ye bağlıdır. Yeniden tahmin edilen kamera, sonraki eşleme ve optimizasyon aşamalarında sabitlenir. Şablon şekli, yalnız üst yüz ve odak prior'ında ±%10 değişim ayrı duyarlılık testleridir.
2. **Yüzey eşleme.** Z-buffer ve bakış açısı, üç karede aynı aday yüzey vertex’inin görünürlüğünü denetler. OpenCV, tangent düzlemdeki küçük yamaları FLAME kameralarına taşır. Normalize korelasyon pozlama farkını kısmen bastırır. İki farklı fotoğraf çiftinde iyi ve belirgin derinlik tepe noktası, üçüncü çiftte doğrulama ve iki yönlü ±2 piksel yama kaydırma kontrolü gerekir. Kabul edilen derinlik, aynı 3B vertex normalindeki yer değişimini sınırlar. SIFT, karşılıklı oran ve yaklaşık epipolar hata kontrolüyle ayrı tanıdır. SIFT adayları optimizasyona girmez.
3. **Lokal fitting.** Sınırda sıfıra inen burun maskesi, normal yönünde sınırlı yer değiştirme üretir. Robust landmark, görünür çift yönlü kontur ve yeterli eşleşme varsa 3B yama kaybı eklenir. Laplasyen ve yer değiştirme terimleri kullanılır. Sağ ve sol yarıyı eşitleyen terim yoktur. D, burun dışı vertex’leri ve üçgen sırasını sabit tutar, yeni proper kesişme, ters yön ve ciddi alan küçülmesini denetler. Görünmeyen bölgelerde fotoğraf derinliği üretilmez. Yama kanıtı yoksa D, güvenilir dış kontur ve landmark ile kısıtlı çalışır. Kontur ve yama kanıtı birlikte yoksa B şekli korunur.

## Tekrar üretme

Deney için ayrı macOS Python ortamında CPU PyTorch, SciPy, NumPy, Pillow ve `opencv-python-headless` gerekir. Yerelde OpenCV 5.1.0 arm64 kullanıldı. Mevcut backend paketlerine kurulum yapmadan çalıştırılabilir.

```sh
git show 3ce04ee:backend/flame.py > /tmp/flame-A.py
python -B -m experiments.nose_d.run --baseline /tmp/flame-A.py \
  --input /path/observations.json --photos /path/front.jpg /path/right.jpg /path/left.jpg \
  --manual /path/existing-outline-points.json --side 1 --label "Set 1" --output /tmp/nose-d/set-1

python -B -m experiments.nose_d.run --baseline /tmp/flame-A.py \
  --synthetic asymmetric --label "Asimetrik sentetik burun" --output /tmp/nose-d/asymmetric

python -B -m unittest experiments.nose_d.test_experiment backend.test_flame experiments.nose_silhouette.test_refine
```

Diğer sentetik varyant için `--synthetic basis` kullanılır. Her iki varyantın fit girdileri 0° ve ±45°; ±30° ile ±60° yalnız sentetik değerlendirmede kullanılır. `--profile A|B|C|D` tek yöntemin CPU süresini ve tepe RSS’ini ayrı bir süreçte ölçmek içindir. Gerçek görüntüdeki manuel nokta listesi, önceki deneyin bağımsız sol çapraz değerlendirmesidir. Bu liste fit tamamlandıktan sonra okunur.
