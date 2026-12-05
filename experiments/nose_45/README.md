# Üç fotoğrafla burun geometrisi denetimi

Bu deney üretim fitting’ine ve fotoğraf yükleme ekranına bağlı değildir. A, `3ce04ee` sürümündeki FLAME fitting. B, mevcut burun ağırlıklı FLAME. C, mevcut bağımsız silüet ve lokal normal yer değiştirmesi deneyi.

Denetim üç ayrı ölçüm kullanır.

- Kaynak kamera panosunda fotoğrafla eşleşen piksel kadrajı ve B’nin fotoğraf başına perspektifi korunur. A ve C nötr geometrileri, B’nin ifadesinde ve aynı kamera parametreleriyle projekte edilir. Böylece aynı panoda şekil farkı, fotoğraf başına değişen A/B kamera ayarlarından ayrılabilir.
- Nötr panoda üç yöntem tam 0° ve ±45° kameralarla, ortak perspektif ve büyütmeyle görünür. Gerçek çekimlerin açıları bu ideal açılara dönüştürülmüş sayılmaz. Sentetik deney tam bu üç açıdaki girdilerle baştan fit edilir.
- Sayısal incelemede 13 landmark, ortak kamera ve yöntemlerin kendi kamera sonuçları, görünür FLAME yüzeyi, önceki manuel kontur, odak/mesafe duyarlılığı, FLAME alt uzayına projeksiyon ve bağımsız CPU yama eşleme tanısı ayrı raporlanır. Manuel kontur, C tamamlandıktan sonra okunur. Yama eşlemesi üretim mesh’ini veya A/B/C sonucunu güncellemez.

## Çalıştırma

Mevcut CPU PyTorch, SciPy, NumPy, Pillow ve yerel FLAME paketi gerekir. A’nın kaynak dosyası güvenilir proje commit’inden alınır.

```sh
git show 3ce04ee:backend/flame.py > /tmp/flame-A.py
python -B -m experiments.nose_45.run \
  --mode real --label "Set 1" --baseline /tmp/flame-A.py \
  --input /path/three-view-requests.json \
  --photos /path/front.jpg /path/right.jpg /path/left.jpg \
  --manual /path/outline-points.json --manual-side 1 \
  --output /tmp/nose-45/set-1

python -B -m experiments.nose_45.run \
  --mode synthetic --label "Sentetik 0° ve ±45°" \
  --baseline /tmp/flame-A.py --output /tmp/nose-45/sentetik
```

Manuel kontur isteğe bağlıdır ve mevcut deney verisinin sol çapraz karesine aittir. `--manual-side` bu görüntüde burnun taşma yönünü ifade eder. Fit’e dördüncü görünüm verilmez. Çıktılar JPG panoları ve ham JSON ölçümleridir. Görünür vertex sayısı gerçek yüzey ölçümü değil, eldeki FLAME adayı ve geri kazanılan kamera üzerinden hesaplanan bir uygunluk tahminidir.
