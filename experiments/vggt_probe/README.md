# VGGT-1B tek örnek deneyi

Deney, önceki E0 doğrulamasındaki kemerli 1 örneğinin üç sentetik karesini kullanır. Girdiler aynı bilinen FLAME yüzeyinin 0°, +45° ve −45° görüntüleridir. Ölçümler bilinen 3B referansa karşı yapılabilir. Fotoğraflar ve tahminler yerel kalır. Üretim kodu deneyden bağımsızdır.

Resmî ağırlık SHA-256 ile doğrulanır. Üç kırpılmış 392 × 392 kare, aynı VGGT çağrısına girer. Encoder MPS FP16, kamera, derinlik ve point head’leri MPS FP32 çalışır. CPU operatör geri dönüşü kapatılır. Haritalar ve kamera parametreleri `predictions.npz` dosyasında saklanır. Kameralar OpenCV dünya→kamera dönüşümü olarak kaydedilir. Derinlikten elde edilen noktalar ortak dünya koordinatındadır. Mutlak fiziksel ölçek ölçülmez. [Resmî kod](https://github.com/facebookresearch/vggt) · [Resmî checkpoint](https://huggingface.co/facebook/VGGT-1B)

Burun dışı landmark’larla pozitif ölçekli, yansımasız Sim(3) hesaplanır. Anatomik landmark’ların bir bölümü üç görünümde de hizalama dışında bırakılır. Derinlik ve point map uyuşması, mesh görünürlüğü ve en az iki görünüm desteği burun kısıtlarını belirler. Hizalama veya görünürlük eşiği sağlanmazsa ağ B olarak korunur. Sırt, kemer, uç ve taban ölçümleri aynı bilinen 3B referans kullanılarak raporlanır.

```sh
export PYTHONPATH=/path/to/vggt
export PYTORCH_ENABLE_MPS_FALLBACK=0
export HF_HUB_OFFLINE=1
python -m experiments.vggt_probe.predict --upstream /path/to/vggt \
  --checkpoint /path/to/model.pt --case /path/to/arched-1 --output /path/to/results
python -m experiments.vggt_probe.compare --model backend/models/flame-2023-open.npz \
  --case /path/to/arched-1 --output /path/to/results
```
