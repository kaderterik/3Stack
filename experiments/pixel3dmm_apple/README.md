# Pixel3DMM tahmin ağlarının Apple M5 uyumluluğu

## Sonuç

Pixel3DMM’in resmî kodundaki DINO tabanlı UV ve yüzey normali tahmin grafikleri Apple M5’te CPU ve PyTorch MPS ile çalıştı. Bu deney, taban konfigürasyonunu, rastgele ağırlıkları ve 512 × 512 sentetik RGB girdisini kullandı. Eğitilmiş UV ve normal checkpoint’leri indirme kotasına takıldı. Üç kaynak fotoğraftan harita, burun doğruluk ölçümü ve eğitilmiş model için uçtan uca süre elde edilemedi.

Deney dosyaları bu klasörde, ağırlık indirme yanıtları ve sentetik çıktılar yerel geçici dizinde tutuldu. Mevcut fotoğraflar tahmin girdisi olarak açılmadı veya aktarılmadı. Backend, frontend ve A/B/C/D deneylerine bu çalışma kapsamında değişiklik uygulanmadı. Mevcut sekiz backend testi `python -B -m unittest backend.test_flame` ile geçti.

## Donanım ve yerel performans

Doğrulanan cihaz Mac17,2, Apple M5, 10 GPU çekirdeği, Metal 4 ve 32 GiB birleşik belleğe sahip. İşletim sistemi macOS 26.6.2 arm64. Deneyde Python 3.14.7, PyTorch 2.15.0, torchvision 0.29.2 ve timm 1.0.31 kullanıldı. MPS derlenmiş ve kullanılabilir durumdaydı. PyTorch cihaz adı Apple M5, önerilen bellek sınırı yaklaşık 24,96 GiB gösterdi. CUDA çalışma zamanı bulunmadı. MPS testlerinde operatörlerin CPU’ya geri dönüşü `PYTORCH_ENABLE_MPS_FALLBACK=0` ile kapatıldı. [PyTorch MPS](https://docs.pytorch.org/docs/main/notes/mps.html)

| Tahmin başlığı | Aygıt | İlk çağrı | Isınmış medyan | Tepe süreç RSS | Çağrı sonu MPS canlı / sürücü |
| --- | --- | ---: | ---: | ---: | ---: |
| UV, 2 kanal | CPU | 304,55 ms | 298,02 ms | 690,42 MiB | — |
| UV, 2 kanal | MPS | 865,89 ms | 120,14 ms | 636,20 MiB | 131,43 / 1.210,77 MiB |
| Normal, 3 kanal | CPU | 302,34 ms | 297,43 ms | 689,42 MiB | — |
| Normal, 3 kanal | MPS | 224,93 ms | 121,96 ms | 632,61 MiB | 132,43 / 1.218,78 MiB |

Her satır ayrı süreçte tek 512 × 512 sentetik görüntü için ölçüldü. Her çağrı orijinal ve yatay aynalanmış ileri geçişler ile sonuç birleştirmeyi içeriyor. İlk çağrıdan sonraki üç tekrarın medyanı alındı. CPU dört iş parçacığı kullandı. MPS süreleri cihaz senkronizasyonu ile ölçüldü ve CPU’ya çıktı kopyalama hariç bırakıldı. Süreye model oluşturma, dosya okuma, kırpma ve fitting dahil değil. MPS sürücü sayısı çağrı sonundaki allocator değeridir. Birleşik bellekte süreç RSS ile toplanarak toplam kullanım çıkarılamaz. Bu konfigürasyonda MPS ısınmış çağrılarda yaklaşık 2,4–2,5 kat hızlıydı. Aynı sentetik girdi ve ağırlıklarda CPU–MPS UV mutlak farkının maksimumu 5,96 × 10⁻⁸, normalin açısal farkının %95 yüzdelik değeri 1,24 × 10⁻⁵ dereceydi.

## Tahmin grafiği, fitting ve checkpoint’ler

- Resmî CLI, her fotoğrafı 512 × 512 boyutta ve 0–1 RGB olarak işler. UV ve normal ayrı checkpoint’lerden yüklenir. Betik her yüzü ayrı tahmin eder. Ortak şekil ve kamera optimizasyonu tracker içinde yer alır. CLI modeli, girdiyi ve maskeyi `.cuda()` ile taşır. Opsiyonel UV görselleştirmesinin import ettiği yardımcı kod PyTorch3D kNN ve CUDA çağrıları içerir. [Resmî tahmin betiği](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/scripts/network_inference.py#L108) · [UV görselleştirme](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/src/pixel3dmm/utils/uv.py)
- İncelenen DINO `Network.forward` yolu timm encoder, attention, lineer katmanlar, ConvTranspose2d ve tensör yeniden düzenleme kullanır. CUDA AMP import’u bu ileri geçişte çağrılmıyor. Attention’ın hızlı yolu cihazı kontrol ediyor ve MPS’de genel tensör yoluna geçebiliyor. Deney, kaynak dosyayı değiştirmeden Lightning eğitim tabanını `nn.Module` ile değiştirdi ve timm’in dışarıdan backbone ağırlığı istemesini kapattı. Base YAML’da açık olan `use_uv_enc` deneyde kapalıydı. Bu dal, resmî CLI’ın RGB ve maske girdisi dışında bir UV girdisi gerektirir. Ağırlıklar geldiğinde her checkpoint’in iç konfigürasyonu ve model anahtarları kullanılmalı. [Ağ kaynak kodu](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/src/pixel3dmm/lightning/p3dmm_network.py#L1980) · [Base YAML](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/configs/base.yaml)
- Resmî tracker, görünürlük ve yüzey normali kayıpları için nvdiffrast renderer kullanır. UV eşleme CUDA/PyTorch3D tüketir. Bu katmanlar izole tahmin deneyinin dışında. Öğrenilmiş haritalardan yararlanmak için 3Stack’in kendi CPU fitting kodunda örneklenmiş UV karşılıkları ve görünür yüzey normalleri kullanılabilir. [Tracker ve kayıplar](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/src/pixel3dmm/tracking/tracker.py#L965) · [nvdiffrast renderer](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/src/pixel3dmm/tracking/renderer_nvdiffrast.py)
- Resmî Drive kaynakları UV için `1SDV_8_qWTe__rX_8e4Fi-BE3aES0YzJY` ve normal için `1KYYlpN-KGrYMVcAOT22NkVQC0UAfycMD`. Her iki bağlantının doğrudan indirme ve onay formu akışı HTTP 200 içinde 2.040 baytlık kota HTML’i döndürdü. Önizleme ekranı tam dosyayı sağlamadı. Resmî GitHub Releases bölümünde alternatif bir checkpoint bulunamadı. Depo lisansı CC BY-NC 4.0. Yayımlanan ağırlıklar için ayrı bir ticari izin bulunamadı ve arşiv içi lisans incelenemedi. FLAME Open lisansı tek başına Pixel3DMM ağırlıklarına kullanım hakkı vermez. [Resmî indirme betiği](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/install_preprocessing_pipeline.sh#L39) · [Resmî Releases](https://github.com/SimonGiebenhain/pixel3dmm/releases) · [Pixel3DMM lisansı](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/LICENSE) · [FLAME lisansı](https://flame.is.tue.mpg.de/modellicense.html)

## ONNX ve Core ML

ONNX opset 18'e TorchScript üzerinden yapılan ilk UV export, dinamik girişte ViT pozisyon gömülerini yeniden örnekleyen `aten::_upsample_bicubic2d_aa` operatöründe durdu. Pozisyon gömüleri resmî 512 × 512 giriş için bir kez hesaplanarak grafiğe sabitlendi. Sabit grafiğin PyTorch çıktısı dönüştürülmeden önce dinamik referansla karşılaştırıldı. İki ağ da ONNX Runtime 1.32.0 ile CPU’da ve Core ML EP + CPU oturumunda çalıştı. Core ML EP profilinde her başlık için dört Core ML parçası ve beş CPU düğümü görüldü. PyTorch ile ham haritaların maksimum farkı 3 × 10⁻⁸’in altındaydı. Bu karşılaştırma sabit 512 boyutta, tek ileri geçişli ve eğitimsiz grafik içindir. Core ML’in CPU/GPU/Neural Engine iş dağılımı bu profilden belirlenemiyor. [ONNX Runtime Core ML EP](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)

Python 3.14 ve Core ML Tools 9.0 ile doğrudan TorchScript → ML Program dönüşümü önce `aten::Int` dönüşümünde skaler dizi hatası verdi. NumPy 2.3.5 ile dönüşüm ilerledi, ancak yerel ağırlık yazıcısı yüklenemedi (`BlobWriter not loaded`). Aynı 512 piksel TorchScript grafiğini ayrı Python 3.9 / PyTorch 2.7.0 / Core ML Tools 8.3.0 ortamı kabul etti ve iki FP32 `.mlpackage` oluşturdu. macOS Core ML API’si CPU, GPU ve Neural Engine’i listeledi. Swift probu paketleri `.all` ile çalıştırdı. Kullanılabilir aygıtların listesi ve `.all` seçimi tek tek operatörlerin Neural Engine’de yürüdüğünü kanıtlamaz. [Apple PyTorch dönüşüm akışı](https://apple.github.io/coremltools/docs-guides/source/convert-pytorch-workflow.html)

| Native Core ML | İlk tek geçiş | Isınmış tek geçiş medyanı | PyTorch'a göre en büyük mutlak fark |
| --- | ---: | ---: | ---: |
| UV | 97,97 ms | 51,25 ms | 2,24 × 10⁻⁸ |
| Normal | 98,17 ms | 51,55 ms | 1,86 × 10⁻⁸ |

Native süre, paket derleme ve yükleme sonrasındaki model çağrısına ait. Üç ısınmış tekrar ölçüldü. Her paket, kendi referansını oluşturan sentetik RGB girdisiyle karşılaştırıldı. Bu tablo ham tek geçişi, PyTorch tablosu ise iki yönün birleştirilmesini ölçüyor.

İlk gerçek checkpoint deneyi için MPS, kaynak PyTorch davranışını koruyan doğrudan yol. ONNX Runtime ve Swift/Core ML, Python gerektirmeyen yerel dağıtım seçenekleri. Her ikisi de yüklenen gerçek checkpoint mimarisinde ayrı parite testinden geçmeli.

## Burun kapsamı ve FLAME Open aktarımı

Upstream OBJ ve yerel Open paketi 5.023 vertex ve 9.976 üçgen içeriyor. Her sıralı üçgen indeksi eşleşti. OBJ köşe UV’lerinin %99,05’i vertex UV tablosuyla 10⁻⁵ toleransta eşleşti. Kanonik UV tablosunda geçerli işaretlenen vertex’lerin sayısı 2.473. Mevcut burun bölge analizinin 434 aday vertex’inin 338’i bu tabloda. FLAME no-jaw pickle’ı ve shape basis bu deneyle karşılaştırılmadı. Aşağıdaki sayılar yalnızca kanonik eşleme kapsamını gösterir. Üç görünümde gerçek, güvenilir eşleşme sayısı ölçülmedi. [Resmî UV kaybı ve kanonik V dönüşümü](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/src/pixel3dmm/tracking/losses.py#L46)

| Bölge | Yerel ROI vertex’i | Kanonik geçerli listedeki vertex |
| --- | ---: | ---: |
| Köprü | 46 | 46 |
| Sırt | 50 | 46 |
| Uç ve taban | 108 | 99 |
| Kanatlar | 230 | 147 |

1. **Girdi ve haritalar.** Resmî ağırlıklar edinildiğinde checksum ve eksiksiz parametre yüklemesi doğrulanmalı. Üç yerel fotoğraf için EXIF yönünü ve kırpmanın ileri/ters dönüşümünü kaydetmek gerekir. Önce resmî kırpma ve maskeyle parite, ardından mevcut MediaPipe maskesi ve kırpmasının etkisi ölçülebilir. Her görüntü için float32 iki kanallı UV, üç kanallı birim normal ve ayrı geçerlilik maskesi kaydedilir. Resmî tracker kanonik UV eşlemesi için OBJ’nin V eksenini ters çevirir. Normallerin PNG kanal düzeni `[x, -z, -y]`. Yönleri 3Stack uzayına taşımadan önce bilinen sentetik mesh üzerinde eksen ve işaret testi gerekir. [UV ve normal kodlayıcısı](https://github.com/SimonGiebenhain/pixel3dmm/blob/fcd1fa973c7715b02a8948dfc679dff53cf85924/scripts/network_inference.py#L140)
2. **Yoğun gözlemler.** Üretim texture atlasından bağımsız kanonik UV ile eşleştirme yapılabilir. Maske, ters eşleme tutarlılığı, açı ve mesh görünürlüğü filtrelerinden geçen UV→piksel gözlemleri CPU’da KD-ağaç veya barycentrik örnekleme ile çıkarılabilir. Üç fotoğraf, aynı 3B kimlik geometrisine ve kendi kamera parametrelerine bağlı ayrı gözlemler olarak değerlendirilir. İlk geometri deneyi için burun dışından tahmin edilmiş kameralar sabitlenir. Görünüm başına ağırlıklar normalize edilir. Uzamsal yön kaybı için güvenilir eşleşmelerde normal açısı kullanılır. Bu yaklaşımda nvdiffrast diferansiyellenebilir rasterizer zorunlu değildir.
3. **Doğruluk kapısı.** Burun köprüsü ve sırt eğrisi, uç çıkıntısı ve kanat asimetrisi ayrı değerlendirilmeli. Kanat çevresindeki kanonik boşluklar ve burun tabanındaki öz örtülme gözlem sayısını azaltabilir. Normal yönü mutlak derinlik sağlamaz. Görünmeyen burun deliği içi bu üç açıyla doğrulanamaz. Önceki 45° raporundaki baz sınırlamaları geçerli. A/B ve deneysel referanslarla sentetik gerçek 3B hata ve fitting dışında tutulan bağımsız kontur ölçümü iyileşirse lokal vertex refinement ayrı bir deney olarak değerlendirilebilir. Mevcut üç açı 0° ve ±45° olarak kalır.

## Tekrar üretim

Kaynak checkout `fcd1fa973c7715b02a8948dfc679dff53cf85924` olmalı. İzole ortamda PyTorch ve torchvision, timm, einops, OmegaConf, NumPy ve Pillow gerekir. Dönüşüm testleri ayrıca ONNX/ONNX Runtime veya Core ML Tools kullanır. Komutlar fotoğraf veya checkpoint almaz.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
export PYTHONDONTWRITEBYTECODE=1
upstream=/private/tmp/3stack-pixel3dmm/upstream
results=/private/tmp/3stack-pixel3dmm-apple
mkdir -p "$results"
for device in cpu mps; do
  for prediction in uv_map normals; do
    python experiments/pixel3dmm_apple/probe.py --upstream "$upstream" \
      --device "$device" --prediction "$prediction" --output "$results/$device-$prediction"
  done
done
python experiments/pixel3dmm_apple/convert_probe.py --upstream "$upstream" \
  --folder "$results" --format onnx --prediction uv_map
swift experiments/pixel3dmm_apple/coreml_probe.swift
```

Core ML için `convert_probe.py --format torchscript` ile başlık başına sabit grafik ve sentetik referans dosyaları kaydedilir. Sonra uyumlu izole Python ortamında kaydedilen TorchScript grafiği dönüştürülür.

```sh
python experiments/pixel3dmm_apple/convert_probe.py --upstream "$upstream" \
  --folder "$results" --format torchscript --prediction uv_map
python3.9 - "$results" <<'PY'
from pathlib import Path
import sys
import coremltools as ct
import torch

folder = Path(sys.argv[1])
graph = torch.jit.load(str(folder / "uv_map.torchscript.pt"), map_location="cpu").eval()
model = ct.convert(graph, inputs=[ct.TensorType(name="rgb", shape=(1, 1, 512, 512, 3))],
                   minimum_deployment_target=ct.target.macOS14,
                   compute_precision=ct.precision.FLOAT32, skip_model_load=True)
model.save(str(folder / "uv_map.mlpackage"))
PY
swift experiments/pixel3dmm_apple/coreml_probe.swift "$results/uv_map.mlpackage" \
  "$results/uv_map-rgb-f32.bin" "$results/uv_map-expected-f32.bin"
```
