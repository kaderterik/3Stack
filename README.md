# 3Stack · Fotoğraftan 3D Burun Simülasyonu

3Stack, aynı kişinin üç fotoğrafından dokulu bir **3D kafa modeli** oluşturur. Kullanıcı modeli farklı açılardan inceleyebilir, burun geometrisini düzenleyebilir ve başlangıç modeliyle sonucu karşılaştırabilir. Yüz analizi, doku üretimi ve simülasyon tarayıcıda çalışır. FLAME geometrisini yerel Python servisi hesaplar.

*Marmara Bölgesi Yapay Zekâ Hackathonu · 5–6 Aralık 2026*

[Kurulum](#kurulum) · [Kullanım](#kullanım) · [Ekran görüntüleri](#ekran-görüntüleri) · [Teknik mimari](#teknik-mimari) · [Testler](#testler-ve-sınırlamalar)

![3Stack stüdyosunda dokulu 3D model ve göreli burun kontrolleri](docs/screenshots/03-burun-simulasyonu.webp)

## Neler yapılabilir?

- **Kişiye özel 3D model.** Ön ve iki çapraz fotoğrafla ortak yüz geometrisi ve doku üretilir. Geçerli 90° profiller varsa hesaplamaya dahil edilir.
- **Başlangıç burnunu düzeltme.** Kaynak fotoğrafta görünür burun noktalarıyla modelin izdüşümü karşılaştırılabilir. Uygulanan düzeltme simülasyonun başlangıç geometrisi olur.
- **Canlı burun simülasyonu.** Uzunluk, uç çıkıntısı, uç rotasyonu, köprü yüksekliği, burun genişliği ve kanat genişliği için altı göreli kontrol vardır. Model döndürülebilir, yakınlaştırılabilir ve ayarlar sıfırlanabilir.
- **Karşılaştırma ve dışa aktarma.** Başlangıç ve düzenlenmiş model, yan yana veya perde görünümünde ortak kamerayla incelenebilir. Modeller GLB, parametreler JSON, karşılaştırma paftası PNG veya PDF olarak kaydedilebilir. Düzenleme uygulandığında tam ZIP paketi de indirilebilir.
- **Deneysel saç geometrisi.** İsteğe bağlı yapılandırma, saç maskelerinden renk, saç çizgisi ve görünür hacim tahmini yapar. Saç GLB’ye ayrı bir mesh olarak yazılır.

## Kurulum

**Gereksinimler.** WebGL 2 destekleyen bir tarayıcı, Node.js 20.19+ (20.x) veya 22.12+ ve npm, Python 3.11+ ile uyumlu bir PyTorch kurulumu. Yerel fitting CPU’da çalışır.

### 1. Depoyu klonlayın

```bash
git clone https://github.com/kaderterik/3Stack.git
cd 3Stack
```

### 2. FLAME modelini hazırlayıp backend’i başlatın

FLAME indirme sayfasından **FLAME 2023 Open** ve **MediaPipe Landmark Embedding** arşivlerini alın. Komuttaki yolları açtığınız `.pkl` ve `.npz` dosyalarının konumlarıyla değiştirin. [Resmî FLAME indirme sayfası](https://flame.is.tue.mpg.de/download.php)

```bash
python3 -m venv backend/.venv
backend/.venv/bin/python -m pip install -r backend/requirements.txt
backend/.venv/bin/python -m backend.prepare_model /path/to/flame2023_Open.pkl /path/to/mediapipe_landmark_embedding.npz
backend/.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8788
```

Hazırlanan paket `backend/models/flame-2023-open.npz` konumuna yazılır. Model yüklendiğinde aşağıdaki sağlık isteği `status: ready` ve `optimizer: pytorch` döndürür.

```bash
curl http://127.0.0.1:8788/api/reconstruction/flame/health
```

### 3. Arayüzü açın

Backend açıkken ikinci bir terminalde depo kökünden çalıştırın.

```bash
cd frontend
npm ci
npm run dev
```

Vite’ın terminalde verdiği adresi açın. Varsayılan port `5173`. Vite, FLAME isteklerini yerel `8788` portuna iletir. Tek sunucuyla çalıştırmak için `frontend` içinde `npm run build` çalıştırın ve FastAPI’yi yeniden başlatın. FastAPI derlenmiş arayüzü de `8788` üzerinden sunar.

### Yapılandırma

| Ayar | İşlev |
| --- | --- |
| `FLAME_MODEL_PATH` | Hazırlanmış FLAME paketinin konumunu değiştirir. Backend’i başlatırken ayarlayın. |
| `FLAME_API_TARGET` | Vite proxy’sinin backend adresini değiştirir. Varsayılan `http://127.0.0.1:8788`. |
| `FLAME_CPU_THREADS` | PyTorch CPU iş parçacığı sayısını ayarlar. Varsayılan `2`. |
| `VITE_EXPERIMENTAL_HAIR_PRESETS=true` | Deneysel saç üretimini açar. Vite’ı bu ayarla başlatın veya yeniden derleyin. |
| `VITE_RECONSTRUCTION_DEMO=true` | `?demo=1` ile hazır örnek sahnelere erişim verir. Vite geliştirme modunda varsayılan olarak açıktır. |

[Frontend ortam ayarları](frontend/.env.example) · [Backend kalite eşikleri](backend/README.md#burun-refinasyonu-ve-kabul-e%C5%9Fikleri)

## Kullanım

1. **Fotoğrafları yükleyin.** Aynı kişinin önden ve sağ/sol çaprazdan çekilmiş üç net fotoğrafını seçin. Çapraz çekimlerde yaklaşık 45° açı hedefleyin. Nötr ifade ve burnun tamamının kadrajda olması hizalamaya yardımcı olur. Dosya biçimi JPG, JPEG veya PNG ve üst sınır dosya başına 50 MB.
2. **İsteğe bağlı profilleri ekleyin.** Sağ ve sol 90° profillerden biri veya ikisi eklenebilir. Sonuç ekranı kabul edilen profilleri gösterir. Güvenilir biçimde hizalanamayan bir profil için uyarı gösterilir ve kalan fotoğraflarla işlem sürer.
3. **3D Model Oluştur** düğmesine basın. İkinci ekranda süreyi ve modeli izleyin. Başlangıç burnu inceleme gerektiriyorsa fotoğraf izdüşümüyle kontrol edin ve düzeltmeyi başlangıç geometrisine uygulayın.
4. **Burun Simülasyonuna Başla** ile stüdyoya geçin. Altı kontrolün değerleri −1 ile +1 arasında ve birimsizdir. Birden fazla ayarı birlikte uygulayabilir, son değişikliği geri alabilir veya başlangıç modeline dönebilirsiniz.
5. **Karşılaştırmaya Geç** ile sonucu inceleyin. Orijinal ve düzenlenmiş modelleri aynı açıdan yan yana veya perdeyle karşılaştırın ve çıktıları indirin.

Yerel akış fotoğraf kullanır. Hazır arayüz örneği için Vite açıkken `/reconstruction?demo=1`, `/simulation?demo=1` veya `/comparison?demo=1` rotalarını açabilirsiniz. Hazır örnekte 3D gezinme ve ekran düzeni görülebilir. [Demo varlığı ve atfı](frontend/public/demo-head/ATTRIBUTION.txt)

## Ekran görüntüleri

Görüntüler uygulamanın yerel akışında sentetik portrelerle alındı.

| Fotoğraf yükleme | 3D rekonstrüksiyon |
| --- | --- |
| ![Zorunlu üç görünüm ve isteğe bağlı 90 derece profil alanları](docs/screenshots/01-fotograf-yukleme.webp) | ![Oluşturulan 3D kafa modeli, canlı önizleme ve toplam süre](docs/screenshots/02-rekonstruksiyon.webp) |

| Öncesi ve sonrası |
| --- |
| ![Orijinal ve düzenlenmiş modellerin yan yana karşılaştırması ve dışa aktarma seçenekleri](docs/screenshots/04-karsilastirma.webp) |

## Teknik mimari

```mermaid
flowchart LR
    subgraph Browser["Tarayıcı · React ve TypeScript"]
        Photos["3 zorunlu fotoğraf ve 2 isteğe bağlı profil"]
        Points["MediaPipe Face Landmarker"]
        Mask["MediaPipe Selfie Multiclass maskeleri"]
        Bake["Görünürlük denetimli 3072 px UV atlası"]
        Hair["İsteğe bağlı saç kartları"]
        GLB["Nötr kafa ve GLB"]
        Studio["Three.js stüdyo ve göreli burun düzenleme"]
        Export["Karşılaştırma ve dışa aktarma"]
        Photos --> Points
        Photos --> Mask
        Mask --> Bake
        Mask --> Hair
        Bake --> GLB
        Hair --> GLB
        GLB --> Studio --> Export
    end
    subgraph Local["Yerel servis · FastAPI ve PyTorch"]
        Fit["Ortak FLAME 2023 Open fitting"]
    end
    Points -->|"468 adet 2B nokta, ilk rotasyon ve boyut"| Fit
    Fit -->|"Nötr ağ, çekim projeksiyonları ve kamera"| Bake
    Fit -->|"Kafa yüzeyi ve çekim projeksiyonları"| Hair
```

| Aşama | Uygulama |
| --- | --- |
| **Girdi ve landmark eşlemesi** | MediaPipe fotoğraf başına 468 adet 2B nokta ve ilk kafa rotasyonunu çıkarır. FLAME resmi eşlemedeki 105 barycentrik noktayı kullanır. Önden görünümde 13 ek çene noktası hesaba katılır. [Fotoğraf analizi](frontend/src/services/facePhoto.ts) · [FLAME fitting](backend/flame.py) |
| **Çok açılı optimizasyon** | PyTorch ortak 100 şekil katsayısını, fotoğraf başına 40 ifade katsayısını ve perspektif kameraları Adam ve L-BFGS ile optimize eder. Kamera rotasyonu, düzlemde öteleme, mesafe ve odak ayrı hesaplanır. 90° profillerde örtülü noktalar elenir ve üç zorunlu açı daha yüksek ağırlık taşır. [Backend analizi](backend/README.md) |
| **Burun refinasyonu ve kalite** | Görünür burun noktaları daha yüksek ağırlık alır. Son iyileştirme kameraları ve ifadeleri sabit tutarak ortak şekli günceller. Nötr geometri genel ve buruna özgü RMS eşikleriyle değerlendirilir. Gerekirse kullanıcıya fotoğraf izdüşümüyle manuel düzeltme açılır. [Kalite kuralları](backend/README.md#burun-refinasyonu-ve-kabul-e%C5%9Fikleri) · [Manuel düzeltme](frontend/src/services/personalNose.ts) |
| **Segmentasyon ve doku** | Selfie Multiclass, cilt ile saç ve arka plan gibi sınıfları ayırır. 3072 × 3072 UV atlasına doku aktarılırken örtülme, kamera açısı, maske güveni ve pozlama hesaba katılır. Şakak çevresinde saç sınırına yakın örnekler ayrıca denetlenir. [UV atlası](frontend/src/services/flameTexture.ts) |
| **Deneysel saç** | Saç çizgisi ve hacim, görüntü maskeleri ile FLAME yüzeyine uydurulur. Katmanlı alfa maskeli kartlar ve MakeHuman tutamları kullanılır. Uzun saçın yan tutamları ayrı ayrı ayarlanır. `AvatarHair` GLB’de ayrı bir mesh’tir. [Saç üretimi](frontend/src/services/hair/presets.ts) · [Uzun tutam fitting’i](frontend/src/services/hair/longDrape.ts) |
| **Simülasyon ve çıktı** | React Three Fiber sahnesinde burun bölgesinin vertex konumları ve normalleri güncellenir. Düzenlenen GLB aynı topoloji ve UV koordinatlarını kullanır. PNG ve PDF paftaları ayrı render sahnesinde hazırlanır. [Burun adaptörü](frontend/src/adapters/relativeNoseAdapter.ts) · [Dışa aktarma](frontend/src/services/exportService.ts) |

**Veri akışı.** Yerel `POST /api/reconstruction/flame/fit` isteği landmark’ları, rotasyonları ve görüntü boyutlarını taşır. Fotoğraflar ve segmentasyon maskeleri tarayıcıda işlenir. İndirilen GLB ve paftalar yüz verisi içerir. [API sözleşmesi](backend/app.py) · [İstemci isteği](frontend/src/services/flameClient.ts)

### Depo düzeni

| Dizin | İçerik |
| --- | --- |
| [`frontend/`](frontend/) | React arayüzü, MediaPipe, UV doku, Three.js görüntüleme ve dışa aktarma |
| [`backend/`](backend/) | FastAPI, PyTorch fitting, model hazırlama ve sentetik testler |
| [`experiments/`](experiments/) | Üretim akışından bağımsız geometri, kamera, saç ve derinlik deneyleri |
| [`docs/screenshots/`](docs/screenshots/) | README’de kullanılan uygulama görüntüleri |

[Frontend kılavuzu](frontend/README.md) · [Backend kılavuzu](backend/README.md)

### Araştırma çalışmaları

Üretim akışı MediaPipe ve FLAME 2023 Open kullanır. Yerel kontur ve vertex refinasyonu, Pixel3DMM yoğun UV ve normal tahminleri ve VGGT derinlik hizalaması bağımsız deneyler olarak saklanır. [C ve silüet](experiments/nose_silhouette/README.md) · [D ve sabit kamera](experiments/nose_d/README.md) · [E0 doğrulaması](experiments/e0_validation/README.md) · [Adaptif refinasyon](experiments/adaptive_nose/README.md) · [Pixel3DMM](experiments/pixel3dmm_nose/README.md) · [VGGT](experiments/vggt_probe/README.md)

## Testler ve sınırlamalar

```bash
backend/.venv/bin/python -m unittest backend.test_flame -v
npm --prefix frontend run typecheck
npm --prefix frontend run build
```

Backend testleri perspektif projeksiyonunu, görünürlük maskelerini, burun kalite eşiklerini ve isteğe bağlı profillerin ortak geometriye katkısını sınar. Önceki iki yerel fotoğraf setinde burun izdüşüm RMS’i kamera hizalamasından ortak fitting sonrasına **%6,48’den %3,02’ye** ve **%4,54’ten %2,57’ye** düştü. RMS, görüntüde dış göz köşeleri arasındaki mesafeye normalize edilir ve 2B nokta uyumunu ölçer. [Testler ve önceki ölçümler](backend/README.md#do%C4%9Frulama)

Fotoğraflarda görünmeyen kafa, boyun ve arka saç bölgeleri tahmin edilir. Lens distorsiyonu ve kesin fiziksel ölçek mevcut yerel akışta ölçülmez. Göreli burun simülasyonu klinik olarak doğrulanmış ameliyat sonucu sunmaz.

## Lisanslar ve atıflar

- **FLAME 2023 Open** Max Planck Institute for Intelligent Systems tarafından CC BY 4.0 ile yayımlanmıştır. 3Stack, modelin şekil ve ifade tabanını kullanır, fotoğraflardan geometriyi uydurur ve dokuyu yerelde üretir. [Resmî model lisansı](https://flame.is.tue.mpg.de/modellicense.html#open-model-license) · [FLAME yayını](https://doi.org/10.1145/3130800.3130813)
- **MediaPipe** yüz noktaları ve segmentasyon varlıklarının sürümleri, kaynakları ve lisans bilgileri kayıtlıdır. [Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) · [Varlık bildirimi](frontend/src/assets/mediapipe/NOTICE)
- **MakeHuman** saç varlıkları CC0 kapsamındadır. **Lee Perry-Smith** taraması hazır örnekte kullanılır ve CC BY 3.0 kapsamındadır. [Saç atıfları](frontend/src/assets/hair/ATTRIBUTION.md) · [Demo taraması atfı](frontend/public/demo-head/ATTRIBUTION.txt)
