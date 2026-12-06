# 3Stack — Fotoğraftan 3D Burun Simülasyonu

Marmara Bölgesi Yapay Zekâ Hackathonu | 5–6 Aralık 2026

## Proje hakkında

3Stack, aynı kişinin önden ve sağ/sol çaprazdan çekilmiş üç fotoğrafından kişiye özgü, dokulu bir 3D yüz modeli oluşturmayı ve burun geometrisini etkileşimli olarak düzenlemeyi amaçlayan bir web uygulamasıdır. Kullanıcı modeli farklı açılardan inceleyebilir, önce/sonra karşılaştırması yapabilir ve çıktıları dışa aktarabilir. Uygulama bir prototiptir; klinik ölçüm veya cerrahi sonuç garantisi sunmaz.

## Kurulum ve çalıştırma

### Gereksinimler

- Python 3.11 veya üzeri (uyumlu PyTorch sürümü ile).
- Node.js 20.19+ (20.x) veya 22.12+ ve npm.
- WebGL 2 destekleyen güncel tarayıcı.
- CPU üzerinde çalışabilen yerel backend; GPU zorunlu değildir. Minimum RAM ve işlemci gereksinimi ölçülmemiştir.
- FLAME 2023 Open modeli ve MediaPipe Landmark Embedding dosyası.

### 1. Kaynak kod

Bu depoyu GitHub üzerinden klonlayın veya ZIP olarak indirip açın. Aşağıdaki backend komutlarını depo kökünde çalıştırın.

### 2. Backend (macOS/Linux)

[FLAME resmi indirme sayfasından](https://flame.is.tue.mpg.de/download.php) **FLAME 2023 Open** ve **MediaPipe Landmark Embedding** arşivlerini indirip açın. Örnek komuttaki dosya yollarını kendi indirdiğiniz dosyaların gerçek yollarıyla değiştirin.

```bash
python3 -m venv backend/.venv
backend/.venv/bin/python -m pip install -r backend/requirements.txt
backend/.venv/bin/python -m backend.prepare_model /path/to/flame2023_Open.pkl /path/to/mediapipe_landmark_embedding.npz
backend/.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8788
```

Hazırlanan modelin varsayılan yolu `backend/models/flame-2023-open.npz` dosyasıdır. Başka bir konum için `FLAME_MODEL_PATH` ortam değişkeni kullanılabilir. Model hazır olduğunda `http://127.0.0.1:8788/api/reconstruction/flame/health` adresi durum bilgisi döndürür.

### 3. Frontend

Backend açık kalırken depo kökünde ikinci bir terminal açın:

```bash
cd frontend
npm ci
npm run dev
```

Terminalde gösterilen Vite adresini tarayıcıda açın (genellikle `http://localhost:5173`). Vite, API isteklerini yerel 8788 portuna yönlendirir. Farklı backend adresi için `FLAME_API_TARGET` kullanılabilir.

Üretim derlemesi için frontend dizininde `npm run build` çalıştırın. Derlemeden sonra FastAPI yeniden başlatıldığında site 8788 portundan da sunulabilir.

## Sistem mimarisi

```mermaid
flowchart TD
    A[Üç yüz fotoğrafı] --> B[Tarayıcı: MediaPipe yüz noktaları ve poz]
    B --> C[FastAPI: landmark, rotasyon, görüntü boyutu]
    C --> D[PyTorch: çok açılı FLAME fitting ve burun refinasyonu]
    D --> E[Tarayıcı: geometri ve kamera sonuçları]
    A --> F[Tarayıcı: segmentasyon ve UV doku]
    E --> F
    F --> G[Dokulu GLB]
    G --> H[Burun düzenleme ve karşılaştırma]
    H --> I[GLB, JSON, PNG, PDF, ZIP]
```

Frontend fotoğraf başına 468 adet 2B yüz noktası çıkarır. Backend üç açı üzerinden 100 ortak şekil katsayısı, her çekime özgü 40 ifade katsayısı ve perspektif kamera parametrelerini optimize eder. Adam ve L-BFGS ile yürütülen optimizasyonda burun noktaları daha yüksek ağırlık alır. Burun refinasyonu, diğer yüz bölgelerindeki uyumu korumayı amaçlar. Tarayıcı görünürlük, segmentasyon ve görüntü kalitesiyle ağırlıklandırılan fotoğraf örneklerinden 3072 × 3072 UV dokulu GLB üretir.

## Kullanım ve özellikler

1. Aynı kişinin ön, sağ çapraz ve sol çapraz fotoğraflarını JPG veya PNG olarak yükleyin. Nötr ifade ve yaklaşık 45° çapraz poz tercih edin.
2. **3D Model Oluştur** düğmesiyle rekonstrüksiyonu başlatın.
3. Simülasyon ekranında altı temel burun ayarını kullanın; modeli döndürün, yakınlaştırın ve standart görünümleri açın.
4. Öncesi ve sonrası modelleri yan yana veya perde görünümünde karşılaştırın.
5. Orijinal/düzenlenmiş GLB, değişiklik JSON'u ve desteklenen PNG/PDF pafta veya ZIP çıktılarını alın. Düzenlenmiş GLB ve tam ZIP için uygulanmış düzenleme gerekir.

Yerel FLAME simülasyonundaki altı kontrol −1 ile +1 arasında göreli, birimsiz değerler kullanır. Fiziksel mm/derece kalibrasyonu bulunmadığında gerçek fiziksel ölçü gösterilmez. Video yükleme arayüzü mevcut olsa da yerel rekonstrüksiyonda videonun model üretimine katkısı doğrulanmamıştır. Test görünümü gerçek rekonstrüksiyondan ayrıdır; demo taramasındaki slider'lar geometriyi değiştirmez.

## Modeller, teknolojiler ve lisanslar

| Bileşen | Kullanım | Lisans / kaynak |
| --- | --- | --- |
| FLAME 2023 Open | Parametrik yüz geometrisi | CC BY 4.0 (yarışma dokümanında belirtilen Open model); [model lisansı](https://flame.is.tue.mpg.de/modellicense.html) |
| MediaPipe Face Landmarker | Yüz noktaları ve poz | Apache 2.0 MediaPipe; model varlığı için [NOTICE](frontend/src/assets/mediapipe/NOTICE) |
| MediaPipe Selfie Multiclass | Yüz/ten segmentasyonu | Apache 2.0; [NOTICE](frontend/src/assets/mediapipe/NOTICE) |
| PyTorch, NumPy, SciPy | Optimizasyon ve hesaplama | BSD türü lisanslar |
| FastAPI, Uvicorn | Yerel API servisi | MIT, BSD-3-Clause |
| React, Three.js, React Three Fiber, Drei, Vite, Tailwind CSS, React Router | Arayüz ve 3D görüntüleme | MIT |
| TypeScript | Tip güvenliği | Apache 2.0 |
| jsPDF, JSZip | Dosya dışa aktarma | MIT; JSZip MIT veya GPL-3.0 |
| Lee Perry-Smith kafa taraması | Yalnızca test görünümü | CC BY 3.0; [atıf](frontend/public/demo-head/ATTRIBUTION.txt) |
| MakeHuman temel ağı / saç varlıkları | Önceki geometri ve deneysel saç seçenekleri | CC0; [saç atıfları](frontend/src/assets/hair/ATTRIBUTION.md) |

**Ticari kullanım notu:** Yarışma dokümanında hazır FLAME doku verisinin CC BY-NC-SA kapsamında olduğu belirtilmektedir. Bu akış hazır FLAME doku verisi yerine kullanıcı fotoğraflarından doku üretir. `experiments/` altındaki alternatif modeller nihai akışın zorunlu bağımlılıkları değildir; deneysel bileşenlerin ticari kullanım koşulları ayrıca doğrulanmalıdır. Üçüncü taraf lisansları ve atıfları korunmalıdır. Kütüphane lisans tablosu genel lisans bilgilerini özetler; tüm bağımlılık sürümlerinin lisans denetimi tamamlanmamıştır.

## Testler ve sonuçlar

Depo kökünde:

```bash
backend/.venv/bin/python -m unittest backend.test_flame -v
```

Frontend dizininde:

```bash
npm run typecheck
npm run build
```

Backend dokümantasyonunda bildirilen iki yerel fotoğraf testi:

| Test seti | Genel RMS (önce → sonra) | Burun RMS (önce → sonra) |
| --- | --- | --- |
| Set 1 | %4,91 → %2,98 | %6,48 → %3,02 |
| Set 2 | %3,83 → %2,53 | %4,54 → %2,57 |

Burun izdüşüm hatası sırasıyla yaklaşık %53,4 ve %43,4 azalmıştır. RMS değerleri görüntülerdeki dış göz köşeleri arasındaki mesafeye normalize edilmiştir. Bu sonuçlar fotoğraf noktalarına uyumu gösterir; bağımsız 3D tarama doğruluğu veya klinik başarı ölçümü değildir. Backend README ayrıca 10.102 üçgenli ve 3072 × 3072 dokulu GLB doğrulamasını bildirir.

## Veri güvenliği ve sınırlılıklar

Yerel akışta yüz fotoğrafları React oturum belleğinde kalır; backend'e landmark, başlangıç rotasyonu ve görüntü boyutu gönderilir. Yüz noktaları ve üretilen modeller de kişisel veri olarak korunmalıdır. Yarışma verileri halka açık repoya eklenmemeli, organizasyonun teslim kuralları dışında paylaşılmamalı ve etkinlik sonunda silinmelidir.

Görünmeyen kafa arkası ve boyun bölgeleri tahmin edilir; bu bölgelerde fotoğraftan örneklenen ten tonu kullanılır. Kesin mm kalibrasyonu, lens distorsiyonu, saç geometrisi ve bağımsız 3D referansla doğrulama mevcut kapsamın dışındadır. Gizli test üretim süresi ve kullanılan fiziksel donanım yarışma testi sırasında ayrıca kaydedilmelidir.

## Depo yapısı ve ayrıntılı dokümantasyon

- [`backend/`](backend/) — FastAPI, FLAME hazırlama, optimizasyon ve sentetik testler.
- [`frontend/`](frontend/) — Fotoğraf kontrolü, UV doku, 3D düzenleme, karşılaştırma ve dışa aktarma.
- [`experiments/`](experiments/) — Alternatif yöntemler (burun refinasyonu, silüet, Pixel3DMM, VGGT ve saç deneyleri).
- [Backend README](backend/README.md) — Teknik yöntem, kalite eşikleri ve sonuçlar.
- [Frontend README](frontend/README.md) — Rotalar, adaptörler, demo ve çıktı koşulları.

FLAME referansı: Li, Bolkart, Black, Li ve Romero, *Learning a Model of Facial Shape and Expression from 4D Scans*, SIGGRAPH Asia 2017. [DOI](https://doi.org/10.1145/3130800.3130813).
