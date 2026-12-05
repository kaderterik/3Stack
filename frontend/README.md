# AI-Powered 3D Rhinoplasty Simulation Platform

Fotoğraf yükleme, model oluşturma, burun simülasyonu ve önce/sonra karşılaştırması için dört ekranlı bir frontend. Uygulama, hasta görsellerini React oturum belleğinde tutar. Tarayıcı yenilendiğinde yeni oturum başlar.

## Kurulum

Node.js 20.19+ veya 22.12+ kullanın. Depo kökünden başlayın.

```sh
cd frontend
npm ci
npm run dev
```

Terminalde bildirilen Vite adresini açın. Üretim derlemesi için `npm run build`, derlemeyi yerelde açmak için `npm run preview` çalıştırın. TypeScript kontrolünü tek başına `npm run typecheck` ile çalıştırabilirsiniz.

## Teknolojiler ve dizinler

React, TypeScript, Vite, Tailwind CSS, React Router, Lucide, Three.js, React Three Fiber ve Drei kullanılır. GLB dönüştürme Three.js GLTFExporter, PNG pafta Canvas, PDF jsPDF ve ZIP JSZip kullanır. Dışa aktarma modülleri gerektiğinde yüklenir.

| Dizin | İçerik |
| --- | --- |
| `src/pages` | Dört ekran ve rota girişleri |
| `src/components` | Ortak navigasyon, ekran bileşenleri ve 3D görüntüleyiciler |
| `src/context` | Fotoğraflar, hasta oturumu, düzenleme geçmişi ve karşılaştırma verisi |
| `src/hooks` | Yükleme, rekonstrüksiyon, simülasyon, kamera ve dışa aktarma akışları |
| `src/services`, `src/types` | Yapılandırılabilir HTTP adaptörleri ve veri sözleşmeleri |
| `src/adapters`, `src/utils` | Kalibre morph eşlemesi, sahne hazırlama ve dosya üretimi |
| `public/demo-head` | Lisanslı test taraması, önizlemeler ve atıf |
| `artifacts` | Masaüstü ekran görüntüleri |

## Rotalar

| Adres | Ekran |
| --- | --- |
| `/` | Fotoğraf Yükleme ve Ön Kontrol |
| `/reconstruction` | 3D Model Oluşturma |
| `/simulation` | Burun Simülasyonu |
| `/comparison` | Karşılaştırma ve Dışa Aktarma |

Geçerli fotoğraflar, hazır model ve kaydedilmiş karşılaştırma verisi ilgili geçişleri açar. Önceki adımlara üst çubuktan, karşılaştırmadan stüdyoya **Düzenlemeye Dön** düğmesinden gidilebilir. Bu geçişte düzenleme geçmişi ve hazır düzenlenmiş model korunur.

## Fotoğraftan yerel 3D yüz modeli

Normal yükleme ekranında aynı kişinin önden ve sağ-sol çaprazdan çekilmiş üç JPG veya PNG fotoğrafını seçin. Nötr ifadeyi koruyun ve yüzü kadraja sığdırın. Baş çapraz karelerde yaklaşık 45° dönmüş olmalı. **3D Model Oluştur** düğmesi MediaPipe Face Landmarker ile yüz noktalarını tespit eder ve bir GLB üretir. Sonuç, rekonstrüksiyon ve simülasyon ekranlarında aynı oturum boyunca görüntülenebilir.

**FLAME 2023 Open** modunda FastAPI ve PyTorch üç açıdan ortak FLAME geometrisini, çekime özel ifade ve perspektif kameraları uydurur. Fotoğraflar tarayıcıda kalır. İstemci, kamera ve geometri sonuçlarını kullanarak 3072 px UV dokulu GLB üretir. Görünmeyen bölgeler FLAME geometrisi ve örneklenen cilt tonuyla tamamlanır. [FLAME kurulumu, pipeline incelemesi ve testler](../backend/README.md)

**Temel 360°** modu tarayıcıda çalışır. CC0 lisanslı MakeHuman temel ağından türetilen kapalı ense, kulak, boyun ve üst omuz geometrisini 468 noktalı yüze uydurur.

## Ortam değişkeni ve test görünümü

`VITE_RECONSTRUCTION_DEMO` için örnek ayar `.env.example` dosyasındadır. Vite geliştirme modunda değişken verilmediğinde test görünümü kullanılabilir. Üretim görünümünde test erişimini açmak için derlemeden önce `VITE_RECONSTRUCTION_DEMO=true` ayarlayın. `false` iki ortamda da erişimi kapatır. Bir rotayı `?demo=1` ile açarak örnek ekranı görebilirsiniz.

Test görünümünde Lee Perry-Smith’in CC BY 3.0 lisanslı 3D kafa taraması kullanılır. Karşılaştırmanın iki tarafında aynı tarama bulunur ve test slider’ları model geometrisini değiştirmez. Atıf dosyası `public/demo-head/ATTRIBUTION.txt` içindedir.

## FastAPI entegrasyonu

Uygulama girişindeki `App` bileşeni `reconstructionService`, `simulationService` ve `comparisonService` adaptörlerini kabul eder. `reconstructionService` verildiğinde fotoğraf ve isteğe bağlı profil/video girdileri bu adaptöre teslim edilir. URL oluşturucuları ve yanıt dönüştürücüleri `src/services` altındaki fabrika işlevlerine verin. Backend sözleşmesi adaptör içinde tanımlanır.

- **Rekonstrüksiyon** istek göndermeyi, iş durumunu sorgulamayı ve hazır glTF/GLB modelini içerir. Hazır modelin `simulation` alanına kimlik, koordinat sistemi ve mevcut kalibrasyonu ekleyin.
- **Simülasyon** başlangıç ayarlarını, tamamlanan işlemin parametrelerini ve ayrı bir sürümlü GLB/glTF URL'sini taşıyabilir. Morph hedefleri için parametre ve ağırlık farkı örnekleri verilir. Sıfır parametre, sıfır ağırlık farkına eşlenir.
- **Karşılaştırma** hizalama, fark ve ölçüm verilerini model sürümüne bağlı olarak ister. Uzaktan üretilen düzenlemede hizalama, düzenlenmiş sahneden orijinal sahneye doğrulanmış bir dönüşüm veya doğrulanmış özdeşlik ile belirtilir. Fark değerleri, düzenlenmiş modelde adı kesin eşleşen mesh’in vertex sırasındadır. Ölçüm noktaları orijinal sahne koordinatındadır. Fiziksel birimler için orijinal modelin doğrulanmış `millimetersPerUnit` değeri gerekir.

## Tamamlanan işlevler ve kapsam

- Fotoğraf ve video yükleme, yerel doğrulama, oturum yönetimi ve gerçek 3D sahneler.
- Kamerayla gezinme, altı standart açı, kalibre edilmiş düzenlemeler ve geri alma.
- Tek kamerayla yan yana, perde ve saydam karşılaştırma. Doğrulanmış veriler geldiğinde işaretli fark haritası ve ölçüm çizgileri.
- Orijinal ve uygulanmış düzenleme için GLB, parametreler için JSON, 12 gerçek render içeren PNG ve A3 PDF pafta, beş dosyalı ZIP. Pafta ayrı bir WebGL sahnesinde çizilir ve ekrandaki kamera yerinde kalır.

Klinik ölçü kalibrasyonu, doğrulanmış hizalama ve anatomik deformasyon backend verisine bağlıdır. Düzenlenmiş GLB ve tam ZIP, uygulanmış bir düzenleme olduğunda açılır. 3D görüntüleme ve pafta WebGL 2 gerektirir. Uzak GLB/glTF kaynaklarının tarayıcıdan erişilebilir olması ve gerekiyorsa model sunucusunun CORS izni vermesi gerekir.
