# 3Stack FLAME rekonstrüksiyonu

## Pipeline incelemesi

| Kontrol | Önceki davranış | Uygulanan değişiklik |
| --- | --- | --- |
| MediaPipe → FLAME | Tarayıcıdaki optimizasyon MediaPipe noktalarını 64 ortak kimlik bileşeninin hesabında kullanıyordu. FastAPI adaptörü isteğe bağlıydı ve bu akışta çalışan bir backend yoktu. | MediaPipe her fotoğraf için 468 adet 2B nokta ve başlangıç kamera rotasyonu çıkarır. FastAPI bu gözlemleri ortak PyTorch optimizasyonuna verir. |
| Landmark eşlemesi | Resmi 105 noktalı üçgen ve barycentrik ağırlık eşlemesi vardı. Harekete duyarlı çene konturuna ek ampirik bağlantılar uygulanıyordu. | Resmi eşleme doğrulanır ve aynen kullanılır. Ek 13 çene noktası önden kullanılır. Çapraz açılarda yalnızca orta çene düşük ağırlıkla kalır. |
| Koordinatlar ve kamera | Her açı için zayıf perspektif dönüşümü kullanılıyordu. Yakın çekimde burun ve yüz düzlemi arasındaki perspektif farkı bu modelle temsil edilemiyordu. | FLAME eksenleri korunur. Kamera gözlemleri iki eksende görüntü genişliğiyle normalize edilir. Her kare için rotasyon, düzlem içi öteleme, derinlik ve odak birlikte optimize edilir. |
| Kişiselleştirme ve açılar | Üç açı ortak şekle katkı veriyordu. İfade nötr tutulduğu için çekimler arasındaki mimik farkları kimlik geometrisine yansıyabiliyordu. | Üç görüntü ortak 100 şekil katsayısını uydurur. Her görüntü için 40 ayrı ifade katsayısı hesaplanır. GLB ortak nötr şekli, doku üretimi ise her çekime uydurulan geometriyi kullanır. |
| Burun | Noktalar genel uyuma katkı veriyordu. Profil benzerliğine özgü bir hata raporlanmıyordu. | Burun köprüsü, sırtı, ucu ve kanatları için eşleşen noktaların kayıp ağırlığı artırıldı. Burun hatası ayrıca hesaplanır ve GLB metaverisine yazılır. |
| UV gerilmesi | Eski silindirik UV yaklaşımı profil ve ön yüz üçgenlerini çakıştırabiliyordu. İnceleme başlangıcındaki sürüm bütün başta tepe noktası renkleri kullanıyordu. | Açık ağız ve boyun kenarları tamamlanan FLAME ağındaki her üçgen için 3072 px atlasta ayrı, dolgulu UV alanı ayrılır. Çekime özel ifadeyle oluşan geometri ve perspektif kamera üzerinden örnek alınır. Küçük yerel hizalama farkları 105 projeksiyon noktasına göre örnekleme sırasında düzeltilir. |
| Görünürlük ve birleştirme | Eski projeksiyon derinliği seyrek örnekliyordu. Benzer güvenle birleştirilen kamera örnekleri kaş ve göz detaylarını çiftleyebiliyordu. | Her fotoğrafta üçgenlerle taranan derinlik tamponu kendi kendini örten bölgeleri eler. Kamera yönü ve yüz maskesi her örneği ağırlıklandırır. Ton farkı dengelenir ve önden kare göz çevresinde öncelik alır. Göz renkleri önden kareden örneklenip ayrı FLAME göz kürelerinde kullanılır. |

Kayıp fonksiyonu aykırı noktalara dayanıklı pseudo-Huber reprojection kaybını ve şekil, ifade ile kamera parametreleri için L2 öncüllerini birleştirir. Optimizasyon kameraları ortalama kafa üzerinde başlatır, ardından Adam ve L-BFGS ile ortak şekli ve çekime özel parametreleri çözer. Formdaki önden ve iki karşılıklı çapraz açı şartı backend’de de kontrol edilir.

Fotoğraflar tarayıcıda kalır. İstemci yalnızca landmark, başlangıç rotasyonu ve görüntü boyutlarını `POST /api/reconstruction/flame/fit` adresine iletir. Servis, nötr FLAME geometrisi, çekime özel derinlikli projeksiyonlar ve hata ölçülerini döndürür. Tarayıcı mevcut GLB üreticisini ve stüdyo geçişini kullanır.

## Yerelde çalıştırma

Depo kökünde Python 3.11 veya daha yeni bir sürümle sanal ortamı ve model paketini hazırlayın. [FLAME resmi indirilenler](https://flame.is.tue.mpg.de/download.php) sayfasından **FLAME 2023 Open** ve **MediaPipe Landmark Embedding** arşivlerini alıp açın.

```sh
python3 -m venv backend/.venv
backend/.venv/bin/python -m pip install -r backend/requirements.txt
backend/.venv/bin/python -m backend.prepare_model /path/to/flame2023_Open.pkl /path/to/mediapipe_landmark_embedding.npz
backend/.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8788
```

Diğer terminalde `cd frontend` ile geçip `npm ci` ve `npm run dev` çalıştırın. Vite istekleri aynı origin üzerinden yerelde 8788 portuna iletir. Farklı bir backend adresi için Vite başlatılırken `FLAME_API_TARGET` ayarlanabilir. Model paketi için varsayılan konum `backend/models/flame-2023-open.npz` olup `FLAME_MODEL_PATH` ile ayarlanabilir. `frontend` altında `npm run build` çalıştırdıktan sonra FastAPI başlatılırsa derlenen site de doğrudan 8788 portunda açılır.

## Doğrulama

```sh
backend/.venv/bin/python -m unittest backend.test_flame -v
```

Sentetik test, bilinenden hareketle üç perspektif kamera ve ayrı ifadeler üretir. Ortak kimlik uydurmasının kamera hizalamasından sonraki toplam hatayı azaltmasını, burun hatasının düşmesini ve her iki çapraz fotoğrafın aynı tarafta olduğu girdinin reddedilmesini kontrol eder.

Gerçek fotoğraflarla testte RMS, her karede MediaPipe dış göz köşeleri arasındaki 2B mesafeye oranlandı. Başlangıç karşılaştırması, ortalama kafa üzerinde yalnızca kamera hizalandıktan sonraki hatadır. Sonuçlar görüntülerdeki noktalara uyumu ölçer.

| Yerel test | Genel reprojection RMS | Burun reprojection RMS |
| --- | ---: | ---: |
| 20.40.00 fotoğraf seti | %4,91 → %2,98 | %6,48 → %3,02 |
| 20.40.05 fotoğraf seti | %3,83 → %2,53 | %4,54 → %2,57 |

Chromium’da iki set yükleme ekranından GLB ve burun simülasyonu ekranına kadar çalıştırıldı. GLB’de 3072 × 3072 doku, çakışan UV alanı ve açık kenar olmadan 10.102 üçgen ve FLAME optimizasyon metaverileri doğrulandı. Ön, profil ve arka görünümler açıldı. Oluşturma akışı sırasında API’ye gönderilen gövdede landmark, rotasyon ve boyut bilgileri doğrulandı. Temel 360° akışı ayrıca test edildi.

## Burun refinasyonu ve kabul eşikleri

Ortak fitting aşamasındaki başlangıç burun ağırlığı 2,6. Ardından kameralar ve ifadeler sabitken yalnızca ortak kimlik katsayıları üzerinde burun refinasyonu çalışır. Refinasyonun ek burun ağırlığı 10. Bu değer 2,6 ile 20 arasında denenen dokuz aday içinde iki fotoğraf setinden daha zor olanın 13 noktalı burun RMS’ini en düşük değere indirdi. Yüzün diğer noktalarındaki 3B kayma cezalandırılır. Refinasyon adımı, burun hatası düşerken burun dışı RMS artışı görünüm başına 0,15 yüzde puanın ve görünümlerin ortalamasında 0,075 yüzde puanın altında kalıyorsa alınır.

FLAME üçgenleriyle derinlik karşılaştırması, kendi kendine örtülen burun noktalarını eler. Kadraj dışındaki landmark’lar optimizasyona girmez. Kalan burun noktalarının toplam ağırlığı her karede eşittir. Her karede en az yedi burun noktası ve en az dört merkez hat noktası gerekir. API, toplam ve görünüm başına hata ile burun köprüsü, sırtı, ucu ve kanatları için ayrı RMS ölçüleri döndürür.

| Ortam değişkeni | Varsayılan | Denetim |
| --- | ---: | --- |
| `FLAME_MAX_RMS` | `0.085` | Üç görünümün genel ağırlıklı RMS’i |
| `FLAME_MAX_NOSE_RMS` | `0.060` | Üç görünümde geçerli burun noktalarının RMS’i |
| `FLAME_MAX_VIEW_RMS` | `0.115` | Her görünümün genel ağırlıklı RMS’i |
| `FLAME_MAX_VIEW_NOSE_RMS` | `0.085` | Her görünümün geçerli burun noktalarının RMS’i |

Eşikler, göz dış köşeleri arasındaki 2B mesafeye oran olarak verilir. Bunlar iki gerçek set ve sentetik bozulmalarla sınanmış başlangıç ayarlarıdır. Kabul edilen iki sette en yüksek genel RMS %2,82, görünüm başına RMS %3,48, burun RMS %2,21 ve görünüm başına burun RMS %3,38 oldu. Sol çapraz burun noktaları bozulan bir tarayıcı testinde genel RMS %4,06 iken o çekimde burun RMS %10,33 oldu ve servis 422 döndürdü. Önceki fitter’ın %30,82 burun RMS ile kabul ettiği sentetik vaka, eski %23 genel eşik verilse bile burun denetimlerinde reddedilir.

Geriye dönük karşılaştırma için `metrics.optimized` önceki ölçüm tanımlarını korur. Kabul kararı `metrics.quality` alanındaki maske uygulanmış ölçüleri kullanır. API, reddedilen isteklerde kullanıcıya gösterilecek açıklamayı ve varsa kalite ölçülerini hata yanıtında verir.

## Çıktının kapsamı

Burun ve yüz benzerliği için bağımsız 3B tarama referansı bulunmadığından sayısal ölçüm fotoğraftaki nokta uyumunu gösterir. FLAME modeli, üç görüntüde görünmeyen kafa arkası ve boyun geometrisini tahmin eder. Bu bölgelerde doku, fotoğraftan elde edilen cilt tonuyla tamamlanır. Fitting, merkezlenmiş pinhole kamera kullanır. Lens distorsiyonu, kesin milimetre kalibrasyonu, saç ve bağımsız FLAME çene eklemi optimizasyonu bu kapsamın dışındadır. Klinik burun deformasyonunu etkinleştiren kalibrasyon ve morflar mevcut simülasyon servisinin sözleşmesine bağlıdır.

FLAME 2023 Open, Max Planck Institute for Intelligent Systems tarafından yayımlanmıştır. Li, Bolkart, Black, Li ve Romero, *Learning a Model of Facial Shape and Expression from 4D Scans*, SIGGRAPH Asia 2017. [Yayın](https://doi.org/10.1145/3130800.3130813) · [Model lisansı](https://flame.is.tue.mpg.de/modellicense.html)
