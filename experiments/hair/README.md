# Saç rekonstrüksiyonu deneyi

Deney, uygulamanın normal rekonstrüksiyon yolundan bağımsızdır. Vite geliştirme sunucusu ve mevcut yerel FLAME servisi açıkken `/tools/hair-lab.html` adresinden açılır. Ön, sağ çapraz ve sol çapraz fotoğrafları seçin. Önizlemede dört açı, **Saçı göster** seçeneği ve ayrı saç mesh’i içeren GLB indirmesi bulunur. İnceleme eşiğini geçmeyen çıktılar da deney sayfasında karşılaştırılabilir.

## Yöntem

- Mevcut MediaPipe Selfie Multiclass maskelerinden tepeye bağlı bileşen seçilir. Renk, maske içinde kalan yüksek güvenli bölgelerden medyanla hesaplanır. Uzunluk, çeneye göre görünür maskenin alt sınırından ve yüz yüksekliğinden türetilir. Piksel alanı iki yana ayrılır. Saç çizgisi, alın sınırında 21 noktaya kadar örneklenir. Saç ayrımı bir saç çizgisi göstergesidir. Ön görünümde yeterli tepe belirginliği yoksa yön belirsiz kalır.
- FLAME üst kafa noktalarından her fotoğraf için rijit kamera dönüşümü geri kazanılır. Saç hacmi fotoğraf silüetleriyle ve projekte FLAME derinliğiyle sınırlandırılır. Bağımsız bir elipsoid scalp kapağı ve FLAME üst kafasını takip eden dar kök katmanı kullanılır. Kısa saçta yalnız kapak, orta ve uzun saçta buna eklenen düşen hacim kullanılır. Ense, arka saç ve kadraj dışında kalan uçlar parametrik tahmindir.
- Kafa, kulak, yüz ve boyun çevresinde FLAME üçgenlerine olan mesafe kullanılır. Yüz merkezi için ayrıca geometrik dışlama bölgesi vardır. Saç malzemesinde örneklenen renk, prosedürel normal map ve yüksek roughness kullanılır. Hair card yöntemi burada uygulanmadı. Uçlarda daha ince görünüm sağlayabilir ancak tekil tutam yönleri ve arka saç için bu üç fotoğraftan ek kanıt çıkarmak gerekir.
- Saç, GLB’de `AvatarHair` adlı ayrı bir mesh’tir ve burun morph hedefleri içermez. Baş mesh’i mevcut UV üretimini kullanır. Saç gizleme işlemi yalnız bu mesh’in görünürlüğünü değiştirir.

## Sonuçların anlamı

İnceleme eşiği ortalama maskeler arası IoU için %66, her görünüm için %53 ve taranan FLAME kesişme çifti için sıfırdır. Bu deneysel eşikler 3D anatomik doğrulama ölçütü değildir. Silüet karşılaştırması modeli kurarken kullanılan açılarda yapılır. Ek bir arka fotoğraf veya 3D referans yoktur. Mesh üçgen testi düzlemsel çakışmaları veya animasyon sırasında oluşabilecek tüm durumları kapsamaz. Fotoğraflar tarayıcıda kalır. Yalnız mevcut 2B landmark ve kamera girdileri yerel FLAME servisine gider.
