# Bilinmeyen tespiti: başlangıç uygulaması

Bu kodlar ortak kararları beklemeden hazırlanmış altyapıdır. Gerçek Pavia
deneyleri, mekânsal ayrım veya nihai yöntem ayarları henüz belirlenmiş değildir.
Kaynak dosyalarında İngilizce açıklamalar bulunur. Ek bağımlılık gerektirmez.

## Çalıştırma

Proje kökünden, mevcut ortamla:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m examples.methods_example
```

Örnek, 103 özellikli **yapay** veride sekiz bilinen sınıfın her birinden 10
eğitim örneği kullanır. Doğrulama ve test ayrı üretilir. RF güveni, örnek merkez
uzaklığı, PCA, global Mahalanobis ve birleşik skor aynı RF tahminleriyle
değerlendirilir. Sonuçlar `data/processed/methods_demo/` altına yazılır ve Git
tarafından yok sayılır. Bu değerler Pavia başarısı değildir. Yapay örneğin
sınıf kimlikleri gerçek arazi kategorileriyle ilişkilendirilmemelidir.

## 1. PCA yeniden oluşturma hatası

```python
from src.methods import PCADetector

pca = PCADetector(n_components=0.95, standardize=True)
pca.fit(X_train_known, y_train_known)
pca_val = pca.score(X_val_known)
pca_test = pca.score(X_test)
```

Bilinen sınıfların tamamında tek PCA öğrenilir. Skor, yeniden oluşturulan
özelliklerle girdiler arasındaki **bant başına ortalama hata karesidir**.
`standardize=True` ise eğitim ortalaması ve standart sapmasıyla dönüştürülmüş
uzayda hesaplanır. False durumunda yalnızca merkezleme yapılır, hata ham
ölçümlerin birimindedir. Ölçekleme doğrulama/testte yeniden öğrenilmez.

`n_components` bir tam sayı veya `(0, 1)` arasında varyans oranı olabilir.
`n_components_` gerçek seçilen sayıyı verir. 0.95 yalnızca başlangıç
varsayılanıdır. Hata skoru için en az bir özellik yönünün dışarıda kalması
gerekir; bütün özellikleri tutan ayarlar hata verir. Çok benzer bilinmeyenlerin
de iyi yeniden oluşturulabileceği unutulmamalıdır.

## 2. Düzenlileştirilmiş Mahalanobis

```python
from src.methods import MahalanobisDetector

rx = MahalanobisDetector(mode='global', standardize=True, ridge=1e-6)
rx.fit(X_train_known, y_train_known)
rx_test = rx.score(X_test)
```

`global` tüm bilinen eğitim örneklerine tek dağılım uydurur (RX türü).
`classwise` her bilinen sınıfa ayrı dağılım uydurur ve **en küçük kare uzaklığı**
döndürür. Bunlar farklı tanımlardır; ortak kararda hangisinin kullanılacağı
seçilmeli ve raporlanmalıdır. İkisi de hazırdır; ikisini birden denemek zorunlu
değildir. Skor kare uzaklıktır, karekök alınmaz.

Kovaryans Ledoit-Wolf ile öğrenilir. Sayısal kararlılık için köşegene
`ridge * ortalama_varyans` eklenir. Uzaklık Cholesky çözümüyle hesaplanır.
Her kovaryans grubu için en az iki örnek ve sıfırdan farklı toplam varyans
gerekir. `classwise` seçeneği, yetersiz/sabit bir sınıfta açıklayıcı hata verir.

## 3. Hazır skorların birleşimi

```python
from src.methods import WeightedScoreCombiner

# Merkez skorlarını Sude'nin yöntemi verir; PCA skorları yukarıdan gelir.
combiner = WeightedScoreCombiner(centroid_weight=0.5, normalization='zscore')
combiner.fit(centroid_val, pca_val)  # yalnızca bilinen doğrulama pikselleri
combined_val = combiner.score(centroid_val, pca_val)
combined_test = combiner.score(centroid_test, pca_test)
```

Formül: `w * normalized_centroid + (1-w) * normalized_pca`.
`zscore`, referans ortalaması/std ile ölçekler; `none` ölçeklemeden birleştirir.
Sabit referans bileşeninde std yerine 1 kullanılır; `constant_components_`
bunu gösterir. Böyle bir durumda birleştirme ayarı deney öncesi gözden
geçirilmelidir. 0.5 ağırlık ve zscore nihai karar değildir.

Birleştirici iki adet **aynı piksel sırasındaki tek boyutlu skor dizisini**
alır; piksel özelliklerini veya sınıf tahminlerini almaz. Örnekteki merkez
hesabı yalnızca bağlantıyı göstermek içindir. Sude'nin merkez uygulaması
eklenince onun çıktıları kullanılacaktır; diğer dal değiştirilmemiştir.

Normalizasyon referansı burada bilinen doğrulamadır. Bu etiketlerin maliyeti
ayrı raporlanmalıdır. Referans seçimi ve normalizasyon kuralı ortak kararda
onaylanmalıdır. Bilinmeyen/test skorlarıyla normalizasyon veya ağırlık seçilmez.

## 4. Değerlendirmeye bağlama ve veri kuralları

```python
from src.evaluation import calibrate_threshold, evaluate_open_set

calibration = calibrate_threshold(combined_val, y_val_known, known_classes)
metrics = evaluate_open_set(
    y_test, rf_predictions, combined_test,
    known_classes, unknown_classes, calibration['threshold'],
)
```

- `X`: `(örnek_sayısı, bant_sayısı)`, `y`: aynı sırada pozitif tam sayı etiketleri.
- Fit'e sadece o bütçenin bilinen eğitim örnekleri verilir; 0 etiketleri reddedilir.
- Dedektörler hangi pozitif etiketin saklı olduğunu kendileri bilemez: bilinmeyen
  sınıfları ayırmak veri bölme kodunun sorumluluğudur.
- Sınıf adları, gerçek bant sayısı, saklanacak sınıflar, bütçeler ve tohumlar
  yöntemlere sabitlenmemiştir. NaN, sonsuz değer ve farklı bant sayısı reddedilir.
- Her yöntemde yüksek skor daha bilinmeyendir. Zscore sonrası negatif puan
  normaldir; yine büyük değer daha bilinmeyen anlamına gelir.
- Model/ölçekleme öğrenildikten sonra `score` hiçbir ayarı yeniden öğrenmez.
- Aynı senaryo/bütçe/tohumdaki yöntemler aynı RF tahminlerini kullanır.
- Eşik bilinen doğrulamada seçilir; testte değiştirilmez. Reddedilen bilinenler
  macro-F1 hesabında hatadır. Doğrulama ve test yanlış reddetme oranları ayrıdır.

## Uygulama kaynakları

Ortamda sabitlenen scikit-learn 1.6.1 API'si kullanılmıştır:

- [PCA](https://scikit-learn.org/1.6/modules/generated/sklearn.decomposition.PCA.html)
- [LedoitWolf](https://scikit-learn.org/1.6/modules/generated/sklearn.covariance.LedoitWolf.html)
- [StandardScaler](https://scikit-learn.org/1.6/modules/generated/sklearn.preprocessing.StandardScaler.html)
