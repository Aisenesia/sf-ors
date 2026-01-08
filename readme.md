# 🖼️ Görüntü Sınıflandırma - Image Processing

**Deep Learning kullanmadan**, geleneksel görüntü işleme yöntemleriyle görüntü sınıflandırma projesi.

## 📌 Proje Hakkında

Bu proje, Image Processing dersi kapsamında hazırlanmış bir görüntü sınıflandırma sistemidir. Derin öğrenme (CNN, Neural Network vb.) yerine klasik görüntü işleme teknikleri kullanılarak özellik çıkarımı yapılır ve bu özellikler üzerinden sınıflandırma gerçekleştirilir.

## 🔧 Kullanılan Yöntemler

### Özellik Çıkarma (Feature Extraction)

| Yöntem | Açıklama | Kullanım Alanı |
|--------|----------|----------------|
| **HOG** (Histogram of Oriented Gradients) | Kenar ve gradient yönelimlerini hesaplar | Nesne şekli tanıma |
| **Color Histograms** | BGR ve HSV renk uzaylarında histogram | Renk dağılımı analizi |
| **LBP** (Local Binary Patterns) | Piksellerin komşularıyla karşılaştırması | Doku (texture) analizi |
| **Hu Moments** | 7 adet şekil momenti | Ölçek/dönme bağımsız şekil |
| **Edge Features** | Canny ve Sobel kenar dedeksiyonu | Kenar yoğunluğu ve yönü |

### Sınıflandırıcı (Classifier)

| Sınıflandırıcı | Açıklama |
|---------------|----------|
| **KNN** | K-En Yakın Komşu (k=5, weighted distance) |

## 📁 Proje Yapısı

```
image-project/
│
├── data/                    # Veri seti klasörü
│   ├── kedi/               # Sınıf 1
│   │   ├── kedi1.jpg
│   │   └── kedi2.jpg
│   ├── araba/              # Sınıf 2
│   │   └── araba1.jpg
│   └── el/                 # Sınıf 3
│       └── el1.jpg
│
├── feature_extractor.py    # Özellik çıkarma modülü
├── classifier.py           # Sınıflandırma modülü
├── main.py                 # Ana uygulama
├── requirements.txt        # Bağımlılıklar
└── README.md              # Bu dosya
```

## 🚀 Kurulum

### 1. Gereksinimleri Yükleyin

```bash
pip install -r requirements.txt
```

### 2. Veri Setini Hazırlayın

`data/` klasörü içinde her sınıf için ayrı bir klasör oluşturun:

```
data/
├── kedi/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── ...
├── araba/
│   ├── img1.jpg
│   └── ...
└── el/
    ├── img1.jpg
    └── ...
```

**Not:** Her sınıfta en az 10-20 görüntü olması önerilir.

## 💻 Kullanım

### Model Eğitimi

```bash
# Varsayılan (SVM) ile eğitim
python main.py train --data data/

# Belirli sınıflandırıcı ile
python main.py train --data data/ --classifier knn

# Tüm sınıflandırıcıları karşılaştır
python main.py train --data data/ --compare

# Özel görüntü boyutu ile
python main.py train --data data/ --size 64
```

### Tahmin Yapma

```bash
# Tek görüntü tahmini
python main.py predict --image test.jpg

# Görüntüyü göstererek
python main.py predict --image test.jpg --show

# Farklı model ile
python main.py predict --image test.jpg --model model_knn.pkl
```

### Toplu Tahmin

```bash
python main.py batch --folder test_images/
```

### İnteraktif Demo

```bash
python main.py demo
```

### Özellik Görselleştirme

```bash
python main.py visualize --image test.jpg

# Dosyaya kaydet
python main.py visualize --image test.jpg --output features.png
```

### Proje Bilgisi

```bash
python main.py info
```

## 📊 Çıktı Örneği

```
==================================================
TEST SONUÇLARI
==================================================

Doğruluk (Accuracy): 87.50%

Sınıflandırma Raporu:
--------------------------------------------------
              precision    recall  f1-score   support

        kedi       0.90      0.85      0.87        20
       araba       0.85      0.90      0.87        20
          el       0.88      0.88      0.88        20

    accuracy                           0.88        60
   macro avg       0.88      0.88      0.88        60

==================================================
CROSS-VALIDATION (5-Fold)
==================================================
Skorlar: [0.85 0.88 0.87 0.89 0.86]
Ortalama: 87.00% (+/- 3.12%)
```

## 📖 Yöntemlerin Açıklamaları

### 1. HOG (Histogram of Oriented Gradients)

HOG, görüntüdeki yerel gradient (türev) yönelimlerinin dağılımını hesaplar:

1. Görüntü hücrelere (8x8 piksel) bölünür
2. Her hücre için gradient magnitude ve direction hesaplanır
3. 9 yönelim kutusuna (0°-180°) histogram oluşturulur
4. Bloklar halinde normalize edilir

**Avantaj:** Nesne şeklini iyi yakalar, aydınlatma değişimlerine dayanıklı.

### 2. Color Histogram

Her renk kanalı için piksel değerlerinin dağılımını hesaplar:

- **BGR:** Blue, Green, Red kanalları (0-255)
- **HSV:** Hue, Saturation, Value (daha robust)

**Avantaj:** Renk bazlı sınıflandırma için çok etkili.

### 3. LBP (Local Binary Pattern)

Her piksel için:
1. Merkez pikselin komşuları (8 veya daha fazla) alınır
2. Her komşu, merkez ile karşılaştırılır (büyükse 1, değilse 0)
3. Binary sayı elde edilir (örn: 11010010)
4. Tüm görüntü için histogram oluşturulur

**Avantaj:** Doku tanıma, yüz tanıma için çok etkili.

### 4. Hu Moments

Görüntünün momentleri üzerinden hesaplanan 7 değişmez özellik:

- **Translation invariant:** Ötelemeye karşı bağımsız
- **Scale invariant:** Ölçeğe karşı bağımsız  
- **Rotation invariant:** Dönmeye karşı bağımsız

**Avantaj:** Şekil tanıma için ideal.

### 5. Edge Detection

- **Canny:** İki eşikli kenar dedeksiyonu
- **Sobel:** X ve Y yönünde gradient hesaplama

Çıkarılan özellikler:
- Kenar yoğunluğu (edge density)
- Gradient magnitude histogramı
- Gradient direction histogramı

## 🎯 İpuçları

1. **Veri Seti:**
   - Her sınıfta eşit sayıda görüntü olmasına dikkat edin
   - En az 20-30 görüntü/sınıf ile başlayın
   - Çeşitli açı ve aydınlatma koşullarında görüntüler ekleyin

2. **Model Seçimi:**
   - Küçük veri setlerinde KNN iyi çalışır
   - Büyük veri setlerinde SVM tercih edin

3. **Görüntü Boyutu:**
   - Varsayılan 128x128 çoğu durum için yeterli
   - Daha detaylı özellikler için 256x256 deneyin
   - Hız öncelikliyse 64x64 kullanın

## 📚 Referanslar

- Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection.
- Ojala, T., Pietikainen, M., & Maenpaa, T. (2002). Multiresolution gray-scale and rotation invariant texture classification with local binary patterns.
- Hu, M. K. (1962). Visual pattern recognition by moment invariants.

## 📝 Lisans

Bu proje eğitim amaçlı hazırlanmıştır.

---

**Image Processing Dersi Projesi** | 2026

