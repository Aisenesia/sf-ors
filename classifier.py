"""
Image Classifier Module
=======================
Geleneksel makine öğrenmesi sınıflandırıcıları kullanarak
görüntü sınıflandırma.

Desteklenen Sınıflandırıcılar:
- SVM (Support Vector Machine)
- KNN (K-Nearest Neighbors)
- Random Forest
"""

import os
import numpy as np
import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import cv2

from feature_extractor import FeatureExtractor


class ImageClassifier:
    """
    Görüntü sınıflandırıcı sınıfı.
    
    Feature extraction + Klasik ML sınıflandırıcı kombinasyonu.
    """
    
    def __init__(self, classifier_type='knn', image_size=(128, 128)):
        """
        Args:
            classifier_type: 'svm', 'knn' veya 'random_forest'
            image_size: Görüntü boyutu (width, height)
        """
        self.classifier_type = classifier_type
        self.image_size = image_size
        
        # Feature extractor
        self.feature_extractor = FeatureExtractor(image_size=image_size)
        
        # Sınıflandırıcı seç
        self.classifier = self._create_classifier(classifier_type)
        
        # Normalizasyon ve label encoding
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
        # Sınıf isimleri
        self.class_names = None
        self.is_trained = False
        
    def _create_classifier(self, classifier_type):
        """
        Sınıflandırıcı oluştur.
        
        Args:
            classifier_type: Sınıflandırıcı tipi
            
        Returns:
            sklearn sınıflandırıcı nesnesi
        """
        if classifier_type == 'knn':
            # KNN - basit ama etkili
            return KNeighborsClassifier(
                n_neighbors=5,
                weights='distance',
                metric='euclidean'
            )
        else:
            raise ValueError(f"Bilinmeyen sınıflandırıcı: {classifier_type}. Desteklenen: 'knn'")
    
    def load_dataset(self, data_dir):
        """
        Veri setini yükle.
        
        Klasör yapısı:
        data_dir/
            class1/
                image1.jpg
                image2.jpg
            class2/
                image1.jpg
                ...
        
        Args:
            data_dir: Veri seti ana dizini
            
        Returns:
            features: Özellik matrisi (N x D)
            labels: Etiket listesi
            class_names: Sınıf isimleri
        """
        features = []
        labels = []
        class_names = []
        
        print(f"\n{'='*50}")
        print("VERİ SETİ YÜKLENİYOR")
        print(f"{'='*50}")
        print(f"Dizin: {data_dir}\n")
        
        # Her sınıf klasörü için
        for class_name in sorted(os.listdir(data_dir)):
            class_path = os.path.join(data_dir, class_name)
            
            # Sadece klasörleri işle
            if not os.path.isdir(class_path):
                continue
                
            class_names.append(class_name)
            class_count = 0
            
            # Her görüntü için
            for image_name in os.listdir(class_path):
                image_path = os.path.join(class_path, image_name)
                
                # Sadece görüntü dosyalarını işle
                if not image_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                    continue
                
                try:
                    # Özellik çıkar
                    feature_vector = self.feature_extractor.extract_all_features(image_path)
                    features.append(feature_vector)
                    labels.append(class_name)
                    class_count += 1
                except Exception as e:
                    print(f"  [HATA] {image_name}: {e}")
            
            print(f"  [{class_name}]: {class_count} görüntü yüklendi")
        
        print(f"\nToplam: {len(features)} görüntü, {len(class_names)} sınıf")
        print(f"Özellik boyutu: {len(features[0]) if features else 0}")
        
        self.class_names = class_names
        
        return np.array(features), np.array(labels), class_names
    
    def train(self, data_dir, test_size=0.2):
        """
        Modeli eğit.
        
        Args:
            data_dir: Veri seti dizini
            test_size: Test verisi oranı (0-1 arası)
            
        Returns:
            dict: Eğitim sonuçları
        """
        # Veri setini yükle
        X, y, class_names = self.load_dataset(data_dir)
        
        if len(X) == 0:
            raise ValueError("Veri seti boş! Lütfen data klasörüne görüntüler ekleyin.")
        
        # Etiketleri encode et
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, 
            test_size=test_size, 
            random_state=42,
            stratify=y_encoded
        )
        
        print(f"\n{'='*50}")
        print("MODEL EĞİTİMİ")
        print(f"{'='*50}")
        print(f"Sınıflandırıcı: {self.classifier_type.upper()}")
        print(f"Eğitim seti: {len(X_train)} görüntü")
        print(f"Test seti: {len(X_test)} görüntü")
        
        # Özellikleri normalize et
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Modeli eğit
        print("\nEğitim başlıyor...")
        self.classifier.fit(X_train_scaled, y_train)
        self.is_trained = True
        
        # Test seti üzerinde değerlendir
        y_pred = self.classifier.predict(X_test_scaled)
        
        # Sonuçları hesapla
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n{'='*50}")
        print("TEST SONUÇLARI")
        print(f"{'='*50}")
        print(f"\nDoğruluk (Accuracy): {accuracy:.2%}")
        
        # Sınıf bazında rapor
        print("\nSınıflandırma Raporu:")
        print("-" * 50)
        report = classification_report(
            y_test, y_pred, 
            target_names=class_names,
            output_dict=True
        )
        print(classification_report(y_test, y_pred, target_names=class_names))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print("Karışıklık Matrisi (Confusion Matrix):")
        print("-" * 50)
        
        # Header
        header = "          " + "".join([f"{name[:8]:>10}" for name in class_names])
        print(header)
        
        for i, row in enumerate(cm):
            row_str = f"{class_names[i][:8]:>10}" + "".join([f"{val:>10}" for val in row])
            print(row_str)
        
        # Cross-validation
        print(f"\n{'='*50}")
        print("CROSS-VALIDATION (5-Fold)")
        print(f"{'='*50}")
        
        X_scaled = self.scaler.fit_transform(X)
        cv_scores = cross_val_score(self.classifier, X_scaled, y_encoded, cv=5)
        print(f"Skorlar: {cv_scores}")
        print(f"Ortalama: {cv_scores.mean():.2%} (+/- {cv_scores.std()*2:.2%})")
        
        results = {
            'accuracy': accuracy,
            'cv_scores': cv_scores,
            'cv_mean': cv_scores.mean(),
            'classification_report': report,
            'confusion_matrix': cm,
            'class_names': class_names
        }
        
        return results
    
    def predict(self, image):
        """
        Tek bir görüntü için tahmin yap.
        
        Args:
            image: Görüntü dosya yolu veya numpy array
            
        Returns:
            dict: Tahmin sonucu ve olasılıklar
        """
        if not self.is_trained:
            raise RuntimeError("Model henüz eğitilmedi! Önce train() metodunu çağırın.")
        
        # Özellik çıkar
        if isinstance(image, str):
            features = self.feature_extractor.extract_all_features(image)
        else:
            features = self.feature_extractor.extract_all_features(image)
        
        # Normalize et
        features_scaled = self.scaler.transform([features])
        
        # Tahmin yap
        prediction = self.classifier.predict(features_scaled)[0]
        predicted_class = self.label_encoder.inverse_transform([prediction])[0]
        
        # Olasılıkları al (eğer destekleniyorsa)
        probabilities = {}
        if hasattr(self.classifier, 'predict_proba'):
            proba = self.classifier.predict_proba(features_scaled)[0]
            for i, class_name in enumerate(self.class_names):
                probabilities[class_name] = float(proba[i])
        
        return {
            'predicted_class': predicted_class,
            'probabilities': probabilities
        }
    
    def predict_batch(self, image_paths):
        """
        Birden fazla görüntü için tahmin yap.
        
        Args:
            image_paths: Görüntü dosya yolları listesi
            
        Returns:
            list: Her görüntü için tahmin sonuçları
        """
        results = []
        for path in image_paths:
            try:
                result = self.predict(path)
                result['image_path'] = path
                results.append(result)
            except Exception as e:
                results.append({
                    'image_path': path,
                    'error': str(e)
                })
        return results
    
    def save_model(self, filepath):
        """
        Modeli kaydet.
        
        Args:
            filepath: Kayıt dosya yolu (.pkl uzantılı)
        """
        if not self.is_trained:
            raise RuntimeError("Kaydedilecek eğitilmiş model yok!")
        
        model_data = {
            'classifier': self.classifier,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'class_names': self.class_names,
            'classifier_type': self.classifier_type,
            'image_size': self.image_size
        }
        
        joblib.dump(model_data, filepath)
        print(f"Model kaydedildi: {filepath}")
    
    def load_model(self, filepath):
        """
        Kaydedilmiş modeli yükle.
        
        Args:
            filepath: Model dosya yolu
        """
        model_data = joblib.load(filepath)
        
        self.classifier = model_data['classifier']
        self.scaler = model_data['scaler']
        self.label_encoder = model_data['label_encoder']
        self.class_names = model_data['class_names']
        self.classifier_type = model_data['classifier_type']
        self.image_size = model_data['image_size']
        
        # Feature extractor'ı güncelle
        self.feature_extractor = FeatureExtractor(image_size=self.image_size)
        self.is_trained = True
        
        print(f"Model yüklendi: {filepath}")
        print(f"Sınıflar: {self.class_names}")


def compare_classifiers(data_dir, image_size=(128, 128)):
    """
    Farklı sınıflandırıcıları karşılaştır.
    
    Args:
        data_dir: Veri seti dizini
        image_size: Görüntü boyutu
    """
    classifiers = ['knn']
    results = {}
    
    print("\n" + "=" * 60)
    print("SINIFLANDIRICI KARŞILAŞTIRMASI")
    print("=" * 60)
    
    for clf_type in classifiers:
        print(f"\n{'─'*60}")
        print(f"Test ediliyor: {clf_type.upper()}")
        print(f"{'─'*60}")
        
        classifier = ImageClassifier(classifier_type=clf_type, image_size=image_size)
        result = classifier.train(data_dir)
        results[clf_type] = result
    
    # Özet
    print("\n" + "=" * 60)
    print("KARŞILAŞTIRMA ÖZETİ")
    print("=" * 60)
    print(f"\n{'Sınıflandırıcı':20s} {'Accuracy':>12s} {'CV Mean':>12s}")
    print("-" * 50)
    
    for clf_type, result in results.items():
        print(f"{clf_type.upper():20s} {result['accuracy']:>12.2%} {result['cv_mean']:>12.2%}")
    
    # En iyi modeli belirle
    best_clf = max(results.keys(), key=lambda x: results[x]['cv_mean'])
    print(f"\n✓ En iyi model: {best_clf.upper()} (CV Mean: {results[best_clf]['cv_mean']:.2%})")
    
    return results


if __name__ == "__main__":
    import sys
    
    # Varsayılan veri dizini
    data_dir = "data"
    
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    
    if not os.path.exists(data_dir):
        print(f"Hata: '{data_dir}' dizini bulunamadı!")
        print("\nKullanım: python classifier.py [data_dizini]")
        print("\nVeri yapısı örneği:")
        print("  data/")
        print("    kedi/")
        print("      kedi1.jpg")
        print("    araba/")
        print("      araba1.jpg")
        sys.exit(1)
    
    # Sınıflandırıcıları karşılaştır
    compare_classifiers(data_dir)

