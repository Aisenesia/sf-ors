"""
Image Classification - Ana Uygulama
====================================
Geleneksel Image Processing yöntemleriyle görüntü sınıflandırma.

Kullanım:
    python main.py train --data data/         # Model eğit
    python main.py predict --image test.jpg   # Tahmin yap
    python main.py demo                       # Demo modu
    python main.py visualize --image test.jpg # Özellik görselleştir
"""

import os
import sys
import argparse
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt

from classifier import ImageClassifier, compare_classifiers
from feature_extractor import FeatureExtractor, visualize_features


def train_model(args):
    """Model eğitimi."""
    print("\n" + "=" * 60)
    print("   GÖRÜNTÜ SINIFLANDIRMA - MODEL EĞİTİMİ")
    print("=" * 60)
    
    # Veri dizinini kontrol et
    if not os.path.exists(args.data):
        print(f"\n[HATA] Veri dizini bulunamadı: {args.data}")
        print("\nLütfen şu yapıda bir veri seti oluşturun:")
        print("  data/")
        print("    sınıf1/")
        print("      görüntü1.jpg")
        print("      görüntü2.jpg")
        print("    sınıf2/")
        print("      görüntü1.jpg")
        return
    
    # Alt klasörleri kontrol et
    subdirs = [d for d in os.listdir(args.data) 
               if os.path.isdir(os.path.join(args.data, d))]
    
    if len(subdirs) < 2:
        print(f"\n[HATA] En az 2 sınıf klasörü gerekli!")
        print(f"Bulunan klasörler: {subdirs}")
        return
    
    # Karşılaştırma modu
    if args.compare:
        results = compare_classifiers(args.data, image_size=(args.size, args.size))
        return
    
    # Tek model eğitimi
    classifier = ImageClassifier(
        classifier_type=args.classifier,
        image_size=(args.size, args.size)
    )
    
    results = classifier.train(args.data, test_size=args.test_size)
    
    # Modeli kaydet
    if args.output:
        classifier.save_model(args.output)
    else:
        model_path = f"model_{args.classifier}.pkl"
        classifier.save_model(model_path)
    
    print("\n[OK] Egitim tamamlandi!")


def predict_image(args):
    """Görüntü tahmini."""
    print("\n" + "=" * 60)
    print("   GÖRÜNTÜ TAHMİNİ")
    print("=" * 60)
    
    # Model dosyasını kontrol et
    if not os.path.exists(args.model):
        print(f"\n[HATA] Model dosyası bulunamadı: {args.model}")
        print("Önce 'python main.py train --data data/' komutuyla model eğitin.")
        return
    
    # Görüntü dosyasını kontrol et
    if not os.path.exists(args.image):
        print(f"\n[HATA] Görüntü dosyası bulunamadı: {args.image}")
        return
    
    # Modeli yükle
    classifier = ImageClassifier()
    classifier.load_model(args.model)
    
    print(f"\nGörüntü: {args.image}")
    
    # Tahmin yap
    result = classifier.predict(args.image)
    
    print("\n" + "-" * 40)
    print(f"TAHMİN: {result['predicted_class'].upper()}")
    print("-" * 40)
    
    if result['probabilities']:
        print("\nOlasılıklar:")
        for class_name, prob in sorted(result['probabilities'].items(), 
                                        key=lambda x: x[1], reverse=True):
            bar = "█" * int(prob * 30)
            print(f"  {class_name:15s} {prob:6.2%} {bar}")
    
    # Görselleştir (opsiyonel)
    if args.show:
        image = cv2.imread(args.image)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        plt.figure(figsize=(8, 6))
        plt.imshow(image_rgb)
        plt.title(f"Tahmin: {result['predicted_class'].upper()}\n"
                  f"Güven: {max(result['probabilities'].values()):.1%}", 
                  fontsize=14, fontweight='bold')
        plt.axis('off')
        plt.tight_layout()
        plt.show()


def batch_predict(args):
    """Toplu görüntü tahmini."""
    print("\n" + "=" * 60)
    print("   TOPLU GÖRÜNTÜ TAHMİNİ")
    print("=" * 60)
    
    # Model dosyasını kontrol et
    if not os.path.exists(args.model):
        print(f"\n[HATA] Model dosyası bulunamadı: {args.model}")
        return
    
    # Görüntü dizinini kontrol et
    if not os.path.exists(args.folder):
        print(f"\n[HATA] Klasör bulunamadı: {args.folder}")
        return
    
    # Görüntüleri bul
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.gif']
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(args.folder, ext)))
        image_paths.extend(glob.glob(os.path.join(args.folder, ext.upper())))
    
    if not image_paths:
        print(f"\n[HATA] Görüntü bulunamadı: {args.folder}")
        return
    
    # Modeli yükle
    classifier = ImageClassifier()
    classifier.load_model(args.model)
    
    print(f"\nKlasör: {args.folder}")
    print(f"Bulunan görüntü sayısı: {len(image_paths)}")
    
    # Tahminler
    print("\n" + "-" * 60)
    print(f"{'Dosya':40s} {'Tahmin':15s} {'Güven':>10s}")
    print("-" * 60)
    
    results = classifier.predict_batch(image_paths)
    
    for result in results:
        filename = os.path.basename(result['image_path'])
        if 'error' in result:
            print(f"{filename:40s} {'HATA':15s} {'-':>10s}")
        else:
            confidence = max(result['probabilities'].values()) if result['probabilities'] else 0
            print(f"{filename:40s} {result['predicted_class']:15s} {confidence:>9.1%}")
    
    print("-" * 60)


def demo_mode(args):
    """İnteraktif demo modu."""
    print("\n" + "=" * 60)
    print("   GÖRÜNTÜ SINIFLANDIRMA - DEMO MODU")
    print("=" * 60)
    
    # Model dosyası var mı kontrol et
    model_files = glob.glob("model_*.pkl")
    
    if not model_files:
        print("\n[UYARI] Eğitilmiş model bulunamadı!")
        print("\nÖnce model eğitmeniz gerekiyor:")
        print("  1. 'data/' klasörüne sınıf klasörleri oluşturun")
        print("  2. Her sınıf klasörüne görüntüler ekleyin")
        print("  3. 'python main.py train --data data/' komutunu çalıştırın")
        
        # Demo veri seti oluşturma seçeneği
        print("\n" + "-" * 40)
        response = input("Demo veri seti oluşturulsun mu? (e/h): ").strip().lower()
        
        if response == 'e':
            create_demo_dataset()
            print("\nDemo veri seti oluşturuldu! Şimdi model eğitebilirsiniz:")
            print("  python main.py train --data data/")
        return
    
    print(f"\nMevcut modeller: {model_files}")
    
    # Model seç
    if len(model_files) == 1:
        model_path = model_files[0]
    else:
        print("\nBir model seçin:")
        for i, m in enumerate(model_files):
            print(f"  {i+1}. {m}")
        choice = input("Seçim (numara): ").strip()
        try:
            model_path = model_files[int(choice) - 1]
        except:
            model_path = model_files[0]
    
    # Modeli yükle
    classifier = ImageClassifier()
    classifier.load_model(model_path)
    
    print("\n" + "-" * 40)
    print("Komutlar:")
    print("  - Görüntü yolu yazın: Tahmin yapar")
    print("  - 'q' veya 'quit': Çıkış")
    print("-" * 40)
    
    while True:
        user_input = input("\nGörüntü yolu (veya 'q' çıkış): ").strip()
        
        if user_input.lower() in ['q', 'quit', 'exit']:
            print("Çıkılıyor...")
            break
        
        if not user_input:
            continue
        
        if not os.path.exists(user_input):
            print(f"[HATA] Dosya bulunamadı: {user_input}")
            continue
        
        try:
            result = classifier.predict(user_input)
            
            print(f"\n  ➤ TAHMİN: {result['predicted_class'].upper()}")
            
            if result['probabilities']:
                print("  Olasılıklar:")
                for class_name, prob in sorted(result['probabilities'].items(), 
                                                key=lambda x: x[1], reverse=True):
                    bar = "█" * int(prob * 20)
                    print(f"    {class_name:12s} {prob:5.1%} {bar}")
        except Exception as e:
            print(f"[HATA] {e}")


def evaluate_dataset(args):
    """Tüm veri seti üzerinde modeli değerlendir."""
    print("\n" + "=" * 60)
    print("   TUM VERI SETI DEGERLENDIRMESI")
    print("=" * 60)
    
    # Model dosyasını kontrol et
    if not os.path.exists(args.model):
        print(f"\n[HATA] Model dosyasi bulunamadi: {args.model}")
        print("Once 'python main.py train --data data/' komutuyla model egitin.")
        return
    
    # Veri dizinini kontrol et
    if not os.path.exists(args.data):
        print(f"\n[HATA] Veri dizini bulunamadi: {args.data}")
        return
    
    # Modeli yükle
    classifier = ImageClassifier()
    classifier.load_model(args.model)
    
    print(f"\nVeri dizini: {args.data}")
    print(f"Model: {args.model}")
    
    # Tüm görüntüleri topla
    all_images = []
    true_labels = []
    
    for class_name in sorted(os.listdir(args.data)):
        class_path = os.path.join(args.data, class_name)
        if not os.path.isdir(class_path):
            continue
        
        for image_name in os.listdir(class_path):
            if not image_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                continue
            image_path = os.path.join(class_path, image_name)
            all_images.append(image_path)
            true_labels.append(class_name)
    
    print(f"Toplam goruntu: {len(all_images)}")
    
    # Tahminler
    print("\nDegerlendirme yapiliyor...")
    predictions = []
    correct = 0
    errors = []
    
    for i, (image_path, true_label) in enumerate(zip(all_images, true_labels)):
        try:
            result = classifier.predict(image_path)
            pred_label = result['predicted_class']
            predictions.append(pred_label)
            
            if pred_label == true_label:
                correct += 1
            else:
                confidence = max(result['probabilities'].values()) if result['probabilities'] else 0
                errors.append({
                    'image': os.path.basename(image_path),
                    'true': true_label,
                    'pred': pred_label,
                    'conf': confidence
                })
        except Exception as e:
            predictions.append("HATA")
            errors.append({
                'image': os.path.basename(image_path),
                'true': true_label,
                'pred': 'HATA',
                'conf': 0
            })
        
        # İlerleme
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(all_images)} tamamlandi...")
    
    # Sonuçlar
    accuracy = correct / len(all_images) * 100
    
    print("\n" + "=" * 60)
    print("SONUCLAR")
    print("=" * 60)
    print(f"\nToplam goruntu: {len(all_images)}")
    print(f"Dogru tahmin: {correct}")
    print(f"Yanlis tahmin: {len(errors)}")
    print(f"\nDOGRULUK (Accuracy): {accuracy:.2f}%")
    
    # Sınıf bazında sonuçlar
    print("\n" + "-" * 40)
    print("SINIF BAZINDA SONUCLAR")
    print("-" * 40)
    
    from collections import Counter
    class_correct = Counter()
    class_total = Counter()
    
    for true_label, pred_label in zip(true_labels, predictions):
        class_total[true_label] += 1
        if true_label == pred_label:
            class_correct[true_label] += 1
    
    print(f"\n{'Sinif':15s} {'Dogru':>8s} {'Toplam':>8s} {'Accuracy':>10s}")
    print("-" * 45)
    for class_name in sorted(class_total.keys()):
        c = class_correct[class_name]
        t = class_total[class_name]
        acc = c / t * 100
        print(f"{class_name:15s} {c:>8d} {t:>8d} {acc:>9.1f}%")
    
    # Hatalı tahminler
    if errors and args.show_errors:
        print("\n" + "-" * 40)
        print("HATALI TAHMINLER")
        print("-" * 40)
        print(f"\n{'Goruntu':40s} {'Gercek':>12s} {'Tahmin':>12s} {'Guven':>8s}")
        print("-" * 75)
        for err in errors[:20]:  # İlk 20 hatayı göster
            print(f"{err['image'][:40]:40s} {err['true']:>12s} {err['pred']:>12s} {err['conf']:>7.1%}")
        if len(errors) > 20:
            print(f"... ve {len(errors) - 20} hata daha")
    
    print("\n" + "=" * 60)


def visualize_image_features(args):
    """Görüntü özelliklerini görselleştir."""
    print("\n" + "=" * 60)
    print("   ÖZELLİK GÖRSELLEŞTİRME")
    print("=" * 60)
    
    if not os.path.exists(args.image):
        print(f"\n[HATA] Görüntü bulunamadı: {args.image}")
        return
    
    print(f"\nGörüntü: {args.image}")
    
    # Özellikleri görselleştir
    save_path = args.output if args.output else None
    visualize_features(args.image, save_path=save_path)


def create_demo_dataset():
    """Demo amaçlı basit bir veri seti oluştur."""
    print("\nDemo veri seti oluşturuluyor...")
    
    # Klasörleri oluştur
    classes = {
        'kirmizi_sekil': (0, 0, 255),    # Kırmızı BGR
        'yesil_sekil': (0, 255, 0),       # Yeşil
        'mavi_sekil': (255, 0, 0)         # Mavi
    }
    
    for class_name, color in classes.items():
        class_dir = os.path.join('data', class_name)
        os.makedirs(class_dir, exist_ok=True)
        
        # Her sınıf için 10 örnek oluştur
        for i in range(10):
            # Rastgele arka plan
            img = np.random.randint(200, 256, (128, 128, 3), dtype=np.uint8)
            
            # Şekil çiz
            center = (64 + np.random.randint(-20, 20), 64 + np.random.randint(-20, 20))
            size = 30 + np.random.randint(-10, 10)
            
            if class_name == 'kirmizi_sekil':
                # Daire
                cv2.circle(img, center, size, color, -1)
            elif class_name == 'yesil_sekil':
                # Dikdörtgen
                pt1 = (center[0] - size, center[1] - size)
                pt2 = (center[0] + size, center[1] + size)
                cv2.rectangle(img, pt1, pt2, color, -1)
            else:
                # Üçgen
                pts = np.array([
                    [center[0], center[1] - size],
                    [center[0] - size, center[1] + size],
                    [center[0] + size, center[1] + size]
                ], np.int32)
                cv2.fillPoly(img, [pts], color)
            
            # Kaydet
            filepath = os.path.join(class_dir, f'{class_name}_{i+1}.png')
            cv2.imwrite(filepath, img)
        
        print(f"  ✓ {class_name}: 10 görüntü oluşturuldu")
    
    print("\nDemo veri seti hazır!")


def show_info():
    """Proje hakkında bilgi göster."""
    print("""
╔══════════════════════════════════════════════════════════════╗
║         GÖRÜNTÜ SINIFLANDIRMA - IMAGE PROCESSING             ║
║                Deep Learning Kullanmadan                      ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  Bu proje, geleneksel görüntü işleme yöntemlerini kullanarak ║
║  görüntü sınıflandırma yapar.                                ║
║                                                              ║
║  KULLANILAN YÖNTEMLER:                                       ║
║  ────────────────────                                        ║
║  • HOG (Histogram of Oriented Gradients)                     ║
║    → Kenar ve gradient yönelim bilgisi                       ║
║                                                              ║
║  • Color Histograms (BGR + HSV)                              ║
║    → Renk dağılımı analizi                                   ║
║                                                              ║
║  • LBP (Local Binary Patterns)                               ║
║    → Doku (texture) analizi                                  ║
║                                                              ║
║  • Hu Moments                                                ║
║    → Şekil özellikleri (rotation/scale invariant)            ║
║                                                              ║
║  • Edge Detection (Canny, Sobel)                             ║
║    → Kenar yoğunluğu ve yön histogramı                       ║
║                                                              ║
║  SINIFLANDIRICI:                                             ║
║  ───────────────                                             ║
║  • KNN (K-Nearest Neighbors)                                 ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝

KULLANIM:
─────────
  python main.py train --data data/           # Model eğit
  python main.py train --data data/ --compare # Modelleri karşılaştır
  python main.py predict --image test.jpg     # Tahmin yap
  python main.py batch --folder test_images/  # Toplu tahmin
  python main.py demo                         # İnteraktif demo
  python main.py visualize --image test.jpg   # Özellik görselleştir
  python main.py info                         # Bu bilgiyi göster
""")


def main():
    parser = argparse.ArgumentParser(
        description='Görüntü Sınıflandırma - Geleneksel Image Processing',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Örnekler:
  python main.py train --data data/
  python main.py train --data data/ --classifier svm --compare
  python main.py predict --image test.jpg --model model_svm.pkl
  python main.py demo
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Komutlar')
    
    # Train komutu
    train_parser = subparsers.add_parser('train', help='Model eğit')
    train_parser.add_argument('--data', '-d', required=True, help='Veri seti dizini')
    train_parser.add_argument('--classifier', '-c', default='knn', 
                              choices=['knn'],
                              help='Sınıflandırıcı tipi')
    train_parser.add_argument('--size', '-s', type=int, default=128,
                              help='Görüntü boyutu (varsayılan: 128)')
    train_parser.add_argument('--test-size', type=float, default=0.2,
                              help='Test seti oranı (varsayılan: 0.2)')
    train_parser.add_argument('--output', '-o', help='Model kayıt yolu')
    train_parser.add_argument('--compare', action='store_true',
                              help='Tüm sınıflandırıcıları karşılaştır')
    
    # Predict komutu
    predict_parser = subparsers.add_parser('predict', help='Görüntü tahmin et')
    predict_parser.add_argument('--image', '-i', required=True, help='Görüntü dosyası')
    predict_parser.add_argument('--model', '-m', default='model_knn.pkl',
                                help='Model dosyası')
    predict_parser.add_argument('--show', action='store_true',
                                help='Görüntüyü göster')
    
    # Batch predict komutu
    batch_parser = subparsers.add_parser('batch', help='Toplu tahmin')
    batch_parser.add_argument('--folder', '-f', required=True, help='Görüntü klasörü')
    batch_parser.add_argument('--model', '-m', default='model_knn.pkl',
                              help='Model dosyası')
    
    # Demo komutu
    demo_parser = subparsers.add_parser('demo', help='İnteraktif demo')
    
    # Evaluate komutu
    eval_parser = subparsers.add_parser('evaluate', help='Tum veri setini degerlendir')
    eval_parser.add_argument('--data', '-d', required=True, help='Veri seti dizini')
    eval_parser.add_argument('--model', '-m', default='model_knn.pkl', help='Model dosyasi')
    eval_parser.add_argument('--show-errors', '-e', action='store_true', help='Hatali tahminleri goster')
    
    # Visualize komutu
    vis_parser = subparsers.add_parser('visualize', help='Özellik görselleştir')
    vis_parser.add_argument('--image', '-i', required=True, help='Görüntü dosyası')
    vis_parser.add_argument('--output', '-o', help='Kayıt dosyası')
    
    # Info komutu
    info_parser = subparsers.add_parser('info', help='Proje bilgisi')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train_model(args)
    elif args.command == 'predict':
        predict_image(args)
    elif args.command == 'batch':
        batch_predict(args)
    elif args.command == 'demo':
        demo_mode(args)
    elif args.command == 'evaluate':
        evaluate_dataset(args)
    elif args.command == 'visualize':
        visualize_image_features(args)
    elif args.command == 'info':
        show_info()
    else:
        # Varsayılan: bilgi göster
        show_info()
        parser.print_help()


if __name__ == "__main__":
    main()

