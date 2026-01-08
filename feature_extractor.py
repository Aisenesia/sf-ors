"""
Feature Extraction Module
=========================
Geleneksel görüntü işleme yöntemleriyle özellik çıkarma.

Kullanılan Yöntemler:
- HOG (Histogram of Oriented Gradients): Kenar ve gradient yönelim bilgisi
- Color Histograms: Renk dağılımı analizi
- LBP (Local Binary Patterns): Doku/texture analizi
- Hu Moments: Şekil özellikleri (shape descriptors)
"""

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from skimage import color


class FeatureExtractor:
    """
    Görüntülerden özellik vektörü çıkaran sınıf.
    Birden fazla image processing yöntemi kombine edilir.
    """
    
    def __init__(self, image_size=(128, 128)):
        """
        Args:
            image_size: Tüm görüntülerin yeniden boyutlandırılacağı boyut (width, height)
        """
        self.image_size = image_size
        
        # HOG parametreleri
        self.hog_orientations = 9
        self.hog_pixels_per_cell = (8, 8)
        self.hog_cells_per_block = (2, 2)
        
        # LBP parametreleri
        self.lbp_radius = 3
        self.lbp_n_points = 8 * self.lbp_radius
        
        # Color histogram parametreleri
        self.color_bins = 32
        
    def preprocess_image(self, image):
        """
        Görüntüyü ön işlemden geçir.
        
        Args:
            image: BGR formatında OpenCV görüntüsü
            
        Returns:
            Yeniden boyutlandırılmış görüntü
        """
        if image is None:
            raise ValueError("Görüntü yüklenemedi!")
            
        # Boyutu standartlaştır
        resized = cv2.resize(image, self.image_size)
        return resized
    
    def extract_hog_features(self, image):
        """
        HOG (Histogram of Oriented Gradients) özellikleri çıkar.
        
        HOG, görüntüdeki kenarların yönelimlerini (gradients) hesaplar.
        Nesne şekillerini yakalamak için çok etkilidir.
        
        Args:
            image: BGR formatında görüntü
            
        Returns:
            HOG özellik vektörü
        """
        # Gri tonlamaya çevir
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # HOG özelliklerini hesapla
        features = hog(
            gray,
            orientations=self.hog_orientations,
            pixels_per_cell=self.hog_pixels_per_cell,
            cells_per_block=self.hog_cells_per_block,
            block_norm='L2-Hys',
            visualize=False,
            feature_vector=True
        )
        
        return features
    
    def extract_color_histogram(self, image):
        """
        Renk histogramı özellikleri çıkar.
        
        Her renk kanalı (B, G, R) için ayrı histogram hesaplanır
        ve birleştirilir. Renk dağılımını yakalamak için kullanılır.
        
        Args:
            image: BGR formatında görüntü
            
        Returns:
            Renk histogram özellik vektörü
        """
        features = []
        
        # Her kanal için histogram hesapla (B, G, R)
        for channel in range(3):
            hist = cv2.calcHist(
                [image], 
                [channel], 
                None, 
                [self.color_bins], 
                [0, 256]
            )
            # Normalize et
            hist = cv2.normalize(hist, hist).flatten()
            features.extend(hist)
        
        # HSV renk uzayında da histogram çıkar (daha robust)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        for channel in range(3):
            if channel == 0:  # Hue kanalı 0-180 arasında
                hist = cv2.calcHist([hsv], [channel], None, [self.color_bins], [0, 180])
            else:
                hist = cv2.calcHist([hsv], [channel], None, [self.color_bins], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            features.extend(hist)
            
        return np.array(features)
    
    def extract_lbp_features(self, image):
        """
        LBP (Local Binary Pattern) özellikleri çıkar.
        
        LBP, her pikselin komşularıyla karşılaştırmasını yaparak
        doku (texture) bilgisi çıkarır. Yüz tanıma ve doku 
        sınıflandırmada çok etkilidir.
        
        Args:
            image: BGR formatında görüntü
            
        Returns:
            LBP histogram özellik vektörü
        """
        # Gri tonlamaya çevir
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # LBP hesapla
        lbp = local_binary_pattern(
            gray, 
            self.lbp_n_points, 
            self.lbp_radius, 
            method='uniform'
        )
        
        # LBP histogramı oluştur
        n_bins = self.lbp_n_points + 2  # uniform LBP için
        hist, _ = np.histogram(
            lbp.ravel(), 
            bins=n_bins, 
            range=(0, n_bins)
        )
        
        # Normalize et
        hist = hist.astype(float)
        hist /= (hist.sum() + 1e-7)
        
        return hist
    
    def extract_hu_moments(self, image):
        """
        Hu Moments (Şekil Momentleri) özellikleri çıkar.
        
        Hu momentleri, görüntünün şekil özelliklerini yakalar.
        Ölçek, dönme ve ötelemeye karşı değişmezdir (invariant).
        
        Args:
            image: BGR formatında görüntü
            
        Returns:
            Hu moments özellik vektörü (7 değer)
        """
        # Gri tonlamaya çevir
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Eşikleme uygula
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Momentleri hesapla
        moments = cv2.moments(binary)
        
        # Hu momentlerini hesapla
        hu_moments = cv2.HuMoments(moments).flatten()
        
        # Log dönüşümü uygula (değerler çok küçük olabiliyor)
        # İşaret bilgisini koru
        hu_moments = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-10)
        
        return hu_moments
    
    def extract_edge_features(self, image):
        """
        Kenar (Edge) özellikleri çıkar.
        
        Canny ve Sobel kenar dedektörleri kullanılarak
        kenar yoğunluğu ve yön histogramı hesaplanır.
        
        Args:
            image: BGR formatında görüntü
            
        Returns:
            Kenar özellik vektörü
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Gaussian blur uygula (gürültüyü azalt)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Sobel gradientleri
        sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
        
        # Gradient magnitude ve direction
        magnitude = np.sqrt(sobelx**2 + sobely**2)
        direction = np.arctan2(sobely, sobelx)
        
        # Magnitude histogramı
        mag_hist, _ = np.histogram(magnitude.ravel(), bins=16, range=(0, 500))
        mag_hist = mag_hist.astype(float) / (mag_hist.sum() + 1e-7)
        
        # Direction histogramı
        dir_hist, _ = np.histogram(direction.ravel(), bins=16, range=(-np.pi, np.pi))
        dir_hist = dir_hist.astype(float) / (dir_hist.sum() + 1e-7)
        
        # Canny kenar yoğunluğu
        edges = cv2.Canny(blurred, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        features = np.concatenate([mag_hist, dir_hist, [edge_density]])
        return features
    
    def extract_all_features(self, image):
        """
        Tüm özellik çıkarma yöntemlerini uygula ve birleştir.
        
        Args:
            image: BGR formatında görüntü veya dosya yolu
            
        Returns:
            Birleştirilmiş özellik vektörü
        """
        # Eğer dosya yolu verilmişse, görüntüyü yükle
        if isinstance(image, str):
            image = cv2.imread(image)
            
        if image is None:
            raise ValueError("Görüntü yüklenemedi veya bulunamadı!")
        
        # Ön işleme
        image = self.preprocess_image(image)
        
        # Tüm özellikleri çıkar
        hog_features = self.extract_hog_features(image)
        color_features = self.extract_color_histogram(image)
        lbp_features = self.extract_lbp_features(image)
        hu_features = self.extract_hu_moments(image)
        edge_features = self.extract_edge_features(image)
        
        # Tüm özellikleri birleştir
        all_features = np.concatenate([
            hog_features,
            color_features,
            lbp_features,
            hu_features,
            edge_features
        ])
        
        return all_features
    
    def get_feature_info(self):
        """
        Özellik vektörü hakkında bilgi döndür.
        
        Returns:
            dict: Her özellik türü ve boyutu
        """
        # Dummy görüntü oluştur
        dummy = np.zeros((self.image_size[1], self.image_size[0], 3), dtype=np.uint8)
        dummy[:,:] = [128, 128, 128]  # Gri renk
        
        info = {
            'HOG': len(self.extract_hog_features(dummy)),
            'Color Histogram': len(self.extract_color_histogram(dummy)),
            'LBP': len(self.extract_lbp_features(dummy)),
            'Hu Moments': len(self.extract_hu_moments(dummy)),
            'Edge Features': len(self.extract_edge_features(dummy))
        }
        info['Toplam'] = sum(info.values())
        
        return info


def visualize_features(image_path, save_path=None):
    """
    Bir görüntü için çıkarılan özellikleri görselleştir.
    
    Args:
        image_path: Görüntü dosya yolu
        save_path: Kaydedilecek dosya yolu (opsiyonel)
    """
    import matplotlib.pyplot as plt
    
    extractor = FeatureExtractor()
    image = cv2.imread(image_path)
    
    if image is None:
        print(f"Görüntü yüklenemedi: {image_path}")
        return
        
    image = extractor.preprocess_image(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # HOG görselleştirmesi
    hog_features, hog_image = hog(
        gray,
        orientations=extractor.hog_orientations,
        pixels_per_cell=extractor.hog_pixels_per_cell,
        cells_per_block=extractor.hog_cells_per_block,
        visualize=True,
        feature_vector=True
    )
    
    # LBP görselleştirmesi
    lbp = local_binary_pattern(gray, extractor.lbp_n_points, extractor.lbp_radius, method='uniform')
    
    # Edge görselleştirmesi
    edges = cv2.Canny(gray, 50, 150)
    
    # Subplot oluştur
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Görüntü İşleme Özellikleri', fontsize=16, fontweight='bold')
    
    # Orijinal görüntü
    axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('Orijinal Görüntü')
    axes[0, 0].axis('off')
    
    # Gri tonlama
    axes[0, 1].imshow(gray, cmap='gray')
    axes[0, 1].set_title('Gri Tonlama')
    axes[0, 1].axis('off')
    
    # HOG
    axes[0, 2].imshow(hog_image, cmap='gray')
    axes[0, 2].set_title('HOG (Histogram of Oriented Gradients)')
    axes[0, 2].axis('off')
    
    # LBP
    axes[1, 0].imshow(lbp, cmap='gray')
    axes[1, 0].set_title('LBP (Local Binary Pattern)')
    axes[1, 0].axis('off')
    
    # Kenarlar
    axes[1, 1].imshow(edges, cmap='gray')
    axes[1, 1].set_title('Canny Kenar Dedeksiyonu')
    axes[1, 1].axis('off')
    
    # Renk histogramı
    colors = ('b', 'g', 'r')
    for i, col in enumerate(colors):
        hist = cv2.calcHist([image], [i], None, [256], [0, 256])
        axes[1, 2].plot(hist, color=col, label=col.upper())
    axes[1, 2].set_title('Renk Histogramı')
    axes[1, 2].set_xlabel('Piksel Değeri')
    axes[1, 2].set_ylabel('Frekans')
    axes[1, 2].legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Görselleştirme kaydedildi: {save_path}")
    
    plt.show()


if __name__ == "__main__":
    # Test
    extractor = FeatureExtractor()
    info = extractor.get_feature_info()
    
    print("=" * 50)
    print("ÖZELLIK VEKTÖRÜ BİLGİSİ")
    print("=" * 50)
    for name, size in info.items():
        print(f"{name:20s}: {size:5d} boyut")
    print("=" * 50)

