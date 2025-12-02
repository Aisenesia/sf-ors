import cv2
import numpy as np

class Preprocessor:
    def __init__(self):
        pass

    def load_image(self, path):
        """L7oads an image from the specified path."""
        image = cv2.imread(path)
        if image is None:
            raise FileNotFoundError(f"Could not load image at {path}")
        return image

    def apply_clahe(self, image):
        """Applies Contrast Limited Adaptive Histogram Equalization (CLAHE) to the image."""
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        # Apply CLAHE to L-channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)

        # Merge channels
        limg = cv2.merge((cl, a, b))

        # Convert back to BGR
        final = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        return final

    def resize_keep_aspect_ratio(self, image, target_width=600):
        """Resizes image to target width while keeping aspect ratio."""
        h, w = image.shape[:2]
        if w <= target_width:
            return image
        scale = target_width / w
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(image, (new_w, new_h))

    def segment_image(self, image, rect=None):
        """
        Segments the foreground from the background using GrabCut.
        
        Args:
            image: The input BGR image.
            rect: A tuple (x, y, w, h) defining the region of interest. 
                  If None, uses the whole image with a margin.
        
        Returns:
            mask: Binary mask where foreground is 255 and background is 0.
            result: The segmented image with background removed.
        """
        mask = np.zeros(image.shape[:2], np.uint8)
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)

        if rect is None:
            h, w = image.shape[:2]
            margin = 20
            rect = (margin, margin, w - 2*margin, h - 2*margin)

        # Run GrabCut
        cv2.grabCut(image, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)

        # Modify mask: 0 and 2 are background, 1 and 3 are foreground
        mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
        
        # Apply mask to image
        result = image * mask2[:, :, np.newaxis]
        
        # Return binary mask (0-255) for skeletonization later
        binary_mask = mask2 * 255
        
        return binary_mask, result

    def fast_segment_image(self, image):
        """
        Fast segmentation using Grayscale + Otsu Thresholding.
        Much faster than GrabCut, suitable for inference.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Otsu's thresholding
        _, binary_mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Morphological operations to remove noise
        kernel = np.ones((3,3), np.uint8)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=2)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # Apply mask to image
        mask_bool = binary_mask > 0
        result = np.zeros_like(image)
        result[mask_bool] = image[mask_bool]
        
        return binary_mask, result
