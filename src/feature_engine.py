import cv2
import numpy as np

class FeatureEngine:
    def __init__(self):
        # Initialize ORB detector with optimized parameters
        # More features, multiple scales for better matching
        self.orb = cv2.ORB_create(
            nfeatures=1000,           # More features for better matching
            scaleFactor=1.2,          # Pyramid decimation ratio (default is good)
            nlevels=8,                # Number of pyramid levels (scale invariance)
            edgeThreshold=15,         # Size of border where features are not detected
            firstLevel=0,             # Level of pyramid to put source image
            WTA_K=2,                  # Number of points for ORB descriptor
            scoreType=cv2.ORB_HARRIS_SCORE,  # Use Harris corner detection for better quality
            patchSize=31,             # Size of patch for descriptor
            fastThreshold=20          # FAST detector threshold
        )

    def extract_features(self, image, mask=None):
        """
        Detects keypoints and computes descriptors using ORB with preprocessing.
        
        Args:
            image: BGR image.
            mask: Binary mask (optional) to specify region of interest.
            
        Returns:
            keypoints: List of cv2.KeyPoint objects.
            descriptors: Numpy array of descriptors.
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply CLAHE for better feature detection in varying lighting
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
        
        # Slight blur to reduce noise
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # Detect and compute
        keypoints, descriptors = self.orb.detectAndCompute(gray, mask)
        
        return keypoints, descriptors

    def match_features(self, desc1, desc2):
        """
        Matches two sets of descriptors using Hamming distance.
        """
        if desc1 is None or desc2 is None:
            return []
            
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(desc1, desc2)
        
        # Sort matches by distance
        matches = sorted(matches, key=lambda x: x.distance)
        
        return matches
