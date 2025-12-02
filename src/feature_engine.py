import cv2
import numpy as np

class FeatureEngine:
    def __init__(self):
        # Initialize ORB detector
        self.orb = cv2.ORB_create(nfeatures=500)

    def extract_features(self, image, mask=None):
        """
        Detects keypoints and computes descriptors using ORB.
        
        Args:
            image: BGR image.
            mask: Binary mask (optional) to specify region of interest.
            
        Returns:
            keypoints: List of cv2.KeyPoint objects.
            descriptors: Numpy array of descriptors.
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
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
