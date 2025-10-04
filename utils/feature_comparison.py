import cv2
import numpy as np
from skimage import metrics
from config import REFERENCE_ORIGINAL, REFERENCE_FAKE

class IDComparator:
    def __init__(self, reference_original_path=REFERENCE_ORIGINAL, reference_fake_path=REFERENCE_FAKE):
        try:
            self.reference_original = cv2.imread(reference_original_path)
            self.reference_fake = cv2.imread(reference_fake_path)
            if self.reference_original is None or self.reference_fake is None:
                print("⚠️  Could not load reference images. Using default analysis.")
        except Exception as e:
            print(f"⚠️  Error loading reference images: {e}")
            self.reference_original = None
            self.reference_fake = None
    
    def analyze_security_features(self, test_image):
        """
        Analyze multiple security features to detect fakes
        """
        features = {}
        
        # 1. Structural Similarity with reference images
        if self.reference_original is not None:
            features['similarity_original'] = self.compare_with_reference(test_image, self.reference_original)
        else:
            features['similarity_original'] = 0.5
            
        if self.reference_fake is not None:
            features['similarity_fake'] = self.compare_with_reference(test_image, self.reference_fake)
        else:
            features['similarity_fake'] = 0.5
        
        # 2. Edge sharpness analysis
        features['edge_sharpness'] = self.analyze_edge_sharpness(test_image)
        
        # 3. Color consistency
        features['color_consistency'] = self.analyze_color_consistency(test_image)
        
        # 4. Noise pattern analysis
        features['noise_level'] = self.analyze_noise_pattern(test_image)
        
        # 5. Print quality assessment
        features['print_quality'] = self.assess_print_quality(test_image)
        
        return features
    
    def compare_with_reference(self, test_img, reference_img):
        """Compare structural similarity with reference image"""
        try:
            # Resize to same dimensions
            test_resized = cv2.resize(test_img, (reference_img.shape[1], reference_img.shape[0]))
            
            # Convert to grayscale for SSIM
            test_gray = cv2.cvtColor(test_resized, cv2.COLOR_BGR2GRAY)
            ref_gray = cv2.cvtColor(reference_img, cv2.COLOR_BGR2GRAY)
            
            # Calculate structural similarity
            similarity = metrics.structural_similarity(test_gray, ref_gray)
            return similarity
        except Exception as e:
            print(f"Error in reference comparison: {e}")
            return 0.5
    
    def analyze_edge_sharpness(self, image):
        """Analyze edge sharpness - fakes often have blurrier edges"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        return laplacian_var
    
    def analyze_color_consistency(self, image):
        """Check color consistency across the image"""
        # Split into channels
        channels = cv2.split(image)
        color_std = np.mean([np.std(channel) for channel in channels])
        return color_std
    
    def analyze_noise_pattern(self, image):
        """Analyze noise patterns that might indicate printing artifacts"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # High pass filter to detect noise
        kernel = np.array([[-1,-1,-1], [-1,8,-1], [-1,-1,-1]])
        high_pass = cv2.filter2D(gray, -1, kernel)
        noise_level = np.std(high_pass)
        return noise_level
    
    def assess_print_quality(self, image):
        """Assess overall print quality"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Calculate contrast
        min_val = np.min(gray)
        max_val = np.max(gray)
        contrast = max_val - min_val
        return contrast

    def calculate_fraud_score(self, features):
        """
        Calculate overall fraud probability based on feature analysis
        """
        fraud_score = 0
        weights = {
            'similarity_original': -0.4,  # Higher similarity to original = lower fraud
            'similarity_fake': 0.4,       # Higher similarity to fake = higher fraud
            'edge_sharpness': -0.2,       # Sharper edges = lower fraud
            'noise_level': 0.3,           # More noise = higher fraud
            'print_quality': -0.1         # Better print quality = lower fraud
        }
        
        for feature, weight in weights.items():
            normalized_value = features[feature] / max(1, np.std(list(features.values())))
            fraud_score += weight * normalized_value
        
        # Convert to probability (0-1)
        fraud_probability = 1 / (1 + np.exp(-fraud_score))
        return fraud_probability