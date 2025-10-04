import cv2
import numpy as np
from scipy import ndimage

class SecurityFeatureAnalyzer:
    def __init__(self):
        self.feature_weights = {
            'hologram_detection': 0.3,
            'microprint_analysis': 0.25,
            'color_shift': 0.2,
            'uv_pattern': 0.15,
            'security_strip': 0.1
        }
    
    def detect_hologram_patterns(self, image):
        """
        Detect potential hologram patterns using frequency analysis
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Fourier Transform
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)
        
        # Look for regular patterns that might indicate holograms
        center_y, center_x = magnitude_spectrum.shape[0] // 2, magnitude_spectrum.shape[1] // 2
        roi = magnitude_spectrum[center_y-30:center_y+30, center_x-30:center_x+30]
        
        pattern_strength = np.mean(roi) / 255.0
        return pattern_strength
    
    def analyze_microprint(self, image):
        """
        Analyze potential microprint features
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # High-pass filter to detect fine details
        kernel = np.array([[-1, -1, -1],
                          [-1,  8, -1],
                          [-1, -1, -1]])
        high_pass = cv2.filter2D(gray, -1, kernel)
        
        microprint_score = np.std(high_pass) / 255.0
        return microprint_score
    
    def analyze_color_consistency(self, image):
        """
        Analyze color consistency across the ID
        """
        # Convert to HSV for better color analysis
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Calculate standard deviation in each channel
        h_std = np.std(hsv[:,:,0])
        s_std = np.std(hsv[:,:,1])
        v_std = np.std(hsv[:,:,2])
        
        # Lower std indicates more consistent coloring (typical of real IDs)
        color_consistency = 1 - (h_std + s_std + v_std) / (3 * 255)
        return max(0, min(1, color_consistency))
    
    def detect_security_strip(self, image):
        """
        Detect potential security strips
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Look for horizontal lines that might be security strips
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, 
                               minLineLength=100, maxLineGap=10)
        
        if lines is not None:
            horizontal_lines = 0
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = np.abs(np.arctan2(y2-y1, x2-x1) * 180 / np.pi)
                if 0 <= angle <= 10 or 170 <= angle <= 180:  # Horizontal lines
                    horizontal_lines += 1
            
            strip_probability = min(1.0, horizontal_lines / 10)
            return strip_probability
        return 0.0
    
    def analyze_all_features(self, image):
        """
        Run all security feature analyses
        """
        features = {
            'hologram_detection': self.detect_hologram_patterns(image),
            'microprint_analysis': self.analyze_microprint(image),
            'color_consistency': self.analyze_color_consistency(image),
            'security_strip': self.detect_security_strip(image),
            'uv_pattern': 0.5  # Placeholder - would require UV images
        }
        
        # Calculate overall security score
        overall_score = sum(features[feat] * weight 
                          for feat, weight in self.feature_weights.items())
        
        return {
            'features': features,
            'overall_security_score': overall_score,
            'security_confidence': overall_score / sum(self.feature_weights.values())
        }