import unittest
import numpy as np
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from training.fraud_model import create_fraud_detection_model

class TestFraudDetection(unittest.TestCase):
    
    def test_model_creation(self):
        """Test that the model can be created successfully"""
        model = create_fraud_detection_model()
        self.assertIsNotNone(model)
        
    def test_model_output_shape(self):
        """Test that model output has correct shape"""
        model = create_fraud_detection_model()
        test_input = np.random.random((1, 224, 224, 3))
        output = model.predict(test_input)
        self.assertEqual(output.shape, (1, 2))  # 2 classes: original vs fake
        
    def test_model_compilation(self):
        """Test that model can be compiled"""
        model = create_fraud_detection_model()
        try:
            model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
            compiled = True
        except:
            compiled = False
        self.assertTrue(compiled)

if __name__ == '__main__':
    unittest.main()