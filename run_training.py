#!/usr/bin/env python3
"""
Script to run fraud detection model training
"""
import os
import sys
sys.path.append(os.path.dirname(__file__))

from training.train_fraud_detector import train_fraud_detector
from training.data_preprocessing import load_and_preprocess_images
import tensorflow as tf

def check_data_availability():
    """Check if training data is available"""
    from config import RAW_DATA_DIR, CLASS_NAMES
    
    print("Checking training data...")
    for class_name in CLASS_NAMES:
        class_path = os.path.join(RAW_DATA_DIR, class_name)
        if not os.path.exists(class_path):
            print(f"❌ Missing directory: {class_path}")
            return False
        
        image_files = [f for f in os.listdir(class_path) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"✅ {class_name}: {len(image_files)} images")
        
        if len(image_files) == 0:
            print(f"❌ No images found in {class_path}")
            return False
    
    return True

def main():
    print("🚀 Starting School ID Fraud Detection Model Training...")
    print("=" * 50)
    
    # Check data
    if not check_data_availability():
        print("❌ Please add training images to data/raw/ directory")
        print("   Required folders: original/, fake/")
        return
    
    # Check GPU availability
    print(f"🤖 TensorFlow Version: {tf.__version__}")
    print(f"🎯 GPU Available: {len(tf.config.list_physical_devices('GPU')) > 0}")
    
    try:
        # Train model
        print("\n📊 Starting training process...")
        model, history = train_fraud_detector()
        
        print("✅ Training completed successfully!")
        print(f"📁 Model saved to: models/best_fraud_detector.h5")
        
        # Show final metrics
        final_accuracy = history.history['val_accuracy'][-1]
        final_loss = history.history['val_loss'][-1]
        print(f"📈 Final Validation Accuracy: {final_accuracy:.4f}")
        print(f"📉 Final Validation Loss: {final_loss:.4f}")
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        raise

if __name__ == "__main__":
    main()