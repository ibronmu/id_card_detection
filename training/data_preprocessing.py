import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from config import RAW_DATA_DIR, IMAGE_SIZE, CLASS_NAMES

def load_and_preprocess_images(enhance_quality=True):
    """
    Load and preprocess images for fraud detection
    """
    images = []
    labels = []
    
    print("Loading images from:", RAW_DATA_DIR)
    
    for label, class_name in enumerate(CLASS_NAMES):
        class_path = os.path.join(RAW_DATA_DIR, class_name)
        
        if not os.path.exists(class_path):
            print(f"⚠️  Warning: Directory {class_path} does not exist")
            continue
            
        image_files = [f for f in os.listdir(class_path) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        print(f"📁 {class_name}: {len(image_files)} images")
        
        for img_file in image_files:
            img_path = os.path.join(class_path, img_file)
            try:
                # Read image
                img = cv2.imread(img_path)
                if img is None:
                    print(f"⚠️  Could not read {img_path}")
                    continue
                
                # Enhance image quality for fraud detection
                if enhance_quality:
                    from utils.image_processing import enhance_image_quality, extract_region_of_interest
                    img = extract_region_of_interest(img)
                    img = enhance_image_quality(img)
                
                # Resize
                img = cv2.resize(img, IMAGE_SIZE)
                
                # Convert BGR to RGB
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Normalize
                img = img / 255.0
                
                images.append(img)
                labels.append(label)
                
            except Exception as e:
                print(f"❌ Error processing {img_path}: {e}")
    
    if len(images) == 0:
        raise ValueError("❌ No images found! Please add images to data/raw/ directory")
    
    print(f"✅ Successfully loaded {len(images)} images")
    return np.array(images), np.array(labels)

def create_data_generator():
    """
    Create data generator with augmentation for fraud detection
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    
    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.2,
        horizontal_flip=False,  # IDs usually not flipped
        brightness_range=[0.8, 1.2],
        channel_shift_range=0.1,
        fill_mode='constant',
        cval=0
    )
    
    return datagen

if __name__ == "__main__":
    # Test the data loading
    images, labels = load_and_preprocess_images()
    print(f"📊 Loaded {len(images)} images")
    print(f"🖼️  Image shape: {images[0].shape}")
    print(f"🏷️  Labels distribution: {np.bincount(labels)}")