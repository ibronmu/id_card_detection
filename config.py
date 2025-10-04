import os

# Base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data paths
RAW_DATA_DIR = os.path.join(BASE_DIR, 'data', 'raw')
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
REFERENCE_IMAGES_DIR = os.path.join(BASE_DIR, 'reference_images')

# Model configuration
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 0.0001

# Classes for fraud detection
CLASS_NAMES = ['original', 'fake','none']

# Reference images
REFERENCE_ORIGINAL = os.path.join(REFERENCE_IMAGES_DIR, 'original_id.jpeg')
REFERENCE_FAKE = os.path.join(REFERENCE_IMAGES_DIR, 'fake_image.jpeg')
REFERENCE_FAKE = os.path.join(REFERENCE_IMAGES_DIR, 'none.jpeg')

# Security features configuration
SECURITY_FEATURES = {
    'hologram_detection': True,
    'microprint_analysis': True,
    'color_consistency': True,
    'security_strip': True
}

# App configuration
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'app', 'static', 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Create necessary directories
directories = [
    RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REFERENCE_IMAGES_DIR,
    UPLOAD_FOLDER,
    os.path.join(RAW_DATA_DIR, 'original'),
    os.path.join(RAW_DATA_DIR, 'fake'),
    os.path.join(BASE_DIR, 'app', 'static', 'css'),
    os.path.join(BASE_DIR, 'app', 'static', 'js'),
    os.path.join(BASE_DIR, 'app', 'templates')
]

for directory in directories:
    os.makedirs(directory, exist_ok=True)

print("✅ Fraud Detection System Configuration Loaded")